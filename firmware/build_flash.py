r"""Compile and flash the SeepSense node firmware without the Arduino IDE.

This drives the *already installed* ESP32 Arduino core (in
``%LOCALAPPDATA%\Arduino15``) directly: it reads the core's own
``platform.txt`` / ``boards.txt`` recipes - the same ones the Arduino IDE and
arduino-cli execute - expands them, and runs the compiler, linker and esptool
that ship with the core. Nothing is downloaded.

    .venv\Scripts\python firmware\build_flash.py              # build + flash (auto-detects the board)
    .venv\Scripts\python firmware\build_flash.py --build-only
    .venv\Scripts\python firmware\build_flash.py --port COM4

Board options used (Arduino IDE equivalents): "ESP32S3 Dev Module",
USB Mode = Hardware CDC and JTAG, USB CDC On Boot = Enabled, everything else
at its default. CDC On Boot is what makes ``Serial`` talk over the USB port.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKETCH_DIR = HERE / "seepsense_node"
BUILD_DIR = HERE / "build"
BOARD = "esp32s3"
BOARD_OPTIONS = {"USBMode": "hwcdc", "CDCOnBoot": "cdc"}
CORE_VERSION_GLOB = "2.*"


# --------------------------------------------------------------------- properties
def read_properties(path: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        props[key.strip()] = value.strip()
    return props


def apply_os_overrides(props: dict[str, str]) -> None:
    for key in [k for k in props if k.endswith(".windows")]:
        props[key[: -len(".windows")]] = props[key]


def expand(value: str, props: dict[str, str]) -> str:
    pattern = re.compile(r"\{([^{}]+)\}")
    for _ in range(20):
        new = pattern.sub(lambda m: props.get(m.group(1), m.group(0)), value)
        if new == value:
            break
        value = new
    return value


def split_command(command: str) -> list[str]:
    """Split like arduino-cli: a token is quoted only if it *starts* with a quote."""
    args, i, n = [], 0, len(command)
    while i < n:
        while i < n and command[i].isspace():
            i += 1
        if i >= n:
            break
        if command[i] in "\"'":
            quote = command[i]
            end = command.index(quote, i + 1)
            args.append(command[i + 1 : end])
            i = end + 1
        else:
            start = i
            while i < n and not command[i].isspace():
                i += 1
            args.append(command[start:i])
    return args


def run(command: str, props: dict[str, str], label: str = "") -> None:
    expanded = expand(command, props)
    leftovers = re.findall(r"\{[a-z_.]+\}", expanded)
    if leftovers:
        raise SystemExit(f"Unresolved properties in {label}: {sorted(set(leftovers))}")
    result = subprocess.run(split_command(expanded), capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(f"\n--- {label} failed ---\n{expanded}\n{result.stdout}\n{result.stderr}\n")
        raise SystemExit(1)


# --------------------------------------------------------------------- setup
def find_core() -> tuple[Path, Path]:
    arduino15 = Path(os.environ["LOCALAPPDATA"]) / "Arduino15"
    cores = sorted((arduino15 / "packages/esp32/hardware/esp32").glob(CORE_VERSION_GLOB))
    if not cores:
        raise SystemExit("ESP32 Arduino core 2.x not found under %LOCALAPPDATA%\\Arduino15")
    return arduino15, cores[-1]


def build_properties(port: str | None) -> dict[str, str]:
    arduino15, core = find_core()
    props = read_properties(core / "platform.txt")
    boards = read_properties(core / "boards.txt")

    prefix = BOARD + "."
    board_props = {k[len(prefix):]: v for k, v in boards.items() if k.startswith(prefix)}
    props.update({k: v for k, v in board_props.items() if not k.startswith("menu.")})

    # Menu options: first option listed is the default, as in the IDE.
    menus: dict[str, str] = {}
    for key in board_props:
        if key.startswith("menu."):
            parts = key.split(".")
            if len(parts) == 3:
                menus.setdefault(parts[1], parts[2])
    menus.update(BOARD_OPTIONS)
    for menu, option in menus.items():
        opt_prefix = f"menu.{menu}.{option}."
        for key, value in board_props.items():
            if key.startswith(opt_prefix):
                props[key[len(opt_prefix):]] = value
    apply_os_overrides(props)

    tools_root = arduino15 / "packages/esp32/tools"
    for tool_dir in tools_root.iterdir():
        versions = sorted(p for p in tool_dir.iterdir() if p.is_dir())
        if versions:
            props[f"runtime.tools.{tool_dir.name}.path"] = str(versions[-1])

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    props.update(
        {
            "runtime.platform.path": str(core),
            "runtime.hardware.path": str(core.parent),
            "runtime.ide.version": "10607",
            "runtime.os": "windows",
            "build.arch": "ESP32",
            "build.path": str(BUILD_DIR),
            "build.project_name": SKETCH_DIR.name + ".ino",
            "build.source.path": str(SKETCH_DIR),
            "build.core.path": str(core / "cores" / props["build.core"]),
            "build.variant.path": str(core / "variants" / props["build.variant"]),
            "build.system.path": str(core / "system"),
            "build.fqbn": f"esp32:esp32:{BOARD}",
            "serial.port": port or "",
        }
    )
    props.setdefault("file_opts.path", str(BUILD_DIR / "file_opts"))
    props["archive_file_path"] = str(BUILD_DIR / "core.a")
    props["archive_file"] = "core.a"
    return props


def hooks(props: dict[str, str], stage: str) -> list[str]:
    prefix = f"recipe.hooks.{stage}."
    keys = sorted(k for k in props if k.startswith(prefix) and k.endswith(".pattern"))
    return [props[k] for k in keys]


# --------------------------------------------------------------------- build
def compile_sources(sources: list[Path], obj_dir: Path, props: dict[str, str], includes: str) -> list[Path]:
    obj_dir.mkdir(parents=True, exist_ok=True)

    def one(src: Path) -> Path:
        obj = obj_dir / (src.name + ".o")
        if obj.exists() and obj.stat().st_mtime > src.stat().st_mtime:
            return obj
        recipe = {".c": "recipe.c.o.pattern", ".cpp": "recipe.cpp.o.pattern", ".S": "recipe.S.o.pattern"}[src.suffix]
        local = dict(props, includes=includes, source_file=str(src), object_file=str(obj))
        run(props[recipe], local, label=src.name)
        return obj

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        return list(pool.map(one, sources))


def sources_in(directory: Path, recursive: bool = True) -> list[Path]:
    walker = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in walker if p.suffix in (".c", ".cpp", ".S") and p.is_file())


def build(props: dict[str, str]) -> None:
    started = time.time()
    for hook in hooks(props, "prebuild"):
        run(hook, props, label="prebuild hook")

    core_path = Path(props["build.core.path"])
    variant_path = Path(props["build.variant.path"])
    wire_src = Path(props["runtime.platform.path"]) / "libraries/Wire/src"
    includes = " ".join(f'"-I{p}"' for p in (core_path, variant_path, wire_src))

    # Sketch: .ino -> .cpp the way the IDE does (prototypes are already
    # declared in order in the sketch, so only the Arduino.h include is added).
    sketch_out = BUILD_DIR / "sketch"
    sketch_out.mkdir(parents=True, exist_ok=True)
    ino = SKETCH_DIR / (SKETCH_DIR.name + ".ino")
    cpp = sketch_out / (ino.name + ".cpp")
    text = '#include <Arduino.h>\n#line 1 "' + str(ino).replace("\\", "/") + '"\n' + ino.read_text(encoding="utf-8")
    if not cpp.exists() or cpp.read_text(encoding="utf-8") != text:
        cpp.write_text(text, encoding="utf-8")
    print("compiling sketch ...", flush=True)
    objects = compile_sources([cpp], sketch_out, props, includes)

    print("compiling Wire library ...", flush=True)
    objects += compile_sources(sources_in(wire_src), BUILD_DIR / "libraries/Wire", props, includes)

    variant_sources = sources_in(variant_path)
    if variant_sources:
        objects += compile_sources(variant_sources, BUILD_DIR / "variant", props, includes)

    archive = Path(props["archive_file_path"])
    if not archive.exists():
        print("compiling Arduino core (first build only, ~1-2 min) ...", flush=True)
        for hook in hooks(props, "core.prebuild"):
            run(hook, props, label="core prebuild hook")
        core_objects = compile_sources(sources_in(core_path), BUILD_DIR / "core", props, includes)
        for hook in hooks(props, "core.postbuild"):
            run(hook, props, label="core postbuild hook")
        for obj in core_objects:
            run(props["recipe.ar.pattern"], dict(props, object_file=str(obj)), label="archive core")

    print("linking ...", flush=True)
    object_files = " ".join(f'"{o}"' for o in objects)
    run(props["recipe.c.combine.pattern"], dict(props, object_files=object_files), label="link")

    for key in sorted(k for k in props if k.startswith("recipe.objcopy.") and k.endswith(".pattern")):
        run(props[key], props, label=key)
    for hook in hooks(props, "objcopy.postobjcopy"):
        run(hook, props, label="postobjcopy hook")

    size = subprocess.run(
        split_command(expand(props["recipe.size.pattern"], props)), capture_output=True, text=True
    ).stdout
    flash_bytes = sum(int(m) for m in re.findall(r"^\.(?:iram0\.text|iram0\.vectors|dram0\.data|flash\.text|flash\.rodata)\s+(\d+)", size, re.M))
    print(f"build ok in {time.time() - started:.0f}s - program uses {flash_bytes / 1024:.0f} KB of flash")


# --------------------------------------------------------------------- flash
def detect_port() -> str:
    from serial.tools import list_ports

    for port in list_ports.comports():
        if port.vid == 0x303A:  # Espressif native USB
            return port.device
    raise SystemExit("No Espressif USB device found - is the board plugged in? (or pass --port COMx)")


def flash(props: dict[str, str]) -> None:
    # Like arduino-cli: the upload tool's own properties are visible unprefixed.
    tool_prefix = "tools.esptool_py."
    for key, value in list(props.items()):
        if key.startswith(tool_prefix):
            props[key[len(tool_prefix):]] = value
    props.setdefault("upload.erase_cmd", "")
    print(f"flashing {props['serial.port']} ...", flush=True)
    run(props["tools.esptool_py.upload.pattern"], props, label="upload")
    print("flash ok - if the dashboard says the board is in download mode, press RST/EN once")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="Serial port, e.g. COM4 (default: auto-detect)")
    parser.add_argument("--build-only", action="store_true", help="Compile but do not flash")
    parser.add_argument("--sketch", help="Sketch folder to build instead of seepsense_node (for diagnostics)")
    args = parser.parse_args()

    global SKETCH_DIR, BUILD_DIR
    if args.sketch:
        SKETCH_DIR = Path(args.sketch).resolve()
        BUILD_DIR = HERE / "build" / SKETCH_DIR.name

    port = None if args.build_only else (args.port or detect_port())
    props = build_properties(port)
    build(props)
    if not args.build_only:
        flash(props)


if __name__ == "__main__":
    main()
