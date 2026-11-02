"""USB serial bridge: HydroFuse ESP32-S3 node -> database + live analysis.

Runs as a daemon thread inside the FastAPI process (started from the app's
lifespan when ``hardware.enabled`` is true). It:

* finds the board (Espressif USB vendor ID 0x303A, or ``hardware.serial_port``),
* opens the port **without touching DTR/RTS** - on the ESP32-S3's built-in
  USB-Serial-JTAG those lines are wired to reset/boot-mode, so toggling them
  would reboot the board,
* parses the firmware's ``STATUS {...}`` / ``DATA {...}`` lines,
* stores each reading through :class:`backend.schemas.ReadingIn` - the same
  validation ``POST /ingest`` uses - once per soil probe (probe 1 ->
  ``node_01``, probe 2 -> ``node_02``), and
* feeds :class:`hardware.live.LiveAnalyzer` for the dashboard's live panel.

It reconnects on its own if the board is unplugged, and reports what it sees
(``download_mode`` when the chip is sitting in its ROM bootloader, ``silent``
when the port is open but nothing arrives) so the dashboard can tell the
person at the desk what to do.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone

from backend.config import Config
from hardware.live import LiveAnalyzer

log = logging.getLogger("hydrofuse.bridge")

ESPRESSIF_VID = 0x303A
INGEST_FIELDS = ("soil_raw", "accel", "mag", "temp_c", "humidity_pct", "pressure_hpa")


def find_port(configured: str) -> str | None:
    """Return the serial port to use, or None if no board is plugged in."""
    from serial.tools import list_ports

    if configured and configured.lower() != "auto":
        return configured
    for port in list_ports.comports():
        if port.vid == ESPRESSIF_VID:
            return port.device
    return None


def parse_line(line: str) -> tuple[str, dict | str]:
    """Classify one line of firmware output.

    Returns:
        ``("status", dict)``, ``("data", dict)``, ``("download_mode", line)``,
        ``("boot", line)`` or ``("log", line)``.
    """
    line = line.strip()
    for prefix, kind in (("STATUS ", "status"), ("DATA ", "data")):
        if line.startswith(prefix):
            try:
                return kind, json.loads(line[len(prefix):])
            except json.JSONDecodeError:
                return "log", line
    if "waiting for download" in line:
        return "download_mode", line
    if line.startswith("BOOT ") or line.startswith("ESP-ROM") or line.startswith("rst:"):
        return "boot", line
    return "log", line


def payloads_from_data(data: dict, probe_nodes: dict[str, str], timestamp: datetime) -> list[dict]:
    """Split one DATA line into one ``POST /ingest``-shaped payload per soil probe."""
    payloads = []
    for field, node_id in probe_nodes.items():
        if field not in data:
            continue
        payload = {k: data[k] for k in INGEST_FIELDS if k != "soil_raw"}
        payload["soil_raw"] = data[field]
        payload["node_id"] = node_id
        payload["timestamp"] = timestamp
        payloads.append(payload)
    return payloads


class HardwareBridge(threading.Thread):
    def __init__(self, config: Config) -> None:
        super().__init__(name="hydrofuse-serial-bridge", daemon=True)
        self.config = config
        self.analyzer = LiveAnalyzer(config)
        self.lock = threading.RLock()
        self._stop_event = threading.Event()
        self.state = {
            "mode": "starting",
            "port": None,
            "connected": False,
            "firmware_status": None,
            "readings_received": 0,
            "readings_stored": 0,
            "readings_rejected": 0,
            "last_data_at": None,
            "last_line_at": None,
            "last_error": None,
            "started_at": time.time(),
        }
        self.console: deque[str] = deque(maxlen=40)

    # ------------------------------------------------------------ public API
    def stop(self) -> None:
        self._stop_event.set()

    def snapshot(self) -> dict:
        with self.lock:
            state = dict(self.state)
            state["console"] = list(self.console)[-12:]
            now = time.time()
            state["seconds_since_data"] = round(now - state["last_data_at"], 1) if state["last_data_at"] else None
            analysis = self.analyzer.analyse(now)
            latest = self.analyzer.latest()
            if latest is not None:
                latest = {k: v for k, v in latest.items() if k != "spectrum"} | {"spectrum": latest["spectrum"]}
            return {
                "bridge": state,
                "latest": latest,
                "analysis": analysis,
                "series": self.analyzer.series(),
            }

    def start_demo(self, case: str) -> None:
        with self.lock:
            self.analyzer.start_demo(case)

    def stop_demo(self) -> None:
        with self.lock:
            self.analyzer.stop_demo()

    # ------------------------------------------------------------ thread
    def _set(self, **kwargs) -> None:
        with self.lock:
            self.state.update(kwargs)

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                port = find_port(str(self.config.get("hardware.serial_port")))
            except Exception as exc:  # pyserial missing or enumeration failed
                self._set(mode="error", last_error=f"port scan failed: {exc}")
                self._stop_event.wait(5)
                continue
            if port is None:
                self._set(mode="no_board", port=None, connected=False)
                self._stop_event.wait(2)
                continue
            try:
                self._read_port(port)
            except Exception as exc:
                log.warning("serial bridge: %s", exc)
                self._set(mode="disconnected", connected=False, last_error=str(exc))
            self._stop_event.wait(2)

    def _open(self, port: str):
        import serial

        ser = serial.Serial()
        ser.port = port
        ser.baudrate = int(self.config.get("hardware.baud"))
        ser.timeout = 0.25
        # Never assert DTR/RTS: on the USB-Serial-JTAG they drive reset/boot mode.
        ser.dtr = False
        ser.rts = False
        ser.open()
        return ser

    def _read_port(self, port: str) -> None:
        ser = self._open(port)
        self._set(mode="listening", port=port, connected=True, last_error=None)
        silent_after = float(self.config.get("hardware.silent_after_s"))
        opened_at = time.time()
        buffer = b""
        try:
            while not self._stop_event.is_set():
                chunk = ser.read(8192)
                now = time.time()
                if chunk:
                    buffer += chunk
                    while b"\n" in buffer:
                        raw, buffer = buffer.split(b"\n", 1)
                        self._handle_line(raw.decode("utf-8", errors="replace"), now)
                    if len(buffer) > 200_000:  # garbage without newlines
                        buffer = b""
                else:
                    with self.lock:
                        last = self.state["last_line_at"] or opened_at
                        if now - last > silent_after and self.state["mode"] not in ("download_mode",):
                            self.state["mode"] = "silent"
        finally:
            ser.close()

    def _handle_line(self, line: str, now: float) -> None:
        kind, payload = parse_line(line)
        with self.lock:
            self.state["last_line_at"] = now
        if kind == "status":
            with self.lock:
                self.state["firmware_status"] = payload
                if self.state["mode"] != "streaming":
                    self.state["mode"] = "booted"
            return
        if kind == "data":
            self._handle_data(payload, now)
            return
        with self.lock:
            if line.strip():
                self.console.append(line.strip()[:200])
            if kind == "download_mode":
                self.state["mode"] = "download_mode"
            elif kind == "boot" and self.state["mode"] != "streaming":
                self.state["mode"] = "booting"

    def _handle_data(self, data: dict, now: float) -> None:
        from backend.db import get_session
        from backend.models import Reading
        from backend.schemas import ReadingIn

        timestamp = datetime.now(timezone.utc)
        stored = rejected = 0
        probe_nodes = dict(self.config.get("hardware.probe_nodes"))
        session_gen = get_session()
        session = next(session_gen)
        try:
            for payload in payloads_from_data(data, probe_nodes, timestamp):
                try:
                    reading = ReadingIn(**payload)
                except Exception as exc:
                    rejected += 1
                    with self.lock:
                        self.state["last_error"] = f"rejected reading: {str(exc)[:160]}"
                    continue
                session.add(Reading(**reading.to_orm_kwargs()))
                stored += 1
            session.commit()
        except Exception as exc:
            session.rollback()
            with self.lock:
                self.state["last_error"] = f"database: {exc}"
        finally:
            session_gen.close()

        with self.lock:
            try:
                self.analyzer.add(data, now)
            except Exception as exc:
                self.state["last_error"] = f"analysis: {exc}"
            self.state["mode"] = "streaming"
            self.state["last_data_at"] = now
            self.state["readings_received"] += 1
            self.state["readings_stored"] += stored
            self.state["readings_rejected"] += rejected


_bridge: HardwareBridge | None = None


def get_bridge() -> HardwareBridge | None:
    return _bridge


def start_bridge(config: Config) -> HardwareBridge:
    global _bridge
    if _bridge is None or not _bridge.is_alive():
        _bridge = HardwareBridge(config)
        _bridge.start()
    return _bridge


def stop_bridge() -> None:
    global _bridge
    if _bridge is not None:
        _bridge.stop()
        _bridge = None
