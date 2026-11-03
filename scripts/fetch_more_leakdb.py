r"""Download extra LeakDB Hanoi scenarios (original CSV format), one zip per scenario.

The zip the project ships (leakdb.source_url) holds only scenarios 1-10, which
contain just 8 leak events. The full benchmark has 1000 Hanoi scenarios; the
EPyT-Flow project mirrors each one as its own ~9 MB zip in the original LeakDB
layout (Pressures/Node_*.csv, Labels.csv, ...), so the existing loader in
external_data/leakdb.py reads them unchanged.

    .venv\Scripts\python scripts\fetch_more_leakdb.py 11 110

Already-extracted scenarios are skipped, so it is safe to re-run after an
interrupted download.
"""

from __future__ import annotations

import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import load_config  # noqa: E402

BASE_URL = "https://filedn.com/lumBFq2P9S74PNoLPWtzxG4/EPyT-Flow/LeakDB-Original/Hanoi_CMH/Scenario-{}.zip"


def fetch(scenario: int, extract_dir: Path, zip_dir: Path, retries: int = 3) -> str:
    target = extract_dir / f"Scenario-{scenario}"
    if (target / "Labels.csv").exists():
        return "already there"
    zip_path = zip_dir / f"Scenario-{scenario}.zip"
    for attempt in range(1, retries + 1):
        try:
            if not zip_path.exists():
                tmp = zip_path.with_suffix(".part")
                urllib.request.urlretrieve(BASE_URL.format(scenario), tmp)
                tmp.replace(zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
                # Only plain data files in the expected folder - nothing else is extracted.
                bad = [n for n in names if not n.startswith(f"Scenario-{scenario}/") or ".." in n]
                if bad:
                    raise ValueError(f"unexpected paths in zip: {bad[:3]}")
                zf.extractall(extract_dir)
            zip_path.unlink()
            return "ok"
        except Exception as exc:
            zip_path.unlink(missing_ok=True)
            if attempt == retries:
                return f"FAILED: {exc}"
            time.sleep(3 * attempt)
    return "FAILED"


def main() -> int:
    first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (11, 110)
    config = load_config()
    extract_dir = config.resolve_path(config.get("leakdb.extract_dir"))
    zip_dir = extract_dir.parent / "more_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    failed = []
    for i, scenario in enumerate(range(first, last + 1), 1):
        status = fetch(scenario, extract_dir, zip_dir)
        if status.startswith("FAILED"):
            failed.append(scenario)
        print(f"[{i}/{last - first + 1}] Scenario-{scenario}: {status}  ({time.time() - started:.0f}s)", flush=True)
    print(f"done; {len(failed)} failed: {failed}" if failed else "done; all scenarios present")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
