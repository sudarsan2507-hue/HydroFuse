#!/usr/bin/env bash
# HydroFuse one-command setup (Linux / macOS).
#
#   ./setup.sh            # core app, ~5 min
#   ./setup.sh --leakdb   # + real-data LeakDB model (~1 GB download)
#
# Creates .venv (Python 3.11), installs requirements.txt, then builds everything the
# dashboard shows: synthetic data, satellite frame, trained classifier, leak map.
# Safe to re-run. Then start the app with:  .venv/bin/python -m uvicorn backend.main:app
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 MPLBACKEND=Agg

step() { printf '\n==> %s\n' "$1"; }

step "Finding Python 3.11"
BASE=""
for c in python3.11 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && [ "$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = "3.11" ]; then
    BASE="$c"; break
  fi
done
[ -n "$BASE" ] || { echo "Python 3.11 not found. Install it (e.g. pyenv, deadsnakes, python.org) and re-run."; exit 1; }

PY=.venv/bin/python
if [ ! -x "$PY" ]; then step "Creating .venv"; "$BASE" -m venv .venv; fi

step "Installing requirements"
"$PY" -m pip install --upgrade pip -q
"$PY" -m pip install -r requirements.txt

step "Generating synthetic sensor data";          "$PY" scripts/generate_synthetic.py
step "Satellite data (synthetic fallback unless a GEE project is set in config.yaml)"; "$PY" scripts/fetch_satellite.py
step "Training the leak classifier";             "$PY" scripts/train_model.py
step "Running the fusion pipeline and building the leak map"; "$PY" run_pipeline.py --source synthetic

if [ "${1:-}" = "--leakdb" ]; then
  step "Downloading LeakDB (real data, scenarios 1-110) and training its model"
  "$PY" scripts/fetch_leakdb.py
  "$PY" scripts/fetch_more_leakdb.py 11 110
  "$PY" scripts/train_leakdb_model.py
fi

printf '\nHydroFuse is ready. Start it with:\n'
echo "  .venv/bin/python -m uvicorn backend.main:app --port 8000"
echo "then open http://127.0.0.1:8000  (no ESP32 board? prefix with HYDROFUSE_HARDWARE=0)"
