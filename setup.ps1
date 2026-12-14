# HydroFuse one-command setup (Windows PowerShell).
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1            # core app, ~5 min
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -LeakDB    # + real-data LeakDB model (~1 GB download)
#
# Creates .venv (Python 3.11), installs requirements.txt, then builds everything the
# dashboard shows: synthetic data, satellite frame, trained classifier, leak map.
# Safe to re-run. Then start the app with:  .\.venv\Scripts\python -m uvicorn backend.main:app

param([switch]$LeakDB)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$env:MPLBACKEND = "Agg"

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "failed: $exe $($argv -join ' ')" }
}

Step "Finding Python 3.11"
$base = $null
try {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $v = & py -3.11 -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -eq "3.11") { $base = @("py", "-3.11") }
    }
} catch { }
try {
    if (-not $base -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $v = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($v -eq "3.11") { $base = @("python") }
    }
} catch { }
if (-not $base) { throw "Python 3.11 not found. Install it from https://www.python.org/downloads/ and re-run." }

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Step "Creating .venv"
    if ($base.Count -gt 1) { Run $base[0] @($base[1], "-m", "venv", ".venv") } else { Run $base[0] @("-m", "venv", ".venv") }
}

Step "Installing requirements"
Run $py @("-m", "pip", "install", "--upgrade", "pip", "-q")
Run $py @("-m", "pip", "install", "-r", "requirements.txt")

Step "Generating synthetic sensor data"
Run $py @("scripts\generate_synthetic.py")
Step "Satellite data (synthetic fallback unless a GEE project is set in config.yaml)"
Run $py @("scripts\fetch_satellite.py")
Step "Training the leak classifier"
Run $py @("scripts\train_model.py")
Step "Running the fusion pipeline and building the leak map"
Run $py @("run_pipeline.py", "--source", "synthetic")

if ($LeakDB) {
    Step "Downloading LeakDB (real data, scenarios 1-110) and training its model"
    Run $py @("scripts\fetch_leakdb.py")
    Run $py @("scripts\fetch_more_leakdb.py", "11", "110")
    Run $py @("scripts\train_leakdb_model.py")
}

Write-Host "`nHydroFuse is ready. Start it with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python -m uvicorn backend.main:app --port 8000"
Write-Host "then open http://127.0.0.1:8000  (no ESP32 board? set `$env:HYDROFUSE_HARDWARE = '0' first)"
