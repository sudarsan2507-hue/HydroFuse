# HydroFuse - Satellite-Assisted Underground Water Pipe Leak Detection

A research prototype that fuses **ground sensor readings** (ESP32-S3 nodes: soil moisture,
vibration, magnetometer, temperature/humidity/pressure from a BME280) with **satellite observations**
(Sentinel-1, Sentinel-2, SMAP, Copernicus DEM, MODIS LST) to produce a **leak-probability
map** for a small test area.

The core idea: wet ground alone is not a leak - rain makes ground wet too. A leak is
*wet ground + leak-band vibration + no rain signature*. HydroFuse measures all three on
the node, corrects coarse satellite soil moisture with each node's local reading, and
spreads the result across a map.

![Three scenarios, six signals, and the classifier's output](docs/screenshots/scenarios_signals.png)

*Rain wets the ground faster than a leak does, so moisture alone can't tell them apart:
rain crosses the sharp-rise line, the leak never does. Only the leak puts a steady tone
inside the 40-80 Hz band of the vibration spectrum, and only rain comes with a humidity
jump and a pressure dip. The bottom row is the trained classifier scoring every
10-minute window.*

---

## Status

| Phase | Component | State |
|-------|-----------|-------|
| 1 | Project scaffold, `config.yaml`, venv | done |
| 2 | FastAPI backend, SQLite/Postgres storage, fake-payload script | done |
| 3 | Synthetic scenario generator (no_leak / leak / rain_not_leak) | done |
| 4 | Google Earth Engine satellite pipeline (with synthetic fallback) | done |
| 5 | Feature engineering (FFT band power, moisture slope, rain flag) | done |
| 6 | Leak classifier (RandomForest vs XGBoost) | done |
| 7 | Fusion layer (node-corrected SMAP + inverse-distance weighting) | done |
| 8 | Folium leak-probability map | done |
| 9 | `run_pipeline.py` one-command runner | done |
| - | Web dashboard | done |
| - | Real ESP32-S3 node: firmware, USB serial bridge, live 3-step demo | done |
| - | LeakDB real-data validation (10 -> 110 scenarios) | done |
| - | Tabular transformer benchmark (XTab, FT-Transformer, TabPFN) | done |

---

## How it works

```
ESP32-S3 node --USB serial--> hardware/bridge.py --+
ESP32 / script --POST /ingest-----------------------+--> SQLite / Postgres
synthetic generator ------------------------------------------+
                                                              |
                    run_pipeline.py --source synthetic | db   v
        features (vibration FFT, moisture slope, rain flag) -> classifier
                                                              |
  satellite (GEE or fallback) -> node-vs-SMAP bias -> IDW over grid -> fused probability
                                                              |
                                            Folium map + dashboard
```

| Area | Folder | What it does |
|---|---|---|
| API + dashboard | [backend/](backend/) | FastAPI app, strict payload validation, static dashboard |
| Node firmware | [firmware/](firmware/) | ESP32-S3 sketch, build/flash helper, wiring guide |
| Live hardware | [hardware/](hardware/) | Serial bridge into the DB, seconds-scale live analysis |
| Synthetic data | [synthetic/](synthetic/) | Labelled no_leak / leak / rain_not_leak scenarios |
| Satellite | [satellite/](satellite/) | Earth Engine pulls, synthetic fallback, time alignment |
| Features | [features/](features/) | Vibration, moisture and environment feature functions |
| Model | [model/](model/) | Classifier training, LeakDB model and features |
| Fusion | [fusion/](fusion/) | Node bias + inverse-distance weighting onto a grid |
| Map | [mapping/](mapping/) | Folium heatmap with per-node markers and alerts |
| Real data | [external_data/](external_data/) | LeakDB loader |
| Scripts | [scripts/](scripts/) | Data fetchers, training, benchmarks, fake payloads |
| Tests | [tests/](tests/) | pytest suite, one module per phase |

---

## Setup

Requires **Python 3.11** ([python.org](https://www.python.org/downloads/)). One command
creates `.venv`, installs everything in `requirements.txt` (including `pyserial` for the
ESP32 bridge), generates the data, trains the classifier and builds the leak map:

```powershell
git clone https://github.com/sudarsan2507-hue/HydroFuse.git
cd HydroFuse
powershell -ExecutionPolicy Bypass -File setup.ps1            # Windows
# ./setup.sh                                                  # Linux / macOS
```

Add `-LeakDB` (Windows) or `--leakdb` (Linux/macOS) to also download the real-data
LeakDB benchmark (~1 GB) and train its model.

Then start the app:

```powershell
$env:HYDROFUSE_HARDWARE = "0"            # only if no ESP32 board is plugged in
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

Open <http://127.0.0.1:8000> for the dashboard, `/map` for the leak map, `/docs` for the API.
The transformer benchmark results ship with the repo (`outputs/benchmark/results.json`),
so that dashboard section works straight after cloning.

## Quick start, step by step (what the setup script runs)

```powershell
.venv\Scripts\python scripts\generate_synthetic.py     # Phase 3 synthetic data + soil plot
.venv\Scripts\python scripts\fetch_satellite.py        # Phase 4 (falls back to synthetic without GEE)
.venv\Scripts\python scripts\train_model.py            # Phase 6 model, metrics, plots
.venv\Scripts\python run_pipeline.py --source synthetic  # Phases 5-8: features -> fusion -> map
```

Optional real-data check:

```powershell
.venv\Scripts\python scripts\fetch_leakdb.py
.venv\Scripts\python scripts\train_leakdb_model.py
```

---

## Screenshots

### Leak-probability map
Fused risk across the test area (Phase 8). Red dots are grid cells above
`mapping.alert_probability_threshold`; markers are the sensor nodes.

![Leak-probability map](docs/screenshots/leak_map.jpg)

### Live node: the three scenarios
Readings from the ESP32-S3 are scored every few seconds. The verdict card says *why*:
moisture rise, leak-band vibration share and rain signature are each shown next to
the threshold they are compared against.

These captures come from a **simulated board**: generated firmware `DATA` lines fed
into the real serial bridge, so parsing, `ReadingIn` validation, storage and
`LiveAnalyzer` scoring are the project's own code. They were taken in one run, in
order, so each chart's history shows the steps before it.

**1. Normal - no leak.** Probes dry, pipe quiet, weather steady -> `NORMAL` (4%).

![Scenario 1: normal](docs/screenshots/scenario_normal.png)

**2. Pipe leak.** Probe 2 wets (+42 pts) *and* a 60 Hz tone puts ~65% of vibration
power in the 40-80 Hz leak band, with no rain -> `LEAK` (94%), probe 2 highlighted.

![Scenario 2: leak](docs/screenshots/scenario_leak.png)

**3. Rain, not a leak.** Humidity jumps +14.6% first, then probe 1 wets (+41 pts), but
there is no leak-band vibration -> `RAIN` (12%). A moisture-only sensor would have
raised a false alarm here.

![Scenario 3: rain](docs/screenshots/scenario_rain.png)

**Live status panel.** The sidebar's **Live status** button opens a panel listing every
connection on the node (USB link, both soil probes, DHT11, I2C bus, MPU6050, magnetometer,
BMP180, BME280) with its wiring, a live OK / not-found / no-signal state, the current value
and a hint for what to check. The button's dot and issue badge update even while it's closed.
Pins come from the firmware itself (`pins` in its STATUS line), so the panel always shows the
wiring the board is really using.

The dashboard's 3-step demo walks through the same three cases on the real board:

![3-step demo](docs/screenshots/dashboard_demo.png)

### Sensor nodes, model and real-data validation

![Nodes and model performance](docs/screenshots/dashboard_nodes_models.png)

### Tabular transformer benchmark

![Transformer benchmark](docs/screenshots/dashboard_transformers.png)

![LeakDB rotation tests](docs/screenshots/dashboard_rotation_tests.png)

### Training plots

| Synthetic soil moisture | Feature importance | SHAP summary |
|---|---|---|
| ![Soil plot](docs/screenshots/synthetic_soil_plot.png) | ![Feature importance](docs/screenshots/feature_importance.png) | ![SHAP](docs/screenshots/shap_summary.png) |

The soil plot shows why moisture alone is not enough: the rain scenario (green) gets far
wetter than the leak (orange), just not steadily.

---

## Configuration

Everything tunable lives in [config.yaml](config.yaml): the test-area bounding box, study
dates, node coordinates, probe calibration, leak frequency band, model hyper-parameters,
fusion weights, map threshold, hardware port and live-demo thresholds. Modules read it
through `backend.config.load_config()`:

```python
from backend.config import load_config

cfg = load_config()
cfg.get("area.center_lat")                    # dotted lookup
cfg.resolve_path("data/satellite.parquet")    # absolute, relative to the project root
```

A missing key raises `ConfigError` naming the key.

| Most likely to change | Keys |
|---|---|
| Where and when | `area.*`, `date_range.*` |
| Nodes (`node_id` must match the firmware) | `nodes` |
| Probe calibration (raw ADC in air / water) | `sensor.soil_raw_dry`, `sensor.soil_raw_wet` |
| Leak frequency band | `synthetic.leak_band_hz` |
| Map alert threshold | `mapping.alert_probability_threshold` |
| USB board | `hardware.enabled`, `hardware.serial_port`, `hardware.probe_nodes` |
| Live demo sensitivity | `live.*` |

Environment variables: `DATABASE_URL` overrides the database (used on Render), and
`HYDROFUSE_HARDWARE=0` stops the server from opening a serial port. See
[DEPLOYMENT.md](DEPLOYMENT.md).

---

## Hardware node

One ESP32-S3 with two capacitive soil probes, an HW-290 board (MPU6050 accelerometer,
QMC5883L magnetometer, BMP180 pressure) and a BME280 for temperature, humidity and pressure
(the DHT11 still works as a fallback if no BME280 is fitted). Full wiring, flashing and demo
steps: [firmware/WIRING.md](firmware/WIRING.md).

| Part | ESP32-S3 pin | Stored as |
|---|---|---|
| HW-290 SDA / SCL | GPIO8 / GPIO9 | shared |
| BME280 SDA / SCL (I2C address **0x76**) | GPIO8 / GPIO9 | shared |
| DHT11 *(optional fallback)* | GPIO41 | shared |
| Soil probe 1 | GPIO15 | `node_01` |
| Soil probe 2 | GPIO7 | `node_02` |

```powershell
.venv\Scripts\python firmware\build_flash.py      # build + flash, auto-detects the board; press RST after
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

With `hardware.enabled: true` the server starts [hardware/bridge.py](hardware/bridge.py)
on startup. It finds the board by Espressif's USB vendor ID, never toggles DTR/RTS (that
would reset the chip), stores every reading through the same `ReadingIn` validation as
`POST /ingest`, and reconnects on its own if the board is unplugged.

[hardware/live.py](hardware/live.py) runs the Phase 5 signals over seconds instead of
hours, so a desk demo shows something:

1. **Normal** - probes dry, hands off -> `NORMAL`
2. **Leak** - dip probe 2, press BOOT (adds a 60 Hz leak-band tone on top of the real
   MPU6050 signal) -> `LEAK`
3. **Rain, not a leak** - breathe on the BME280 (or DHT11), then dip probe 1 -> `RAIN`

---

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/ingest` | Validate and store one ESP32 payload. `201` on success, `422` with field-level detail on a bad payload. |
| `GET` | `/readings` | Stored readings, oldest first. Filters: `node_id`, `start`, `end`, `limit`, `offset`. |
| `GET` | `/nodes` | Nodes declared in `config.yaml`, with coordinates. |
| `GET` | `/health` | Liveness check plus the current row count. |
| `GET` | `/` | Dashboard. |
| `GET` | `/map` | The generated Folium leak map (404 until `run_pipeline.py` has run). |
| `GET` | `/api/dashboard` | Everything the dashboard shows: latest readings, risk, metrics, benchmark. |
| `GET` | `/api/live` | Serial bridge state, latest hardware reading, live analysis and chart series. |
| `POST` | `/api/demo/{case}` | Start a demo step: `normal`, `leak` or `rain`. |

### Payload format

The contract the ESP32 firmware follows:

```json
{
  "node_id": "node_01",
  "timestamp": "2025-02-01T12:00:00Z",
  "soil_raw": 2250,
  "accel": [[0.01, -0.02, 1.00], [0.00, 0.01, 0.99]],
  "mag": [22.1, -8.3, 38.4],
  "temp_c": 24.6,
  "humidity_pct": 58.2,
  "pressure_hpa": 1010.4
}
```

- `timestamp` is ISO-8601. An offset is converted; a naive timestamp is treated as UTC.
- `soil_raw` is the raw ADC count, **lower means wetter**.
- `accel` is a burst of `[ax, ay, az]` samples in g at `sensor.accel_sample_rate_hz`.
- Unknown fields are **rejected**, so a firmware typo is a loud `422`, not a dropped column.

Test without hardware (API running in another terminal):

```powershell
.venv\Scripts\python scripts\post_fake_payloads.py --count 30      # 30 readings per node
.venv\Scripts\python scripts\post_fake_payloads.py --invalid       # expect HTTP 422
.venv\Scripts\python scripts\post_fake_payloads.py --count 100 --delay 2   # simulate a live node
```

---

## Pipeline phases

### Phase 3 - synthetic scenarios

`scripts\generate_synthetic.py` writes one labelled parquet per scenario to
`data/synthetic/` plus `outputs/synthetic_soil_plot.png`.

| Scenario | `label` | Soil moisture | Vibration | Environment |
|----------|:-:|---|---|---|
| `no_leak` | 0 | Stable daily drift | Background noise | Normal daily cycle |
| `leak` | 1 | Steady drift, wetter over time | Noise + continuous tone in `leak_band_hz` | Normal |
| `rain_not_leak` | 0 | Sharp spike(s), exponential decay | Background noise | Humidity jump, pressure dip *before* the spike |

Every scenario also gets a random-walk magnetometer, footstep-like vibration spikes and
2% simulated dropouts (fields set to `None`; these rows deliberately fail `ReadingIn`,
as a corrupted transmission should).

### Phase 4 - satellite

[satellite/gee_client.py](satellite/gee_client.py) pulls Sentinel-1/2, SMAP, DEM and
MODIS LST for `area.*` over `date_range.*`. Set `satellite.gee_project_id` to use Earth
Engine; without it a synthetic satellite frame is used so the rest still runs. Satellite
values are joined onto sensor windows by the most recent observation *at or before*
each window, never a future one.

### Phase 5 - features

[features/extract.py](features/extract.py) turns readings into one row per 10-minute
window: calibrated moisture, its derivative and rolling slope, time since a sharp rise,
humidity/pressure change, a rain flag, and vibration features (dominant frequency,
leak-band power, spectral entropy, RMS) after footstep transients are filtered out.

### Phase 6 - classifier

`scripts\train_model.py` trains RandomForest and XGBoost on a time-based split and keeps
the one with the lowest **rain false-positive rate** (tie-break: ROC-AUC), because a
false alarm on rain is the failure that matters most. It writes the model, `metrics.json`,
feature importance and SHAP plots to `outputs/`.

### Phases 7-9 - fusion, map, runner

`run_pipeline.py --source synthetic|db` scores each node, computes each node's bias
against SMAP, spreads bias and classifier probability over a 25 m grid with inverse
distance weighting (`fusion.idw_power`, cut off at `fusion.idw_cutoff_m`), blends them
with `fusion.classifier_weight` / `fusion.moisture_anomaly_weight`, and saves
`outputs/leak_map.html` plus `outputs/pipeline_summary.json` for the dashboard.

> Note: SMAP is currently one value for the whole area, so inside the IDW cut-off the
> corrected moisture is effectively the interpolated node moisture. Per-cell satellite
> pixels are needed for the satellite term to add spatial detail.

---

## Results

### Synthetic data (Phase 6)

| Model | Precision | Recall | F1 | ROC-AUC | Rain false-positive rate |
|---|---|---|---|---|---|
| RandomForest (selected) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |

Perfect scores are expected here: the synthetic leak is a clean tone in exactly the band
the features measure. This shows the pipeline works end to end, not that it would on
buried pipes.

### Real data: LeakDB (Hanoi network)

[LeakDB](https://github.com/KIOS-Research/LeakDB) (KIOS Research) is a published leak
benchmark of network **pressure** data - a different kind of sensor than ours (nobody
publishes buried-pipe accelerometer data). It is kept separate and never mixed into the
synthetic model.

On the 10 scenarios the dataset zip ships (train 1-8, test 9-10), RandomForest reaches
recall 1.00 and precision 0.61 (F1 0.76). That split holds only 8 leak events, so the
wider rotation test below is the one to trust:

| Test | Best model | Leak events caught | False alarms |
|---|---|---|---|
| 110 scenarios, 5-fold rotation, 4 network-wide features | RandomForest | 20 / 106 | 7.8% |
| Same, 104 per-sensor "pressure vs. its usual value" features | XGBoost | 45 / 106 | 2.2% |
| Same, all ~1.5M training rows + tuned cut-off | XGBoost | **59 / 106** | 9.0% |

The rotation test is the honest one: every leak is scored by a model that never saw its
scenario. Per-sensor residual features ([model/leakdb_features.py](model/leakdb_features.py))
roughly double detection over network-wide averages.

### Tabular transformers vs. trees

[scripts/benchmark_tabular.py](scripts/benchmark_tabular.py) compares the project's
trees with XTab (pre-trained FT-Transformer), FT-Transformer from scratch and TabPFN v2,
all on identical rows.

| Dataset | RandomForest | XGBoost | FT-Transformer | XTab | TabPFN |
|---|---|---|---|---|---|
| Synthetic (F1) | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 |
| LeakDB 9-10 split (F1) | 0.842 | 0.930 | 0.994 | **0.996** | 0.855 |
| LeakDB rotation, 104 features (events caught) | 41 | **45** | 17 | 26 | out of memory |

Transformers win on the easy fixed split but generalise worse to unseen scenarios;
gradient-boosted trees remain the best choice, and are far cheaper to train.

The benchmark needs a separate environment (AutoGluon pins older numpy/sklearn),
pinned in `requirements-tabular.lock.txt`:

```powershell
py -3.11 -m venv .venv-tabular
.venv-tabular\Scripts\python -m pip install -r requirements-tabular.lock.txt
curl.exe -L --create-dirs -o outputs\benchmark\xtab\iter_2k.ckpt "https://raw.githubusercontent.com/BingzhaoZhu/XTab/main/pretrained%20checkpoints/iter_2k.ckpt"
.venv\Scripts\python scripts\fetch_more_leakdb.py 11 110            # extra LeakDB scenarios
.venv\Scripts\python scripts\export_benchmark.py --leakdb-all-v2    # identical splits for both venvs
.venv-tabular\Scripts\python scripts\prepare_xtab_checkpoint.py outputs\benchmark\xtab\iter_2k.ckpt
.venv-tabular\Scripts\python scripts\benchmark_tabular.py --leakdb-cv 5
.venv\Scripts\python scripts\benchmark_full_trees.py                # trees on all rows
```

Results go to `outputs/benchmark/results.json`, which the dashboard reads.

---

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Each test gets its own temporary SQLite database, and `HYDROFUSE_HARDWARE=0` is set so
the suite never opens a real COM port. Covers the API contract, config loading,
synthetic data physics and reproducibility, satellite alignment, feature functions and
the hardware line parser / live analysis.

---

## Deployment

[render.yaml](render.yaml) deploys the API and dashboard to Render's free tier with a
free Postgres database (`DATABASE_URL`). Generated files under `outputs/` are not shipped,
so the hosted dashboard shows stored readings only. Details: [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Project layout

```
backend/        FastAPI app, models, schemas, config loader, static dashboard
firmware/       ESP32-S3 sketch, build_flash.py, WIRING.md
hardware/       USB serial bridge and live demo analysis
satellite/      Earth Engine pulls + synthetic fallback
synthetic/      Labelled scenario generator
features/       Vibration / moisture / environment features
model/          Classifier training, LeakDB model and features
fusion/         Node-corrected SMAP + inverse-distance weighting
mapping/        Folium map
external_data/  LeakDB loader
scripts/        Fetchers, training, benchmarks, fake-payload poster
tests/          pytest suite
docs/           README screenshots
data/           Database, synthetic and LeakDB data (git-ignored)
outputs/        Models, plots, map, benchmark results (git-ignored)
```

---

## Dependencies

numpy, pandas, scipy, matplotlib, scikit-learn, FastAPI/Pydantic/SQLAlchemy, uvicorn,
earthengine-api + geemap, xgboost, shap, folium, joblib, PyYAML, httpx, pyarrow;
`pyserial` for the hardware bridge. The benchmark venv adds AutoGluon, PyTorch and TabPFN.
Google Earth Engine is free but needs a registered cloud project. **No paid service is used.**

## License

See [LICENSE](LICENSE).
