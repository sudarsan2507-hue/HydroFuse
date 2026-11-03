r"""Export the exact train/test tables the project's models use, for the tabular-transformer benchmark.

Runs in the main venv (it needs the project's feature code):

    .venv\Scripts\python scripts\export_benchmark.py

Writes to outputs/benchmark/:

* synthetic_train.parquet / synthetic_test.parquet - the Phase 6 feature
  frame with the same time-based split as model/train.py (11 features,
  ``label``, ``scenario``)
* leakdb_train.parquet / leakdb_test.parquet - LeakDB pressure features,
  split by scenario exactly as model/train_leakdb.py does

scripts/benchmark_tabular.py (separate .venv-tabular with AutoGluon/XTab and
TabPFN) reads these files, so both environments evaluate on identical rows.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from backend.config import load_config  # noqa: E402
from external_data.leakdb import load_scenario, load_scenarios  # noqa: E402
from features.extract import build_feature_frame  # noqa: E402
from model.train import FEATURE_COLUMNS, prepare_xy, time_based_split  # noqa: E402
from model.train_leakdb import FEATURE_COLUMNS as LEAKDB_COLUMNS  # noqa: E402
from model.train_leakdb import build_pressure_features  # noqa: E402
from synthetic.generator import generate_all  # noqa: E402


def export_synthetic(config, out: Path) -> dict:
    readings = generate_all(config, seed=int(config.get("project.random_seed")))
    features = pd.concat([build_feature_frame(df, config) for df in readings.values()], ignore_index=True)
    train_df, test_df = time_based_split(features, float(config.get("model.train_fraction")))
    for name, df in (("train", train_df), ("test", test_df)):
        X, y = prepare_xy(df)  # same NaN filling / dtype handling as model/train.py
        table = X.copy()
        table["label"] = y.to_numpy()
        table["scenario"] = df["scenario"].to_numpy()
        table.to_parquet(out / f"synthetic_{name}.parquet", index=False)
    return {"features": FEATURE_COLUMNS, "n_train": len(train_df), "n_test": len(test_df)}


def export_leakdb(config, out: Path) -> dict | None:
    extract_dir = config.resolve_path(config.get("leakdb.extract_dir"))
    if not extract_dir.exists():
        return None
    train_ids = list(config.get("leakdb.train_scenarios"))
    test_ids = list(config.get("leakdb.test_scenarios"))
    raw = load_scenarios(extract_dir, sorted(set(train_ids) | set(test_ids)))
    features = build_pressure_features(raw, window=int(config.get("leakdb.pressure_change_window_readings")))
    columns = LEAKDB_COLUMNS + ["label", "scenario_id"]
    train = features[features["scenario_id"].isin(train_ids)][columns]
    test = features[features["scenario_id"].isin(test_ids)][columns]
    train.to_parquet(out / "leakdb_train.parquet", index=False)
    test.to_parquet(out / "leakdb_test.parquet", index=False)
    return {
        "features": LEAKDB_COLUMNS,
        "n_train": len(train),
        "n_test": len(test),
        "train_scenarios": train_ids,
        "test_scenarios": test_ids,
    }


def export_leakdb_all(config, out: Path) -> dict | None:
    """Every downloaded LeakDB scenario, for scenario-rotation (cross-validation) testing.

    Built one scenario at a time to keep memory low. Each row also gets an
    ``event_id``: 0 for no-leak readings, otherwise which continuous leak
    period (1, 2, ...) within its scenario it belongs to, so a benchmark can
    ask "was this leak event detected?" rather than only scoring readings.
    """
    extract_dir = config.resolve_path(config.get("leakdb.extract_dir"))
    ids = sorted(int(d.name.split("-")[1]) for d in extract_dir.glob("Scenario-*") if (d / "Labels.csv").exists())
    if not ids:
        return None
    window = int(config.get("leakdb.pressure_change_window_readings"))
    frames = []
    for sid in ids:
        df, _meta = load_scenario(extract_dir / f"Scenario-{sid}")
        df["scenario_id"] = sid
        feats = build_pressure_features(df, window=window)
        label = feats["label"].to_numpy()
        starts = (label == 1) & (pd.Series(label).shift(fill_value=0).to_numpy() == 0)
        feats["event_id"] = (starts.cumsum() * label).astype(int)
        frames.append(feats[LEAKDB_COLUMNS + ["label", "scenario_id", "event_id"]])
    data = pd.concat(frames, ignore_index=True)
    data.to_parquet(out / "leakdb_all.parquet", index=False)
    events = data[data["event_id"] > 0].groupby(["scenario_id", "event_id"]).ngroups
    leak_scenarios = data.loc[data["label"] == 1, "scenario_id"].nunique()
    return {
        "features": LEAKDB_COLUMNS,
        "n_rows": len(data),
        "n_scenarios": len(ids),
        "scenario_range": [ids[0], ids[-1]],
        "n_leak_events": int(events),
        "n_leak_scenarios": int(leak_scenarios),
    }


def export_leakdb_all_v2(config, out: Path) -> dict | None:
    """Same scenarios and rows as export_leakdb_all, plus per-sensor residual features
    (model/leakdb_features.py) - ~100 inputs instead of 4."""
    from model.leakdb_features import build_baseline_features

    extract_dir = config.resolve_path(config.get("leakdb.extract_dir"))
    ids = sorted(int(d.name.split("-")[1]) for d in extract_dir.glob("Scenario-*") if (d / "Labels.csv").exists())
    if not ids:
        return None
    window = int(config.get("leakdb.pressure_change_window_readings"))
    frames = []
    for i, sid in enumerate(ids, 1):
        df, _meta = load_scenario(extract_dir / f"Scenario-{sid}")
        df["scenario_id"] = sid
        rich = build_baseline_features(df)
        base = build_pressure_features(df, window=window)  # drops warm-up rows; keeps original index
        feats = pd.concat([base[LEAKDB_COLUMNS].astype("float32"), rich.loc[base.index]], axis=1)
        label = base["label"].to_numpy()
        starts = (label == 1) & (pd.Series(label).shift(fill_value=0).to_numpy() == 0)
        feats["label"] = label.astype(int)
        feats["scenario_id"] = sid
        feats["event_id"] = (starts.cumsum() * label).astype(int)
        frames.append(feats.reset_index(drop=True))
        if i % 10 == 0:
            print(f"  v2 features: {i}/{len(ids)} scenarios", flush=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_parquet(out / "leakdb_all_v2.parquet", index=False)
    feature_cols = [c for c in data.columns if c not in ("label", "scenario_id", "event_id")]
    events = data[data["event_id"] > 0].groupby(["scenario_id", "event_id"]).ngroups
    return {
        "features": feature_cols,
        "n_rows": len(data),
        "n_scenarios": len(ids),
        "scenario_range": [ids[0], ids[-1]],
        "n_leak_events": int(events),
        "n_leak_scenarios": int(data.loc[data["label"] == 1, "scenario_id"].nunique()),
    }


def main() -> int:
    config = load_config()
    out = config.resolve_path(config.get("model.output_dir")) / "benchmark"
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"synthetic": export_synthetic(config, out), "leakdb": export_leakdb(config, out)}
    if "--leakdb-all" in sys.argv:
        manifest["leakdb_all"] = export_leakdb_all(config, out)
    if "--leakdb-all-v2" in sys.argv:
        manifest["leakdb_all_v2"] = export_leakdb_all_v2(config, out)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, info in manifest.items():
        if info and "n_rows" in info:
            print(f"{name}: {info['n_rows']} rows from {info['n_scenarios']} scenarios, "
                  f"{info['n_leak_events']} leak events in {info['n_leak_scenarios']} scenarios")
        elif info:
            print(f"{name}: {info['n_train']} train / {info['n_test']} test rows, {len(info['features'])} features")
        else:
            print(f"{name}: skipped (no data)")
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
