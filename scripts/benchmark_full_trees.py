r"""Rotation test with ALL training rows and a tuned leak cut-off (XGBoost, RandomForest).

The tabular-transformer benchmark (benchmark_tabular.py) trains every model on
a 5,000-row sample per fold so TabPFN can keep up on a CPU. Tree models can use
all ~1.5M training rows instead. This script reruns the 106-leak rotation test
on the richer per-sensor features (outputs/benchmark/leakdb_all_v2.parquet,
from ``export_benchmark.py --leakdb-all-v2``) with:

1. **all training rows** of each fold, and
2. a **tuned cut-off**: 20% of each fold's *training* scenarios are held back,
   the model trains on the other 80%, and the probability cut-off that
   maximises F1 on the held-back scenarios is used on the test fold. The test
   scenarios are never used to choose anything.

Folds and test rows are reproduced exactly as in benchmark_tabular.py (same
seed, same sampling), so results compare directly with the 5,000-row runs.

    .venv\Scripts\python scripts\benchmark_full_trees.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
FOLDS, TEST_PER_GROUP, KEY = 5, 100, "leakdb_cv_v2_full"


def score(y, proba, threshold, sid, ev):
    pred = (proba >= threshold).astype(int)
    events = pd.DataFrame({"sid": sid, "ev": ev, "pred": pred})[ev > 0].groupby(["sid", "ev"])["pred"].mean()
    return {
        "accuracy": float(np.mean(pred == y)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "events_detected": int((events >= 0.5).sum()),
        "events_total": int(len(events)),
        "event_detection_rate": float((events >= 0.5).mean()),
        "false_alarm_rate": float(np.mean(pred[y == 0] == 1)),
        "threshold": float(threshold),
    }


def best_threshold(y, proba):
    grid = np.round(np.arange(0.05, 0.951, 0.025), 3)
    f1s = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def make_model(name, seed, cfg):
    if name == "xgboost_full":
        xg = cfg["model"]["xgboost"]
        return XGBClassifier(
            n_estimators=int(xg["n_estimators"]), max_depth=int(xg["max_depth"]),
            learning_rate=float(xg["learning_rate"]), tree_method="hist", n_jobs=-1,
            random_state=seed, eval_metric="logloss",
        )
    # RandomForest: every tree sees a 20% bootstrap of the (very large) training set,
    # which keeps the fit to minutes while still drawing on all rows across trees.
    return RandomForestClassifier(
        n_estimators=200, max_depth=16, max_samples=0.2, n_jobs=-1, random_state=seed,
        class_weight="balanced",
    )


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["project"]["random_seed"])
    bench = ROOT / cfg["model"]["output_dir"] / "benchmark"
    data = pd.read_parquet(bench / "leakdb_all_v2.parquet")
    features = [c for c in data.columns if c not in ("label", "scenario_id", "event_id")]
    X_all = data[features].to_numpy(dtype=np.float32)
    y_all = data["label"].to_numpy().astype(int)

    # Same fold assignment and test rows as benchmark_tabular.run_leakdb_cv.
    rng = np.random.default_rng(seed)
    scenario_ids = np.array(sorted(data["scenario_id"].unique()))
    rng.shuffle(scenario_ids)
    fold_of = {sid: i % FOLDS for i, sid in enumerate(scenario_ids)}
    fold = data["scenario_id"].map(fold_of).to_numpy()

    n_events = data[data["event_id"] > 0].groupby(["scenario_id", "event_id"]).ngroups
    print(f"=== {KEY}: {len(features)} features, {len(scenario_ids)} scenarios, {n_events} leak events, "
          f"{FOLDS} folds, ALL training rows ===", flush=True)

    results_path = bench / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    block = results.setdefault(KEY, {})
    block.update({
        "n_scenarios": int(len(scenario_ids)), "n_leak_events": int(n_events), "folds": FOLDS,
        "features": features,
        "note": (f"Same 106-leak rotation test and test rows as the 5,000-row runs, but each model trains on ALL "
                 f"training rows of the fold (~1.5M) and uses a leak cut-off tuned on held-back training "
                 f"scenarios (never the test ones). 'default' = the usual 0.5 cut-off."),
    })
    block.setdefault("models", {})

    for name in ("xgboost_full", "random_forest_full"):
        pooled = {"y": [], "p": [], "sid": [], "ev": [], "thr": []}
        t_start = time.time()
        print(f"  {name:18s} ...", end=" ", flush=True)
        for k in range(FOLDS):
            test_all = data[fold == k]
            # Pick row indices per (scenario, event) group; newer pandas drops the grouping columns
            # inside apply, so select by index. Same rows as benchmark_tabular (same seed and groups).
            picked = [
                g.sample(n=min(len(g), TEST_PER_GROUP), random_state=seed + k).index
                for _, g in test_all.groupby(["scenario_id", "event_id"])
            ]
            test = test_all.loc[np.concatenate(picked)]
            train_sids = np.array([s for s in scenario_ids if fold_of[s] != k])
            inner = np.random.default_rng(seed + 100 + k).permutation(train_sids)
            val_sids = set(inner[: max(1, len(inner) // 5)])
            train_mask = fold != k
            is_val = data["scenario_id"].isin(val_sids).to_numpy()
            fit_mask, val_mask = train_mask & ~is_val, train_mask & is_val

            model = make_model(name, seed, cfg).fit(X_all[fit_mask], y_all[fit_mask])
            val_idx = np.flatnonzero(val_mask)
            val_idx = val_idx[np.random.default_rng(seed + k).permutation(len(val_idx))[:200_000]]
            thr = best_threshold(y_all[val_idx], model.predict_proba(X_all[val_idx])[:, 1])

            proba = model.predict_proba(test[features].to_numpy(dtype=np.float32))[:, 1]
            pooled["y"].append(test["label"].to_numpy().astype(int)); pooled["p"].append(proba)
            pooled["sid"].append(test["scenario_id"].to_numpy()); pooled["ev"].append(test["event_id"].to_numpy())
            pooled["thr"].append(np.full(len(test), thr))
            print(f"[fold {k + 1}/{FOLDS}: {fit_mask.sum():,} rows, cut-off {thr:.3f}]", end=" ", flush=True)

        y = np.concatenate(pooled["y"]); p = np.concatenate(pooled["p"])
        sid = np.concatenate(pooled["sid"]); ev = np.concatenate(pooled["ev"]); thr = np.concatenate(pooled["thr"])
        default = score(y, p, 0.5, sid, ev)
        tuned = score(y, (p >= thr).astype(float), 0.5, sid, ev)  # per-fold cut-offs applied
        tuned["roc_auc"] = default["roc_auc"]
        tuned["threshold"] = float(np.mean(np.unique(thr)))
        entry = dict(tuned)
        entry.update({"status": "ok", "fit_seconds": round(time.time() - t_start, 1), "predict_seconds": 0.0,
                      "default_cutoff": default})
        block["models"][name] = entry
        print(f"\n    default 0.5: acc={default['accuracy']:.3f} leaks {default['events_detected']}/{default['events_total']} "
              f"falseAlarm={default['false_alarm_rate']:.1%}"
              f"\n    tuned ~{entry['threshold']:.2f}: acc={tuned['accuracy']:.3f} leaks {tuned['events_detected']}/{tuned['events_total']} "
              f"falseAlarm={tuned['false_alarm_rate']:.1%}  ({entry['fit_seconds']:.0f}s)", flush=True)
        results["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Results written to {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
