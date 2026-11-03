r"""Benchmark tabular transformers (XTab, FT-Transformer, TabPFN) against RandomForest/XGBoost.

Runs in the SEPARATE .venv-tabular (AutoGluon pins older numpy/sklearn, so it
is kept away from the project's main venv):

    .venv\Scripts\python scripts\export_benchmark.py          # 1. main venv: export identical splits
    .venv-tabular\Scripts\python scripts\benchmark_tabular.py # 2. this script

Models, all trained on the same rows and scored on the same test rows:

* random_forest / xgboost - the project's existing models (same hyper-parameters)
* ft_transformer          - AutoGluon FT-Transformer trained from scratch
* xtab                    - the same FT-Transformer initialised from XTab's
                            cross-table pre-trained checkpoint (Zhu et al., ICML 2023)
* tabpfn                  - TabPFN v2, a pre-trained in-context tabular transformer

LeakDB has 140k training rows - more than TabPFN accepts and very slow for a
transformer on CPU - so every model gets the same stratified sample of
``--leakdb-train-rows`` rows; the full 35k-row test set is always used.

Writes outputs/benchmark/results.json, which the dashboard reads.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
# AutoGluon's original S3 copy (https://autogluon.s3.amazonaws.com/results/tabular_ft_transformer/xtab/iter_2k.ckpt)
# now returns 403. Use the weights-only file made by scripts/prepare_xtab_checkpoint.py from
# the checkpoint published at github.com/BingzhaoZhu/XTab ("pretrained checkpoints/iter_2k.ckpt").
XTAB_CHECKPOINT = ROOT / "outputs" / "benchmark" / "xtab" / "xtab_iter_2k.weights.ckpt"


def metrics_for(y_true: np.ndarray, proba: np.ndarray, scenario: np.ndarray | None) -> dict:
    pred = (proba >= 0.5).astype(int)
    out = {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    if scenario is not None:
        rain = scenario == "rain_not_leak"
        if rain.any():
            out["rain_false_positive_rate"] = float(np.mean(pred[rain] == 1))
    return out


# ---------------------------------------------------------------- models
def fit_random_forest(X, y, cfg, seed, balanced):
    rf = cfg["model"]["random_forest"]
    model = RandomForestClassifier(
        n_estimators=int(rf["n_estimators"]), max_depth=int(rf["max_depth"]), random_state=seed,
        class_weight="balanced" if balanced else None, n_jobs=-1,
    ).fit(X, y)
    return lambda Xt: model.predict_proba(Xt)[:, 1]


def fit_xgboost(X, y, cfg, seed, balanced):
    from xgboost import XGBClassifier

    xg = cfg["model"]["xgboost"]
    model = XGBClassifier(
        n_estimators=int(xg["n_estimators"]), max_depth=int(xg["max_depth"]),
        learning_rate=float(xg["learning_rate"]), random_state=seed, eval_metric="logloss",
    ).fit(X, y)
    return lambda Xt: model.predict_proba(Xt)[:, 1]


TABPFN_ESTIMATORS = 4  # TabPFN default ensemble size; --tabpfn-estimators 1 is ~4x faster on CPU
TABPFN_CHUNK = 2000  # rows predicted at once; smaller = less memory (--tabpfn-chunk)


def fit_tabpfn(X, y, cfg, seed, balanced):
    from tabpfn import TabPFNClassifier

    model = TabPFNClassifier(
        device="cpu", random_state=seed, ignore_pretraining_limits=True, n_estimators=TABPFN_ESTIMATORS,
        memory_saving_mode=True,
    )
    model.fit(X.to_numpy(dtype=np.float32), y.to_numpy())

    def predict(Xt):
        arr = Xt.to_numpy(dtype=np.float32)
        parts, start = [], time.time()
        for i in range(0, len(arr), TABPFN_CHUNK):
            parts.append(model.predict_proba(arr[i : i + TABPFN_CHUNK])[:, 1])
            if len(arr) > TABPFN_CHUNK:
                done = min(i + TABPFN_CHUNK, len(arr))
                print(f" [{done}/{len(arr)} rows, {time.time() - start:.0f}s]", end="", flush=True)
        return np.concatenate(parts)

    return predict


def _fit_ft_transformer(X, y, seed, time_limit, checkpoint):
    from autogluon.tabular import TabularPredictor

    train = X.copy()
    train["label"] = y.to_numpy()
    hp = {
        "env.num_gpus": 0,
        "env.num_workers": 0,
        "env.num_workers_evaluation": 0,
        "env.per_gpu_batch_size": 128,
        "optimization.max_epochs": 30,
        "optimization.patience": 5,
    }
    if checkpoint:
        hp["model.ft_transformer.checkpoint_name"] = checkpoint
    path = tempfile.mkdtemp(prefix="ag_ft_")
    predictor = TabularPredictor(label="label", eval_metric="roc_auc", path=path, verbosity=1).fit(
        train,
        hyperparameters={"FT_TRANSFORMER": hp},
        time_limit=time_limit,
        num_gpus=0,
        ag_args_fit={"num_gpus": 0},
        holdout_frac=0.15,
        fit_weighted_ensemble=False,
    )

    def predict(Xt):
        return predictor.predict_proba(Xt, as_multiclass=False).to_numpy()

    predict.cleanup = lambda: shutil.rmtree(path, ignore_errors=True)
    return predict


def make_ft(checkpoint, time_limit):
    return lambda X, y, cfg, seed, balanced: _fit_ft_transformer(X, y, seed, time_limit, checkpoint)


# ---------------------------------------------------------------- runner
def run_dataset(name, train, test, features, cfg, seed, models, balanced, note):
    X_train, y_train = train[features], train["label"].astype(int)
    X_test, y_test = test[features], test["label"].astype(int).to_numpy()
    scenario = test["scenario"].to_numpy() if "scenario" in test.columns else None
    print(f"\n=== {name}: {len(train)} train / {len(test)} test rows, {len(features)} features ===", flush=True)

    results = {}
    for model_name, fit in models.items():
        print(f"  {model_name:15s} ...", end=" ", flush=True)
        try:
            t0 = time.time()
            predict = fit(X_train, y_train, cfg, seed, balanced)
            t1 = time.time()
            proba = np.asarray(predict(X_test), dtype=float)
            t2 = time.time()
            m = metrics_for(y_test, proba, scenario)
            m.update({"fit_seconds": round(t1 - t0, 1), "predict_seconds": round(t2 - t1, 1), "status": "ok"})
            if model_name == "tabpfn":
                m["tabpfn_estimators"] = TABPFN_ESTIMATORS
            getattr(predict, "cleanup", lambda: None)()
            print(f"f1={m['f1']:.3f} auc={m['roc_auc']:.3f}"
                  + (f" rainFP={m['rain_false_positive_rate']:.1%}" if "rain_false_positive_rate" in m else "")
                  + f" ({m['fit_seconds']}s fit)", flush=True)
        except Exception as exc:  # keep going: one model failing shouldn't sink the comparison
            m = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:400]}
            traceback.print_exc()
            print(f"FAILED: {m['error']}", flush=True)
        results[model_name] = m
    return {"n_train": len(train), "n_test": len(test), "features": features, "note": note, "models": results}


def run_leakdb_cv(bench, cfg, seed, models, folds, train_rows, test_per_group, results, results_path,
                  data_file="leakdb_all.parquet", key="leakdb_cv"):
    """Scenario-rotation test: every leak event is tested once, by a model that never saw its scenario.

    Scenarios are shuffled and split into ``folds`` groups. For each fold every
    model trains on the same stratified ``train_rows`` sample of the other
    folds' scenarios and is scored on the held-out scenarios, sampling up to
    ``test_per_group`` readings from every leak event and from every
    scenario's no-leak period (so each event is represented, and the run stays
    fast enough for TabPFN on a CPU). Predictions from all folds are pooled.

    Event-level scores: a leak event counts as *detected* when the model flags
    at least half of its sampled readings; the false-alarm rate is the share
    of no-leak readings flagged as a leak.
    """
    data = pd.read_parquet(bench / data_file)
    features = [c for c in data.columns if c not in ("label", "scenario_id", "event_id")]
    rng = np.random.default_rng(seed)
    scenario_ids = np.array(sorted(data["scenario_id"].unique()))
    rng.shuffle(scenario_ids)
    fold_of = {sid: i % folds for i, sid in enumerate(scenario_ids)}
    data["fold"] = data["scenario_id"].map(fold_of)

    # Fixed train/test samples per fold, shared by every model.
    splits = []
    for k in range(folds):
        train_all = data[data["fold"] != k]
        frac = min(1.0, train_rows / len(train_all))
        train = train_all.groupby("label", group_keys=False).sample(frac=frac, random_state=seed + k)
        test_all = data[data["fold"] == k]
        test = test_all.groupby(["scenario_id", "event_id"], group_keys=False).apply(
            lambda g: g.sample(n=min(len(g), test_per_group), random_state=seed + k)
        )
        splits.append((train, test))

    n_events = data[data["event_id"] > 0].groupby(["scenario_id", "event_id"]).ngroups
    n_test_rows = sum(len(t) for _, t in splits)
    print(f"\n=== {key}: {len(features)} features, {len(scenario_ids)} scenarios, {n_events} leak events, {folds} folds, "
          f"{train_rows} train rows/fold, {n_test_rows} test rows in total ===", flush=True)

    block = results.setdefault(key, {})
    prefix = ("" if key == "leakdb_cv" else
              f"{len(features)} inputs: every sensor's pressure vs. its usual value at that time of day "
              f"(32 sensors; now, 6 h and 24 h averages) plus the original 4. ")
    block.update({
        "n_train": train_rows, "n_test": n_test_rows, "features": features,
        "n_scenarios": int(len(scenario_ids)), "n_leak_events": int(n_events), "folds": folds,
        "note": prefix + (f"{len(scenario_ids)} real LeakDB Hanoi scenarios rotated through {folds} folds, so each of the "
                 f"{n_events} leak events is tested once by a model that never saw its scenario; every model "
                 f"trains on the same {train_rows}-row sample per fold and is scored on up to {test_per_group} "
                 f"readings per leak event and per no-leak period"),
    })
    block.setdefault("models", {})

    for model_name, fit in models.items():
        print(f"  {model_name:15s} ...", end=" ", flush=True)
        y_all, p_all, sid_all, ev_all = [], [], [], []
        fit_s = pred_s = 0.0
        try:
            for k, (train, test) in enumerate(splits):
                t0 = time.time()
                predict = fit(train[features], train["label"].astype(int), cfg, seed, True)
                t1 = time.time()
                proba = np.asarray(predict(test[features]), dtype=float)
                t2 = time.time()
                getattr(predict, "cleanup", lambda: None)()
                fit_s += t1 - t0
                pred_s += t2 - t1
                y_all.append(test["label"].astype(int).to_numpy()); p_all.append(proba)
                sid_all.append(test["scenario_id"].to_numpy()); ev_all.append(test["event_id"].to_numpy())
                print(f"[fold {k + 1}/{folds}]", end=" ", flush=True)
            y = np.concatenate(y_all); p = np.concatenate(p_all)
            sid = np.concatenate(sid_all); ev = np.concatenate(ev_all)
            m = metrics_for(y, p, None)
            pred = (p >= 0.5).astype(int)
            m["accuracy"] = float(np.mean(pred == y))
            events = pd.DataFrame({"sid": sid, "ev": ev, "pred": pred})[ev > 0].groupby(["sid", "ev"])["pred"].mean()
            m["events_detected"] = int((events >= 0.5).sum())
            m["events_total"] = int(len(events))
            m["event_detection_rate"] = float((events >= 0.5).mean()) if len(events) else float("nan")
            m["false_alarm_rate"] = float(np.mean(pred[y == 0] == 1)) if (y == 0).any() else float("nan")
            m.update({"fit_seconds": round(fit_s, 1), "predict_seconds": round(pred_s, 1), "status": "ok"})
            if model_name == "tabpfn":
                m["tabpfn_estimators"] = TABPFN_ESTIMATORS
            print(f"acc={m['accuracy']:.3f} f1={m['f1']:.3f} events {m['events_detected']}/{m['events_total']} "
                  f"falseAlarm={m['false_alarm_rate']:.1%}", flush=True)
        except Exception as exc:
            m = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:400]}
            traceback.print_exc()
            print(f"FAILED: {m['error']}", flush=True)
        block["models"][model_name] = m
        results["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")  # save after every model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leakdb-cv", type=int, default=0, help="scenario-rotation test with this many folds")
    parser.add_argument("--cv-train-rows", type=int, default=10000)
    parser.add_argument("--cv-test-per-group", type=int, default=100)
    parser.add_argument("--cv-file", default="leakdb_all.parquet", help="feature file in outputs/benchmark")
    parser.add_argument("--cv-key", default="leakdb_cv", help="name of this result in results.json")
    parser.add_argument("--leakdb-train-rows", type=int, default=10000)
    parser.add_argument("--leakdb-test-rows", type=int, default=0,
                        help="score every model on the same stratified sample of this many test rows (0 = all)")
    parser.add_argument("--ft-time-limit", type=int, default=600, help="seconds per FT-Transformer/XTab fit")
    parser.add_argument("--only", nargs="*", help="subset of model names to run")
    parser.add_argument("--datasets", nargs="*", default=["synthetic", "leakdb"])
    parser.add_argument("--tabpfn-estimators", type=int, default=4, help="TabPFN ensemble size (1 = fastest)")
    parser.add_argument("--tabpfn-chunk", type=int, default=2000, help="TabPFN rows per prediction step (500 = low memory)")
    args = parser.parse_args()
    global TABPFN_ESTIMATORS
    global TABPFN_CHUNK
    TABPFN_ESTIMATORS = args.tabpfn_estimators
    TABPFN_CHUNK = args.tabpfn_chunk

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["project"]["random_seed"])
    bench = ROOT / cfg["model"]["output_dir"] / "benchmark"
    manifest = json.loads((bench / "manifest.json").read_text(encoding="utf-8"))

    models = {
        "random_forest": fit_random_forest,
        "xgboost": fit_xgboost,
        "tabpfn": fit_tabpfn,
        "ft_transformer": make_ft(None, args.ft_time_limit),
        "xtab": make_ft(str(XTAB_CHECKPOINT), args.ft_time_limit),
    }
    if not XTAB_CHECKPOINT.exists():
        models.pop("xtab")
        print(f"[xtab] skipped: no checkpoint at {XTAB_CHECKPOINT} (see scripts/prepare_xtab_checkpoint.py)")
    if args.only:
        models = {k: v for k, v in models.items() if k in args.only}

    results_path = bench / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    results["environment"] = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("autogluon.tabular", "tabpfn", "torch", "sklearn", "xgboost"):
        try:
            mod = __import__(pkg, fromlist=["__version__"])
            results["environment"][pkg] = getattr(mod, "__version__", "?")
        except Exception:
            results["environment"][pkg] = None

    if args.leakdb_cv:
        run_leakdb_cv(bench, cfg, seed, models, args.leakdb_cv, args.cv_train_rows, args.cv_test_per_group,
                      results, results_path, data_file=args.cv_file, key=args.cv_key)
        print(f"\nResults written to {results_path}")
        return 0

    if "synthetic" in args.datasets:
        train = pd.read_parquet(bench / "synthetic_train.parquet")
        test = pd.read_parquet(bench / "synthetic_test.parquet")
        res = run_dataset(
            "synthetic", train, test, manifest["synthetic"]["features"], cfg, seed, models, balanced=False,
            note="Phase 6 features, time-based split (same rows as model/train.py)",
        )
        results.setdefault("synthetic", {}).update({k: v for k, v in res.items() if k != "models"})
        results["synthetic"].setdefault("models", {}).update(res["models"])

    if "leakdb" in args.datasets and manifest.get("leakdb"):
        train = pd.read_parquet(bench / "leakdb_train.parquet")
        test = pd.read_parquet(bench / "leakdb_test.parquet")
        if len(train) > args.leakdb_train_rows:
            frac = args.leakdb_train_rows / len(train)
            train = train.groupby("label", group_keys=False).sample(frac=frac, random_state=seed)
        full_test = len(test)
        if args.leakdb_test_rows and len(test) > args.leakdb_test_rows:
            frac = args.leakdb_test_rows / len(test)
            test = test.groupby(["scenario_id", "label"], group_keys=False).sample(frac=frac, random_state=seed)
        res = run_dataset(
            "leakdb", train, test, manifest["leakdb"]["features"], cfg, seed, models, balanced=True,
            note=(f"real LeakDB pressure data, scenario split; every model trained on the same stratified "
                  f"{len(train)}-row sample of the {manifest['leakdb']['n_train']} training rows"
                  + (f"; all scored on the same stratified {len(test)}-row sample of the {full_test} test rows"
                     if len(test) < full_test else "")),
        )
        results.setdefault("leakdb", {}).update({k: v for k, v in res.items() if k != "models"})
        results["leakdb"].setdefault("models", {}).update(res["models"])

    results["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults written to {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
