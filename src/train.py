"""Train fraud-detection models on PaySim and track every run with MLflow.

Usage:
    python src/train.py --config configs/config.yaml               # all runs in the config
    python src/train.py --config configs/config.yaml --run xgboost_deep   # a single run
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.features import FEATURE_SETS, FEATURES, TARGET, build_features, load_raw, signed_log1p, time_split
from src.metrics_utils import (
    best_f1_threshold, compute_metrics, plot_confusion, plot_importance, plot_pr_curve, plot_roc_curve,
)


def load_config(path: str) -> dict:
    with open(ROOT / path if not Path(path).is_absolute() else path) as f:
        return yaml.safe_load(f)


def prepare_data(cfg: dict):
    dcfg = cfg["data"]
    print(f"[train] Loading {dcfg['raw_path']} ...")
    df = load_raw(dcfg["raw_path"])
    n_all, fraud_all = len(df), int(df[TARGET].sum())
    df = df[df["type"].isin(dcfg["modelled_types"])]
    fraud_kept = int(df[TARGET].sum())
    print(f"[train] {n_all:,} rows total; {len(df):,} rows of types {dcfg['modelled_types']} "
          f"contain {fraud_kept:,}/{fraud_all:,} fraud cases")
    train, val, test = time_split(df, dcfg["test_fraction"], dcfg["val_fraction"])
    info = {
        "n_rows_total": n_all, "n_rows_modelled": len(df),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "train_fraud_rate": round(float(train[TARGET].mean()), 6),
        "val_fraud_rate": round(float(val[TARGET].mean()), 6),
        "test_fraud_rate": round(float(test[TARGET].mean()), 6),
        "train_step_range": f"{train.step.min()}-{train.step.max()}",
        "val_step_range": f"{val.step.min()}-{val.step.max()}",
        "test_step_range": f"{test.step.min()}-{test.step.max()}",
    }
    print("[train] split:", json.dumps(info))
    return train, val, test, info


def undersample(train, frac: float, seed: int):
    """Keep all fraud rows and a random fraction of legitimate rows."""
    if frac >= 1.0:
        return train
    fraud = train[train[TARGET] == 1]
    legit = train[train[TARGET] == 0].sample(frac=frac, random_state=seed)
    return pd.concat([fraud, legit]).sort_values("step").reset_index(drop=True)


def build_model(kind: str, params: dict, y_train, seed: int):
    params = dict(params)
    if kind == "logistic_regression":
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(random_state=seed, **params)),
        ])
    if kind == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if kind == "xgboost":
        if params.get("scale_pos_weight") == "auto":
            pos = int(np.sum(y_train)); neg = len(y_train) - pos
            params["scale_pos_weight"] = neg / max(pos, 1)
        return XGBClassifier(random_state=seed, eval_metric=["aucpr", "logloss"], **params)
    raise ValueError(f"Unknown model type: {kind}")


def feature_importance(model) -> np.ndarray:
    if isinstance(model, Pipeline):
        return np.abs(model.named_steps["clf"].coef_[0])
    return np.asarray(model.feature_importances_)


def run_one(run_cfg: dict, cfg: dict, train, val, test, info: dict) -> dict:
    seed = cfg["seed"]
    tr = undersample(train, run_cfg.get("neg_sample_frac", 1.0), seed)
    fset = run_cfg.get("feature_set", "full")
    feats = FEATURE_SETS[fset]
    X_tr, y_tr = build_features(tr)[feats], tr[TARGET].values
    X_val, y_val = build_features(val)[feats], val[TARGET].values
    X_te, y_te = build_features(test)[feats], test[TARGET].values

    model = build_model(run_cfg["model"], run_cfg["params"], y_tr, seed)

    with mlflow.start_run(run_name=run_cfg["name"]) as run:
        mlflow.set_tags({"model_type": run_cfg["model"], "dataset": "PaySim (ealaxi/paysim1)",
                         "feature_set": fset})
        mlflow.log_params({"model_type": run_cfg["model"], "feature_set": fset,
                           "features": ",".join(feats),
                           "neg_sample_frac": run_cfg.get("neg_sample_frac", 1.0),
                           "n_features": len(feats), "n_train_used": len(tr),
                           "train_fraud_rate_used": round(float(y_tr.mean()), 6), **info})
        mlflow.log_params({f"hp_{k}": v for k, v in model.get_params().items()
                           if k in run_cfg["params"] or k == "scale_pos_weight"}
                          if not isinstance(model, Pipeline)
                          else {f"hp_{k}": v for k, v in run_cfg["params"].items()})

        print(f"[train] >>> {run_cfg['name']}: fitting on {len(tr):,} rows ...")
        t0 = time.time()
        if run_cfg["model"] == "xgboost":
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            hist = model.evals_result()["validation_0"]
            # Log the training curve (validation AUPRC / logloss per boosting round).
            for i, (ap, ll) in enumerate(zip(hist["aucpr"], hist["logloss"])):
                mlflow.log_metrics({"curve_val_aucpr": ap, "curve_val_logloss": ll}, step=i)
        else:
            model.fit(X_tr, y_tr)
        train_time = time.time() - t0

        p_val = model.predict_proba(X_val)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        thr = best_f1_threshold(y_val, p_val)
        metrics = {**compute_metrics(y_val, p_val, thr, "val"),
                   **compute_metrics(y_te, p_te, thr, "test"),
                   "threshold": thr, "train_time_sec": train_time}
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            name = run_cfg["name"]
            plot_pr_curve(y_te, p_te, f"{name} - test PR curve", tmp / "pr_curve_test.png")
            plot_roc_curve(y_te, p_te, f"{name} - test ROC curve", tmp / "roc_curve_test.png")
            plot_confusion(y_te, p_te, thr, f"{name} - test confusion matrix", tmp / "confusion_matrix_test.png")
            plot_importance(feats, feature_importance(model), f"{name} - feature importance",
                            tmp / "feature_importance.png")
            (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
            mlflow.log_artifacts(str(tmp), artifact_path="evaluation")
        mlflow.log_artifact(str(ROOT / "configs" / "config.yaml"), artifact_path="config")

        sig = infer_signature(X_val.head(100), p_val[:100])
        mlflow.sklearn.log_model(model, artifact_path="model", signature=sig, input_example=X_val.head(3))

        print(f"[train]     val AUPRC={metrics['val_auprc']:.4f}  test AUPRC={metrics['test_auprc']:.4f}  "
              f"test P={metrics['test_precision']:.3f} R={metrics['test_recall']:.3f} "
              f"F1={metrics['test_f1']:.3f}  ({train_time:.1f}s)")
        return {"name": run_cfg["name"], "run_id": run.info.run_id, "model": model,
                "model_type": run_cfg["model"], "threshold": thr, "metrics": metrics,
                "features": feats, "feature_set": fset}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--run", default=None, help="name of a single run from the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    np.random.seed(cfg["seed"])

    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    runs = cfg["runs"] if args.run is None else [r for r in cfg["runs"] if r["name"] == args.run]
    if not runs:
        sys.exit(f"No run named {args.run!r} in {args.config}")

    train, val, test, info = prepare_data(cfg)
    results = [run_one(r, cfg, train, val, test, info) for r in runs]

    key = cfg["output"]["selection_metric"]
    # Only full-feature runs are candidates; the ablation run is for analysis.
    candidates = [r for r in results if r["feature_set"] == "full"] or results
    best = max(candidates, key=lambda r: (r["metrics"][key], r["metrics"]["val_f1"]))
    out = ROOT / cfg["output"]["best_model_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best["model"], "model_type": best["model_type"], "run_name": best["name"],
        "run_id": best["run_id"], "threshold": best["threshold"], "features": best["features"],
        "modelled_types": cfg["data"]["modelled_types"], "metrics": best["metrics"],
    }, out, compress=3)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("best_model", "true")

    print("\n[train] Summary (selected by", key + "):")
    for r in sorted(results, key=lambda r: -r["metrics"][key]):
        m = r["metrics"]
        print(f"   {r['name']:<34} val_auprc={m['val_auprc']:.4f}  test_auprc={m['test_auprc']:.4f}  "
              f"test_f1={m['test_f1']:.4f}{'   <- best' if r is best else ''}")
    print(f"[train] Best model saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
