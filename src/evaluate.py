"""Evaluate the saved best model on the held-out (time-based) test set.

Writes to artifacts/: metrics.json, plots, a comparison table of all MLflow runs,
and a small demo sample (samples/sample_transactions.csv) for the app.

Usage:
    python src/evaluate.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow
import pandas as pd
import yaml

from src.features import RAW_COLUMNS, TARGET, build_features, load_raw, time_split
from src.metrics_utils import compute_metrics, plot_confusion, plot_pr_curve, plot_roc_curve
from src.predict import FraudPredictor

ART = ROOT / "artifacts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))
    ART.mkdir(exist_ok=True)

    pred = FraudPredictor(ROOT / cfg["output"]["best_model_path"])
    df = load_raw(cfg["data"]["raw_path"])
    full = df.copy()
    df = df[df["type"].isin(cfg["data"]["modelled_types"])]
    _, _, test = time_split(df, cfg["data"]["test_fraction"], cfg["data"]["val_fraction"])

    X, y = build_features(test)[pred.features], test[TARGET].values
    p = pred.model.predict_proba(X)[:, 1]
    m = compute_metrics(y, p, pred.threshold, "test")
    m.update({"model": pred.run_name, "threshold": pred.threshold, "n_test": len(test),
              "n_test_fraud": int(y.sum())})
    (ART / "metrics.json").write_text(json.dumps(m, indent=2))
    plot_pr_curve(y, p, f"Best model ({pred.run_name}) - test", ART / "pr_curve.png")
    plot_roc_curve(y, p, f"Best model ({pred.run_name}) - test", ART / "roc_curve.png")
    plot_confusion(y, p, pred.threshold, f"Best model ({pred.run_name}) - test", ART / "confusion_matrix.png")

    # Comparison table of all runs in the experiment.
    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_uri"]).as_uri())
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment_name"]])
    keep = ["tags.mlflow.runName", "params.model_type", "params.feature_set", "params.neg_sample_frac", "metrics.val_auprc",
            "metrics.test_auprc", "metrics.test_roc_auc", "metrics.test_precision", "metrics.test_recall",
            "metrics.test_f1", "metrics.train_time_sec"]
    table = runs[[c for c in keep if c in runs.columns]].copy()
    table.columns = [c.split(".", 1)[1] for c in table.columns]
    table = table.rename(columns={"mlflow.runName": "run"}).sort_values("val_auprc", ascending=False)
    table.to_csv(ART / "run_comparison.csv", index=False)
    try:
        md = table.round(4).to_markdown(index=False)
    except ImportError:  # tabulate not installed
        md = table.round(4).to_string(index=False)
    (ART / "run_comparison.md").write_text(md)

    # Small demo file for the app: a few fraud + legit test rows and some other types.
    _, _, full_test = time_split(full, cfg["data"]["test_fraction"], cfg["data"]["val_fraction"])
    fr = full_test[full_test[TARGET] == 1].sample(n=min(8, int(full_test[TARGET].sum())), random_state=1)
    lg = full_test[full_test[TARGET] == 0].sample(n=22, random_state=1)
    sample = pd.concat([fr, lg]).sample(frac=1, random_state=2)[RAW_COLUMNS + [TARGET]]
    (ROOT / "samples").mkdir(exist_ok=True)
    sample.to_csv(ROOT / "samples" / "sample_transactions.csv", index=False)

    print(json.dumps(m, indent=2))
    print("\nRun comparison:\n", table.round(4).to_string(index=False))
    print(f"\nSaved metrics, plots and run comparison to {ART.relative_to(ROOT)}/ "
          f"and a demo file to samples/sample_transactions.csv")


if __name__ == "__main__":
    main()
