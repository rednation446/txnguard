"""Prediction pipeline: raw transactions in, fraud probability + risk indicators out.

Usage:
    python src/predict.py --input samples/sample_transactions.csv
    python src/predict.py --input my_file.xlsx --output predictions.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import FEATURE_DESCRIPTIONS, RAW_COLUMNS, build_features, validate_input

DEFAULT_MODEL = ROOT / "models" / "best_model.joblib"


class FraudPredictor:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Train first with `python src/train.py`.")
        b = joblib.load(model_path)
        self.model = b["model"]
        self.model_type = b["model_type"]
        self.threshold = float(b["threshold"])
        self.features = b["features"]
        self.modelled_types = b["modelled_types"]
        self.run_name = b.get("run_name", "")
        self.run_id = b.get("run_id", "")
        self.metrics = b.get("metrics", {})

    # ---- per-row feature contributions ("why was this flagged?") -------------------
    def _contributions(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_type == "xgboost":
            import xgboost as xgb
            contrib = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
            return contrib[:, :-1]  # drop the bias column
        if isinstance(self.model, Pipeline):
            Z = self.model[:-1].transform(X)
            return Z * self.model.named_steps["clf"].coef_[0]
        return self._forest_contributions(X)

    def _forest_contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-row feature contributions for a random forest (path decomposition).

        Following each row's path down a tree, every split changes the predicted fraud
        probability; that change is credited to the feature used in the split. Averaged
        over all trees, the contributions add up to (prediction - base rate).
        """
        from scipy.sparse import csr_matrix

        Xv = X.values.astype(np.float32)
        n_feat = Xv.shape[1]
        pos = list(self.model.classes_).index(1)
        total = np.zeros((Xv.shape[0], n_feat))
        for est in self.model.estimators_:
            t = est.tree_
            val = t.value[:, 0, :]
            prob = val[:, pos] / np.clip(val.sum(axis=1), 1e-12, None)
            parent = np.full(t.node_count, -1)
            for side in (t.children_left, t.children_right):
                kids = np.where(side >= 0)[0]
                parent[side[kids]] = kids
            nodes = np.where(parent >= 0)[0]
            delta = prob[nodes] - prob[parent[nodes]]
            M = csr_matrix((delta, (nodes, t.feature[parent[nodes]])), shape=(t.node_count, n_feat))
            total += (est.decision_path(Xv) @ M).toarray()
        return total / len(self.model.estimators_)

    def predict(self, df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
        df = validate_input(df)
        out = df.copy()
        out["fraud_probability"] = 0.0
        out["prediction"] = "Normal"
        out["top_risk_indicators"] = "Type not seen in fraud cases (rule: low risk)"

        mask = df["type"].isin(self.modelled_types).values
        if mask.any():
            X = build_features(df[mask])[self.features]
            prob = self.model.predict_proba(X)[:, 1]
            contrib = self._contributions(X)
            reasons = []
            for row in contrib:
                idx = [i for i in np.argsort(-row)[:top_k] if row[i] > 0]
                reasons.append("; ".join(FEATURE_DESCRIPTIONS[self.features[i]] for i in idx)
                               or "No strong risk signal")
            out.loc[mask, "fraud_probability"] = prob
            out.loc[mask, "prediction"] = np.where(prob >= self.threshold, "Suspicious", "Normal")
            out.loc[mask, "top_risk_indicators"] = reasons
        out["fraud_probability"] = out["fraud_probability"].round(4)
        return out


def read_any(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV or Excel file with PaySim columns")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--output", default=None, help="optional path to save predictions as CSV")
    args = ap.parse_args()

    pred = FraudPredictor(args.model)
    res = pred.predict(read_any(args.input))
    cols = ["type"] + [c for c in RAW_COLUMNS if c not in ("type", "step")][:1] + \
           ["fraud_probability", "prediction", "top_risk_indicators"]
    if "isFraud" in res.columns:
        cols.insert(2, "isFraud")
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(f"Model: {pred.run_name} ({pred.model_type}), threshold={pred.threshold:.3f}")
    print(res[cols].to_string(index=False))
    print(f"\n{(res.prediction == 'Suspicious').sum()} of {len(res)} transactions flagged as suspicious.")
    if args.output:
        res.to_csv(args.output, index=False)
        print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
