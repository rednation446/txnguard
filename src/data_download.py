"""Download the PaySim dataset from Kaggle into data/paysim.csv.

Usage:
    python src/data_download.py              # real PaySim data (needs Kaggle access)
    python src/data_download.py --synthetic  # small PaySim-shaped fake data, for smoke tests only

Kaggle dataset: https://www.kaggle.com/datasets/ealaxi/paysim1
Authentication: put your Kaggle API token in ~/.kaggle/kaggle.json, or set the
KAGGLE_USERNAME and KAGGLE_KEY environment variables.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "paysim.csv"
KAGGLE_HANDLE = "ealaxi/paysim1"


def download_kaggle(force: bool = False) -> Path:
    if OUT_PATH.exists() and not force:
        print(f"[data] {OUT_PATH} already exists, skipping download (use --force to re-download).")
        return OUT_PATH
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run `pip install -r requirements.txt`.")

    print(f"[data] Downloading {KAGGLE_HANDLE} from Kaggle (about 180 MB zipped, 470 MB unzipped)...")
    src_dir = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    csvs = sorted(src_dir.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    if not csvs:
        sys.exit(f"No CSV found in {src_dir}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(csvs[0], OUT_PATH)
    print(f"[data] Saved {csvs[0].name} -> {OUT_PATH}")
    return OUT_PATH


def make_synthetic(n: int = 200_000, fraud_rate: float = 0.003, seed: int = 0) -> Path:
    """Generate fake data with the PaySim schema. Only for testing the pipeline."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n,
                       p=[0.34, 0.08, 0.35, 0.01, 0.22])
    step = np.sort(rng.integers(1, 744, size=n))
    amount = np.round(rng.lognormal(10.5, 1.3, size=n), 2)
    old_o = np.round(rng.lognormal(10, 2, size=n) * rng.integers(0, 2, size=n), 2)
    new_o = np.maximum(old_o - amount, 0)
    old_d = np.round(rng.lognormal(11, 2, size=n) * rng.integers(0, 2, size=n), 2)
    new_d = old_d + amount
    is_fraud = np.zeros(n, dtype=int)
    cand = np.where(np.isin(types, ["TRANSFER", "CASH_OUT"]))[0]
    fraud_idx = rng.choice(cand, size=int(n * fraud_rate), replace=False)
    is_fraud[fraud_idx] = 1
    # Fraud pattern: account emptied, receiver balances not updated.
    amount[fraud_idx] = old_o[fraud_idx] = np.round(rng.lognormal(12.5, 1.0, size=len(fraud_idx)), 2)
    new_o[fraud_idx] = 0
    noisy = rng.random(len(fraud_idx)) < 0.6
    old_d[fraud_idx[noisy]] = 0
    new_d[fraud_idx[noisy]] = 0
    df = pd.DataFrame({
        "step": step, "type": types, "amount": amount,
        "nameOrig": [f"C{i}" for i in rng.integers(1e8, 1e9, size=n)],
        "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
        "nameDest": [f"C{i}" for i in rng.integers(1e8, 1e9, size=n)],
        "oldbalanceDest": old_d, "newbalanceDest": new_d,
        "isFraud": is_fraud, "isFlaggedFraud": 0,
    })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"[data] Wrote SYNTHETIC data ({n} rows) -> {OUT_PATH}. Do not report results from this.")
    return OUT_PATH


def summarize(path: Path) -> None:
    df = pd.read_csv(path, usecols=["type", "isFraud"])
    print(f"[data] rows={len(df):,}  fraud={df.isFraud.sum():,} ({df.isFraud.mean():.4%})")
    print(df.groupby("type", observed=True)["isFraud"].agg(["count", "sum"]).rename(
        columns={"count": "rows", "sum": "fraud"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="generate fake PaySim-shaped data instead")
    ap.add_argument("--rows", type=int, default=200_000, help="rows for --synthetic")
    ap.add_argument("--force", action="store_true", help="re-download even if data/paysim.csv exists")
    args = ap.parse_args()
    path = make_synthetic(args.rows) if args.synthetic else download_kaggle(args.force)
    summarize(path)
