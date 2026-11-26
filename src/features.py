"""Shared data loading and feature engineering for TxnGuard.

The same `build_features` function is used during training, evaluation and in the
prediction app, so a transaction is always turned into features the same way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Raw PaySim columns the pipeline needs (nameOrig / nameDest / isFlaggedFraud are dropped).
RAW_COLUMNS = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
]
TARGET = "isFraud"
ALL_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

FEATURES = [
    "is_transfer",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "error_balance_orig",
    "error_balance_dest",
    "orig_emptied",
    "dest_zero_before_after",
    "amount_to_orig_balance",
    "hour_of_day",
]

# Feature sets. "no_balance_checks" drops the three features that test whether the
# balances add up. In PaySim these capture a quirk of the simulator (balances of
# fraud victims/receivers are often not updated), so this set is used as an ablation
# to measure how much of the score depends on that quirk.
BALANCE_CHECK_FEATURES = ["error_balance_orig", "error_balance_dest", "dest_zero_before_after"]
FEATURE_SETS = {
    "full": FEATURES,
    "no_balance_checks": [f for f in FEATURES if f not in BALANCE_CHECK_FEATURES],
}

# Plain-language descriptions, used to show "top risk indicators" in the app.
FEATURE_DESCRIPTIONS = {
    "is_transfer": "Transaction type is TRANSFER",
    "amount": "Transaction amount",
    "oldbalanceOrg": "Sender balance before the transaction",
    "newbalanceOrig": "Sender balance after the transaction",
    "oldbalanceDest": "Receiver balance before the transaction",
    "newbalanceDest": "Receiver balance after the transaction",
    "error_balance_orig": "Sender balance does not add up (old - amount != new)",
    "error_balance_dest": "Receiver balance does not add up (old + amount != new)",
    "orig_emptied": "Sender account emptied by this transaction",
    "dest_zero_before_after": "Receiver balance is zero before and after",
    "amount_to_orig_balance": "Amount relative to sender's balance",
    "hour_of_day": "Hour of day (step mod 24)",
}

DTYPES = {
    "step": "int32", "type": "category", "amount": "float64",
    "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
    "oldbalanceDest": "float64", "newbalanceDest": "float64",
    "isFraud": "int8",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the PaySim CSV with only the needed columns and compact dtypes."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/data_download.py` first."
        )
    return pd.read_csv(path, usecols=RAW_COLUMNS + [TARGET], dtype=DTYPES)


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Check an uploaded/inference DataFrame has the required raw columns."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df.copy()
    out["type"] = out["type"].astype(str).str.upper().str.strip()
    for c in RAW_COLUMNS:
        if c != "type":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if out[RAW_COLUMNS].isna().any().any():
        bad = out[RAW_COLUMNS].isna().any(axis=1).sum()
        raise ValueError(f"{bad} row(s) have missing or non-numeric values in required columns.")
    unknown = sorted(set(out["type"]) - set(ALL_TYPES))
    if unknown:
        raise ValueError(f"Unknown transaction type(s): {unknown}. Expected one of {ALL_TYPES}.")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw PaySim-style columns into the model's feature matrix."""
    amt = df["amount"].astype(float)
    ob_o, nb_o = df["oldbalanceOrg"].astype(float), df["newbalanceOrig"].astype(float)
    ob_d, nb_d = df["oldbalanceDest"].astype(float), df["newbalanceDest"].astype(float)

    X = pd.DataFrame(index=df.index)
    X["is_transfer"] = (df["type"].astype(str) == "TRANSFER").astype(np.int8)
    X["amount"] = amt
    X["oldbalanceOrg"] = ob_o
    X["newbalanceOrig"] = nb_o
    X["oldbalanceDest"] = ob_d
    X["newbalanceDest"] = nb_d
    X["error_balance_orig"] = nb_o + amt - ob_o
    X["error_balance_dest"] = ob_d + amt - nb_d
    X["orig_emptied"] = ((ob_o > 0) & (nb_o == 0)).astype(np.int8)
    X["dest_zero_before_after"] = ((ob_d == 0) & (nb_d == 0)).astype(np.int8)
    X["amount_to_orig_balance"] = amt / (ob_o + 1.0)
    X["hour_of_day"] = (df["step"].astype(int) % 24).astype(np.int8)
    return X[FEATURES]


def signed_log1p(x):
    """log1p that keeps the sign; used to tame heavy-tailed amounts for linear models."""
    return np.sign(x) * np.log1p(np.abs(x))


def time_split(df: pd.DataFrame, test_fraction: float, val_fraction: float):
    """Split by time (`step`) so the model is always tested on later transactions."""
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_fraction)
    trainval, test = df.iloc[: n - n_test], df.iloc[n - n_test:]
    n_val = int(len(trainval) * val_fraction)
    train, val = trainval.iloc[: len(trainval) - n_val], trainval.iloc[len(trainval) - n_val:]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
