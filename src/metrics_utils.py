"""Metrics, threshold selection and plots shared by train.py and evaluate.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold that maximises F1 (chosen on the validation set)."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))]) if len(thr) else 0.5


def compute_metrics(y_true, y_prob, threshold: float, prefix: str) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        f"{prefix}_auprc": average_precision_score(y_true, y_prob),
        f"{prefix}_roc_auc": roc_auc_score(y_true, y_prob),
        f"{prefix}_precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y_true, y_pred, zero_division=0),
        f"{prefix}_tp": int(tp), f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn), f"{prefix}_tn": int(tn),
    }


def plot_pr_curve(y_true, y_prob, title: str, path: Path) -> Path:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, lw=2)
    ax.set(xlabel="Recall", ylabel="Precision", title=f"{title}\nAUPRC = {ap:.4f}", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def plot_roc_curve(y_true, y_prob, title: str, path: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{title}\nROC-AUC = {auc:.4f}")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def plot_confusion(y_true, y_prob, threshold: float, title: str, path: Path) -> Path:
    cm = confusion_matrix(y_true, (y_prob >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"],
           xlabel="Predicted", ylabel="Actual", title=f"{title}\nthreshold = {threshold:.3f}")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


def plot_importance(names, values, title: str, path: Path) -> Path:
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(np.array(names)[order], np.array(values)[order])
    ax.set(title=title, xlabel="Importance")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path
