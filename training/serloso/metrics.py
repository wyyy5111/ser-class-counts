"""Metrics, pooling across folds, bootstrap CIs and paired comparisons."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)


def compute_metrics(y_true, y_pred, probs=None, n_classes=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max()) + 1)
    present = np.unique(y_true)
    recalls = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    uar = float(np.mean(recalls)) if len(recalls) else 0.0
    war = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    per_class = np.full(n_classes, np.nan)
    per_class[present] = recalls
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes)).tolist()
    out = {
        "uar": uar,
        "war": war,
        "f1_macro": f1m,
        "n": int(len(y_true)),
        "per_class_recall": per_class.tolist(),
        "confusion": cm,
    }
    if probs is not None:
        out.update(calibration(np.asarray(probs), y_true, y_pred))
    return out


def calibration(probs, y_true, y_pred, n_bins=10):
    conf = probs.max(axis=1)
    correct = (y_pred == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[0]) & (conf <= bins[1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    nll = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-8, 1.0)).mean())
    return {"ece": float(ece), "nll": nll}


def pool_predictions(y_true_list, y_pred_list, probs_list, n_classes):
    y_true = np.concatenate([np.asarray(x) for x in y_true_list])
    y_pred = np.concatenate([np.asarray(x) for x in y_pred_list])
    probs = np.concatenate([np.asarray(x) for x in probs_list]) if probs_list[0] is not None else None
    return compute_metrics(y_true, y_pred, probs, n_classes)


def bootstrap_uar_ci(y_true, y_pred, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = np.unique(y_true)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize_folds(fold_metrics):
    keys = ["uar", "war", "f1_macro", "ece"]
    out = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics if k in m and np.isfinite(m[k])]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if vals else float("nan")
    out["n_folds"] = len(fold_metrics)
    return out


def paired_wilcoxon(a, b):
    """Paired fold-level test.  Returns (stat, p) or None when n < 6."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 6 or np.allclose(a, b):
        return None
    try:
        stat, p = wilcoxon(a, b)
        return float(stat), float(p)
    except Exception:
        return None
