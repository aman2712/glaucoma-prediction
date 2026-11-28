"""Metrics for a probability score used as a screening test with a fixed cutoff.

A metric that can't be computed (for example sensitivity when there are no positives) is NaN, not 0.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             roc_auc_score, roc_curve)

ECE_BINS = 10


def validated_scores(y, p):
    """Check that labels are 0/1 and probabilities are between 0 and 1, then return them as arrays."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Expected two non-empty 1-D arrays of the same length")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be between 0 and 1")
    return y.astype(int), p


def ratio(top, bottom):
    if bottom == 0:
        return float("nan")
    return float(top / bottom)


def ranking_metrics(y, p):
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "average_precision": float("nan")}
    return {"auroc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p))}


def confusion_metrics(y, p, threshold):
    """Rates and counts when we flag every image with p >= threshold."""
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {"sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "accuracy": ratio(tp + tn, len(y)),
            "precision": ratio(tp, tp + fp),
            "npv": ratio(tn, tn + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def reliability_table(y, p, n_bins):
    """Split scores into equal-width bins. For each bin: mean score, share that had glaucoma, count."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    table = pd.DataFrame({"bin": bins, "score": p, "observed": y})
    table = table.groupby("bin").agg(mean_score=("score", "mean"), observed_rate=("observed", "mean"),
                                     count=("score", "size"))
    return table.reset_index(drop=True)


def calibration_metrics(y, p):
    """Brier score, log loss and expected calibration error (ECE)."""
    table = reliability_table(y, p, ECE_BINS)
    gaps = (table.observed_rate - table.mean_score).abs()
    ece = (table["count"] * gaps).sum() / len(y)
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {"brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
            f"ece_{ECE_BINS}_bins": float(ece)}


def metric_values(y, p, threshold=0.5):
    """Every screening metric at this threshold, with the sample size and prevalence."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    y, p = validated_scores(y, p)
    return {"n": len(y), "positives": int(y.sum()), "negatives": int((1 - y).sum()),
            "prevalence": float(y.mean()), "threshold": threshold,
            **ranking_metrics(y, p), **calibration_metrics(y, p), **confusion_metrics(y, p, threshold)}


def select_threshold(y, p, target_sensitivity=0.90):
    """Of all cutoffs that reach the target sensitivity here, pick the one with the best specificity
    (if two tie, the higher cutoff). New data may not reach the same sensitivity."""
    y, p = validated_scores(y, p)
    if len(np.unique(y)) != 2 or not 0 < target_sensitivity <= 1:
        raise ValueError("Need both classes and a target sensitivity between 0 and 1")
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    candidates = np.flatnonzero(np.isfinite(thresholds) & (tpr >= target_sensitivity))
    best = max(candidates, key=lambda i: (1 - fpr[i], thresholds[i]))
    return float(thresholds[best])
