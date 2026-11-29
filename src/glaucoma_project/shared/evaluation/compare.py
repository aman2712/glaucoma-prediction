"""Compare two scores on the same images with a paired bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def paired_difference(y, pred_a, pred_b, groups, metric, n_bootstrap=2000, seed=0):
    """metric(y, pred_a) minus metric(y, pred_b), with a 95% interval.

    Each resample draws whole groups (patients) and scores both models on the same drawn images.
    Resamples with only one class are skipped. The interval shows test-image sampling, not retraining.
    """
    y = np.asarray(y, dtype=int)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    members = list(pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(np.array))
    if len(members) < 2 or len(np.unique(y)) < 2:
        raise ValueError("Need at least two groups and both classes")

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        picked = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in picked])
        positives = y[rows].sum()
        if 0 < positives < len(rows):
            differences.append(metric(y[rows], a[rows]) - metric(y[rows], b[rows]))
    if len(differences) < 2:
        raise ValueError("Fewer than two usable resamples")

    low, high = np.quantile(differences, [0.025, 0.975])
    value_a = float(metric(y, a))
    value_b = float(metric(y, b))
    return {"n_images": len(y), "n_positives": int(y.sum()), "n_groups": len(members),
            "metric_a": value_a, "metric_b": value_b, "difference": value_a - value_b,
            "ci_low": float(low), "ci_high": float(high),
            "valid_resamples": len(differences), "requested_resamples": n_bootstrap}


def paired_auc_difference(y, score_a, score_b, groups, n_bootstrap=2000, seed=0):
    result = paired_difference(y, score_a, score_b, groups, roc_auc_score, n_bootstrap, seed)
    result["auc_a"] = result.pop("metric_a")
    result["auc_b"] = result.pop("metric_b")
    return result
