"""measurement_baseline's classification metrics, with bootstrap intervals over images."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

METRICS = ["auc", "sensitivity", "specificity", "sensitivity_at_95_specificity", "auprc", "balanced_accuracy"]


def youden_threshold(y, score):
    """The cutoff where sensitivity + specificity is highest."""
    fpr, tpr, thresholds = roc_curve(y, score)
    return float(thresholds[np.argmax(tpr - fpr)])


def sensitivity_at_specificity(y, score, specificity=0.95):
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= 1 - specificity].max())


def balanced_accuracy(y, decision):
    """Average of sensitivity and specificity for 0/1 decisions."""
    sensitivity = decision[y == 1].mean()
    specificity = (1 - decision[y == 0]).mean()
    return float((sensitivity + specificity) / 2)


def classification_metrics(y, score, threshold):
    flagged = score >= threshold
    return {
        "auc": float(roc_auc_score(y, score)),
        "sensitivity": float(flagged[y == 1].mean()),
        "specificity": float((~flagged[y == 0]).mean()),
        "sensitivity_at_95_specificity": sensitivity_at_specificity(y, score),
        "auprc": float(average_precision_score(y, score)),
        "balanced_accuracy": balanced_accuracy(y, flagged.astype(float)),
    }


def evaluate(y, score, threshold, n_bootstrap=2000, seed=0):
    """Each metric with a 95% interval. Images are resampled; the threshold stays fixed."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    resampled = []
    for _ in range(n_bootstrap):
        rows = rng.integers(0, len(y), len(y))
        if 0 < y[rows].sum() < len(y):  # skip resamples with only one class
            resampled.append(classification_metrics(y[rows], score[rows], threshold))
    low, high = np.percentile(pd.DataFrame(resampled, columns=METRICS), [2.5, 97.5], axis=0)
    value = classification_metrics(y, score, threshold)
    return pd.DataFrame({"value": [value[m] for m in METRICS], "ci_low": low, "ci_high": high}, index=METRICS)
