"""Confidence intervals by resampling whole patient groups."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from glaucoma_project.shared.evaluation.screening import confusion_metrics, ranking_metrics, validated_scores

METRICS = ["auroc", "average_precision", "sensitivity", "specificity", "balanced_accuracy", "brier"]


def some_metrics(y, p, threshold):
    values = {**ranking_metrics(y, p), **confusion_metrics(y, p, threshold), "brier": brier_score_loss(y, p)}
    return {name: values[name] for name in METRICS}


def grouped_bootstrap(predictions, threshold, seed, iterations):
    """95% intervals for METRICS at a fixed threshold.

    predictions needs the columns label, probability and analysis_group. We draw whole groups so
    images of the same patient stay together. The intervals only show how the score would vary on
    other test images, not what happens if the model is trained again.
    """
    predictions = predictions.reset_index(drop=True)
    groups = list(predictions.groupby("analysis_group").indices.values())
    if len(groups) < 2:
        raise ValueError("Need at least two groups to bootstrap")
    y, p = validated_scores(predictions.label, predictions.probability)

    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(iterations):
        picked = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[i] for i in picked])
        samples.append(some_metrics(y[rows], p[rows], threshold))
    samples = pd.DataFrame(samples)

    estimate = some_metrics(y, p, threshold)
    table = []
    for name in METRICS:
        valid = samples[name].dropna()  # e.g. sensitivity is undefined in a resample with no positives
        if len(valid) >= 2:
            low, high = np.quantile(valid, [0.025, 0.975])
        else:
            low, high = np.nan, np.nan
        table.append({"metric": name, "estimate": estimate[name], "lower_95": low, "upper_95": high,
                      "valid_resamples": len(valid), "requested_resamples": iterations,
                      "bootstrap_groups": len(groups)})
    return pd.DataFrame(table)
