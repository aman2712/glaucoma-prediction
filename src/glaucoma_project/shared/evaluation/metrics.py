"""Overlap scores for masks shaped (images, channels, height, width), and agreement of two measurements."""
import pandas as pd

EPS = 1e-6  # keeps two empty masks from dividing by zero; they score 1


def dice(pred, target, eps=EPS):
    """Dice for each image and channel."""
    pred, target = pred.float(), target.float()
    overlap = (pred * target).sum(dim=(2, 3))
    total = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (2 * overlap + eps) / (total + eps)


def iou(pred, target, eps=EPS):
    """Intersection over union for each image and channel."""
    pred, target = pred.float(), target.float()
    overlap = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - overlap
    return (overlap + eps) / (union + eps)


def agreement(predicted, expert):
    """Mean absolute error and correlation between two series, skipping missing values."""
    both = pd.concat([predicted, expert], axis=1, keys=["p", "e"]).dropna()
    return {"mae": float((both.p - both.e).abs().mean()),
            "pearson": float(both.p.corr(both.e)),
            "n": len(both)}
