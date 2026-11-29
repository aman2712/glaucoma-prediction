"""Plots for checking photos against their disc and cup outlines."""
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve

DISC_COLOUR = (0.0, 1.0, 1.0)  # cyan
CUP_COLOUR = (1.0, 1.0, 0.0)   # yellow


def outline(mask, width=5):
    """Edge pixels of a (H, W) mask: the mask minus a slightly shrunk copy of itself."""
    m = mask[None, None]
    shrunk = -F.max_pool2d(-m, width, stride=1, padding=width // 2)
    return (m - shrunk)[0, 0] > 0


def overlay(image, mask):
    """Draw the disc and cup outlines on a photo. Returns (H, W, 3) values from 0 to 1."""
    out = image.clone()
    out[:, outline(mask[0])] = torch.tensor(DISC_COLOUR)[:, None]
    out[:, outline(mask[1])] = torch.tensor(CUP_COLOUR)[:, None]
    return out.permute(1, 2, 0)


def show_overlays(dataset, indices, ncols=4):
    """A grid of photos with the expert outlines."""
    nrows = -(-len(indices) // ncols)  # round up
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, indices):
        item = dataset[i]
        row = dataset.table.iloc[i]
        ax.imshow(overlay(item["image"], item["mask"]).numpy())
        ax.set_title(f"{row['dataset']} · {row['camera']}", fontsize=9)
    fig.tight_layout()
    return fig


def plot_history(history):
    """Training loss and validation Dice for each epoch."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
    left.plot(history["epoch"], history["train_loss"])
    left.set(title="Training loss", xlabel="epoch")
    right.plot(history["epoch"], history["val_dice_disc"], label="disc")
    right.plot(history["epoch"], history["val_dice_cup"], label="cup")
    right.set(title="Validation Dice", xlabel="epoch", ylim=(0.5, 1))
    right.legend()
    fig.tight_layout()
    return fig


def show_comparison(dataset, predicted, indices, scores):
    """Expert outlines on the left, the network's on the right, one photo per row.
    scores holds the (disc, cup) Dice of each photo."""
    fig, axes = plt.subplots(len(indices), 2, figsize=(7, 3.5 * len(indices)), squeeze=False)
    for (expert_ax, predicted_ax), i in zip(axes, indices):
        item = dataset[i]
        expert_ax.imshow(overlay(item["image"], item["mask"]).numpy())
        predicted_ax.imshow(overlay(item["image"], predicted[i].float()).numpy())
        expert_ax.set_title(f"expert · {dataset.table.iloc[i]['camera']}", fontsize=9)
        predicted_ax.set_title(f"predicted · Dice disc {scores[i, 0]:.2f}, cup {scores[i, 1]:.2f}", fontsize=9)
        expert_ax.axis("off")
        predicted_ax.axis("off")
    fig.tight_layout()
    return fig


def plot_roc(curves):
    """ROC curves from {name: (labels, scores)}."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for name, (y, score) in curves.items():
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (validation)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
