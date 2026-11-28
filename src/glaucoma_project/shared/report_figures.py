"""Example figure for the reports. It shows real patient photos, so it is saved under runs/
(ignored by git) and never committed.

Usage: python -m glaucoma_project.shared.report_figures --out runs/report/qualitative_examples.png
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from glaucoma_project import REPO_ROOT
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_masks
from glaucoma_project.shared.data.segmentation import SegmentationDataset
from glaucoma_project.shared.freeze import read_record
from glaucoma_project.shared.runtime import pick_device

BASELINE_MANIFEST = REPO_ROOT / "docs" / "frozen_baseline_a_common_split.json"
TEST_SPLIT = "in_domain_test"
DISC, CUP = "#00b4d8", "#f4a100"


def per_image_errors(measurements, scores, split=TEST_SPLIT):
    """One row per image: label, score, expert and predicted vertical ratio, and the gap between them."""
    part = measurements[measurements.split == split]
    expert = part[part.source == "expert"].set_index("image_id").vcdr.rename("expert_vcdr")
    predicted = part[part.source == "predicted"].set_index("image_id").vcdr.rename("predicted_vcdr")
    table = pd.concat([expert, predicted], axis=1).dropna()
    table["error"] = (table.predicted_vcdr - table.expert_vcdr).abs()
    given = scores[(scores.split == split) & (scores.source == "predicted")].set_index("image_id")
    return table.join(given[["binary_label", "score"]], how="inner").reset_index()


def typical(group):
    """The image whose error is closest to the group's median error."""
    distance = (group.error - group.error.median()).abs()
    return group.iloc[distance.argmin()].image_id


def pick_examples(errors, threshold):
    """Three images picked by a rule, not by eye: a typical correctly cleared healthy eye, a typical
    correctly flagged glaucoma eye, and the image with the largest error."""
    healthy = errors[(errors.binary_label == 0) & (errors.score < threshold)]
    glaucoma = errors[(errors.binary_label == 1) & (errors.score >= threshold)]
    if healthy.empty or glaucoma.empty:
        raise ValueError("Need at least one correctly classified image of each class")
    return {"healthy": typical(healthy), "glaucoma": typical(glaucoma),
            "largest error": errors.loc[errors.error.idxmax(), "image_id"]}


def crop_box(disc_mask, margin=1.0, size=512):
    """A square (top, bottom, left, right) centred on the disc, with margin x the disc width on each side."""
    rows = np.flatnonzero(disc_mask.any(axis=1))
    cols = np.flatnonzero(disc_mask.any(axis=0))
    centre_r = (rows[0] + rows[-1]) / 2
    centre_c = (cols[0] + cols[-1]) / 2
    half = max(rows[-1] - rows[0], cols[-1] - cols[0]) * (1 + margin) / 2
    half = min(half, size / 2)
    top = int(max(0, min(size - 2 * half, centre_r - half)))
    left = int(max(0, min(size - 2 * half, centre_c - half)))
    return top, top + int(2 * half), left, left + int(2 * half)


def qualitative_figure(out, manifest=BASELINE_MANIFEST):
    """Expert outlines (solid) and the network's outlines (dashed) on three CHAKSU test photos."""
    record = read_record(manifest)
    weights = REPO_ROOT / record["files"]["segmentation_weights"]["path"]
    classifier = joblib.load(REPO_ROOT / record["files"]["classifier_predicted"]["path"])
    measurements = pd.read_csv(REPO_ROOT / "runs" / "final" / "common_split" / "measurements_test.csv")
    scores = pd.read_csv(REPO_ROOT / "runs" / "final" / "common_split" / "scores.csv")
    errors = per_image_errors(measurements, scores)
    chosen = pick_examples(errors, classifier["threshold"])

    dataset = SegmentationDataset(TEST_SPLIT)
    model = load_model(weights.parent, device=pick_device())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, (name, image_id) in zip(axes, chosen.items()):
        index = int(np.flatnonzero(dataset.table.image_id == image_id)[0])
        item = dataset[index]
        predicted = predict_masks(model, item["image"][None])[0].numpy().astype(float)
        expert = item["mask"].numpy()
        top, bottom, left, right = crop_box(expert[0] > 0)
        ax.imshow(item["image"].permute(1, 2, 0).numpy()[top:bottom, left:right])
        for channel, colour in [(0, DISC), (1, CUP)]:
            for mask, style in [(expert, "solid"), (predicted, "dashed")]:
                part = mask[channel, top:bottom, left:right]
                if part.any():
                    ax.contour(part, levels=[0.5], colors=colour, linewidths=1.3, linestyles=style)
        row = errors[errors.image_id == image_id].iloc[0]
        ax.set_title(f"{name}\nvertical ratio: expert {row.expert_vcdr:.2f}, model {row.predicted_vcdr:.2f}",
                     fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(chosen)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "report" / "qualitative_examples.png")
    print(qualitative_figure(parser.parse_args().out))
