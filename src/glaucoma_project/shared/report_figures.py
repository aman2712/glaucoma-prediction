"""Example figures for the reports. They show photos from the public datasets.

    python -m glaucoma_project.shared.report_figures --cases   the final report's segmentation figure
    python -m glaucoma_project.shared.report_figures           the earlier three-photo figure

The final report's figure (four cropped PAPILA eyes) is part of the report and is saved in
report/figures/. Any other figure with photos goes to runs/, which git ignores.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from glaucoma_project import COMMON_SPLIT_DIR, FROZEN_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.measurements_model.measurements.cdr import measure
from glaucoma_project.baselines.measurements_model.segmentation.predict import (load_model, predict_dataset,
                                                                                predict_masks)
from glaucoma_project.family1_image_classifier.variant_study import load_study, runs_directory
from glaucoma_project.family3_fusion_measurement.predict_case import STUDY, adapt_to_split, frozen_model
from glaucoma_project.shared.evaluation.metrics import dice
from glaucoma_project.shared.data.segmentation import SegmentationDataset
from glaucoma_project.shared.freeze import read_record
from glaucoma_project.shared.runtime import pick_device

BASELINE_MANIFEST = FROZEN_DIR / "measurement_baseline.json"
TEST_SPLIT = "in_domain_test"
CASE_SPLIT = "external_test"
CASE_FIGURE = REPO_ROOT / "report" / "figures" / "qualitative_cases.png"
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


def typical(group, column="error"):
    """The image whose value in ``column`` is closest to the group's median."""
    distance = (group[column] - group[column].median()).abs()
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


def pick_cases(table, threshold):
    """Four photos of the report's figure, each picked by a fixed rule, never by eye:
    the correctly flagged glaucoma eye with the median cup Dice; among photos where the baseline network
    found no disc, the one with the median cup Dice of the robust network; the healthy eye with the highest
    score; and the glaucoma eye with the lowest score. Scores and Dice are the robust network's.
    """
    flagged = table.score >= threshold
    groups = {"typical hit": table[(table.binary_label == 1) & flagged],
              "disc the baseline missed": table[~table.baseline_found_disc.astype(bool)],
              "worst false alarm": table[(table.binary_label == 0) & flagged],
              "worst miss": table[(table.binary_label == 1) & ~flagged]}
    empty = [name for name, group in groups.items() if group.empty]
    if empty:
        raise ValueError(f"No photo for: {', '.join(empty)}")
    return {"typical hit": typical(groups["typical hit"], "robust_cup_dice"),
            "disc the baseline missed": typical(groups["disc the baseline missed"], "robust_cup_dice"),
            "worst false alarm": groups["worst false alarm"].set_index("image_id").score.idxmax(),
            "worst miss": groups["worst miss"].set_index("image_id").score.idxmin()}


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


def both_networks(split=CASE_SPLIT, root=PREPARED_ROOT):
    """The split's photos with expert masks, and the masks of the frozen baseline and robust networks
    (the robust one first re-estimates its batch-norm statistics on the split, as in its evaluation)."""
    device = pick_device()
    dataset = SegmentationDataset(split, root)
    weights = REPO_ROOT / read_record(BASELINE_MANIFEST)["files"]["segmentation_weights"]["path"]
    baseline = load_model(weights.parent, device=device)
    study = load_study(STUDY)
    robust, _, config = frozen_model(study, device)
    robust = adapt_to_split(robust, split, config, root, COMMON_SPLIT_DIR, device)
    expert = torch.stack([dataset[i]["mask"] for i in range(len(dataset))]) > 0.5
    return dataset, expert, {"baseline": predict_dataset(baseline, dataset), "robust": predict_dataset(robust, dataset)}


def case_table(dataset, expert, predicted, scores):
    """One row per labelled photo: what ``pick_cases`` needs."""
    table = pd.DataFrame({"image_id": dataset.table.image_id,
                          "baseline_found_disc": predicted["baseline"][:, 0].flatten(1).any(1).numpy(),
                          "robust_cup_dice": dice(predicted["robust"], expert)[:, 1].numpy()})
    return table.merge(scores[["image_id", "binary_label", "score"]], on="image_id", validate="one_to_one")


def _draw_case(ax, image, expert, model, box):
    """One crop with the expert's outlines (solid) and a network's (dashed)."""
    top, bottom, left, right = box
    ax.imshow(image.permute(1, 2, 0).numpy()[top:bottom, left:right])
    for channel, colour in enumerate((DISC, CUP)):
        for mask, style in ((expert, "solid"), (model, "dashed")):
            part = mask[channel, top:bottom, left:right].numpy().astype(float)
            if part.any():
                ax.contour(part, levels=[0.5], colors=colour, linewidths=1.1, linestyles=style)
    ax.set_xticks([])
    ax.set_yticks([])


def _vertical_ratio(mask):
    value = measure(mask[0].numpy(), mask[1].numpy())["vcdr"]
    return "no disc" if np.isnan(value) else f"{value:.2f}"


def draw_cases(dataset, expert, predicted, scores, chosen, out):
    """Two rows (baseline and robust network) by one column per chosen photo."""
    position = {image_id: i for i, image_id in enumerate(dataset.table.image_id)}
    given = scores.set_index("image_id")
    fig, axes = plt.subplots(2, len(chosen), figsize=(4.8, 3.15), squeeze=False)
    for column, (letter, (name, image_id)) in enumerate(zip("abcd", chosen.items())):
        i = position[image_id]
        image, truth = dataset[i]["image"], expert[i]
        box = crop_box(truth[0].numpy(), margin=0.8)
        label = "glaucoma" if given.binary_label[image_id] == 1 else "healthy"
        axes[0, column].set_title(f"({letter}) {label}\nscore {given.score[image_id]:.3f}\n"
                                  f"expert vCDR {_vertical_ratio(truth)}", fontsize=7)
        for row, network in enumerate(("baseline", "robust")):
            mask = predicted[network][i]
            overlap = dice(mask[None], truth[None])[0, 1].item()
            _draw_case(axes[row, column], image, truth, mask, box)
            axes[row, column].set_xlabel(f"cup Dice {overlap:.2f}\nvCDR {_vertical_ratio(mask)}",
                                         fontsize=6.5, labelpad=1.5)
    for row, network in enumerate(("baseline U-Net", "robust U-Net")):
        axes[row, 0].set_ylabel(network, fontsize=7.5, labelpad=2)
    fig.tight_layout(pad=0.2, w_pad=0.4, h_pad=0.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=350)
    plt.close(fig)
    return out


def cases_figure(out=CASE_FIGURE):
    """Build the report's segmentation figure and print the chosen photos and a check of the masks."""
    dataset, expert, predicted = both_networks()
    study = load_study(STUDY)
    scores = pd.read_csv(runs_directory(study) / "test" / "scores.csv")
    scores = scores[scores.split == CASE_SPLIT]
    threshold = float(joblib.load(REPO_ROOT / read_record(FROZEN_DIR / "robust_segmentation.json")
                                  ["files"]["classifier"]["path"])["threshold"])
    table = case_table(dataset, expert, predicted, scores)
    chosen = pick_cases(table, threshold)
    for network, masks in predicted.items():  # should match the recorded test Dice
        overlap = dice(masks, expert).mean(0)
        print(f"{network}: mean disc Dice {overlap[0]:.3f}, cup Dice {overlap[1]:.3f} on {len(dataset)} photos")
    missed = table[~table.baseline_found_disc]
    print(f"photos with no baseline disc: {len(missed)} labelled, of which the robust network finds a cup "
          f"overlap above 0 in {(missed.robust_cup_dice > 0).sum()}; median robust cup Dice {missed.robust_cup_dice.median():.3f}")
    print(table[table.image_id.isin(chosen.values())].set_index("image_id").loc[list(chosen.values())].to_string())
    print(chosen)
    return draw_cases(dataset, expert, predicted, scores, chosen, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", action="store_true", help="the report's segmentation figure (baseline and robust)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cases:
        print(cases_figure(args.out or CASE_FIGURE))
    else:
        print(qualitative_figure(args.out or REPO_ROOT / "runs" / "report" / "qualitative_examples.png"))
