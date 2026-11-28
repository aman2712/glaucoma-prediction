"""Predicted cup-to-disc ratios for every classification photo, for models that take them as input.

The frozen Baseline A U-Net only needs the photo, so this also covers photos that have no expert
masks. No expert mask or label is used.

Usage: python -m glaucoma_project.baselines.measurements_model.measurements.classification_inputs --out FILE
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from glaucoma_project import PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.measurements_model.measurements.cdr import measure
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_masks
from glaucoma_project.family3_fusion_measurement.adapt import adapt_batchnorm
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.data.segmentation import PhotographDataset, read_image
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import read_record, sha256_file
from glaucoma_project.shared.runtime import pick_device

BASELINE_MANIFEST = REPO_ROOT / "docs" / "frozen_baseline_a_common_split.json"
RATIOS = ["vcdr", "hcdr", "area_cdr"]


def predicted_measurements(rows, model, root=PREPARED_ROOT, batch_size=8):
    """One row per photo: image_id and the three ratios (NaN when no disc is found)."""
    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        images = torch.stack([read_image(root / path, "RGB") for path in batch.segmentation_image])
        masks = predict_masks(model, images)
        for image_id, mask in zip(batch.image_id, masks):
            values = measure(mask[0].numpy(), mask[1].numpy())
            records.append({"image_id": image_id, **{ratio: values[ratio] for ratio in RATIOS}})
    return pd.DataFrame(records, columns=["image_id", *RATIOS])


def repo_relative(path):
    """The path relative to the repository, whether it was given relative or absolute."""
    return str(Path(path).resolve().relative_to(REPO_ROOT))


def adapted_measurements(rows, model, root, device, batch_size=8):
    """Like predicted_measurements, but first re-estimate the batch-norm statistics on these photos
    (no labels or masks are read). The model passed in is not changed."""
    loader = DataLoader(PhotographDataset(rows, root), batch_size=batch_size)
    adapted = adapt_batchnorm(model, loader, device)
    return predicted_measurements(rows, adapted, root, batch_size)


def write_measurements(out, manifest=BASELINE_MANIFEST, root=PREPARED_ROOT, adapt=False):
    """Measure every classification photo of every split with the U-Net recorded in manifest.
    With adapt=True each split first re-estimates the batch-norm statistics. Writes out and a
    .json summary next to it, and won't overwrite."""
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    record = read_record(manifest)
    weights = REPO_ROOT / record["files"]["segmentation_weights"]["path"]
    device = pick_device()
    model = load_model(weights.parent, device=device)

    rows = pd.concat(load_common_split().values(), ignore_index=True)
    parts = []
    for part in load_common_split().values():
        if adapt:
            parts.append(adapted_measurements(part, model, root, device))
        else:
            parts.append(predicted_measurements(part, model, root))
    ratios = pd.concat(parts, ignore_index=True)
    table = rows[["image_id", "dataset", "split", "analysis_group", "binary_label"]].merge(
        ratios, on="image_id", validate="one_to_one")

    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    write_json(out.with_suffix(".json"), {
        "segmentation_weights_sha256": record["files"]["segmentation_weights"]["sha256"],
        "baseline_manifest": repo_relative(manifest), "csv_sha256": sha256_file(out),
        "adapted_batch_norm": adapt, "images": len(table), "no_disc_found": int(table.vcdr.isna().sum()),
        "images_per_split": table.split.value_counts().to_dict()})
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=BASELINE_MANIFEST,
                        help="frozen record whose U-Net weights are used (default: Baseline A)")
    parser.add_argument("--adapt", action="store_true", help="re-estimate batch-norm statistics on each split")
    args = parser.parse_args()
    print(write_measurements(args.out, args.manifest, adapt=args.adapt).groupby("split").size())
