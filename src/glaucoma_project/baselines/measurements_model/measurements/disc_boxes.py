"""Square crop boxes around the predicted optic disc, for X2.

Each camera shows the disc at a different size. Cutting a square whose side is a fixed multiple of
the disc size puts every camera on the same scale. Photos with no disc found keep the whole photo.
No expert mask or label is used.

Usage: python -m glaucoma_project.baselines.measurements_model.measurements.disc_boxes --out FILE
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glaucoma_project import PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.measurements_model.measurements.cdr import largest_component
from glaucoma_project.baselines.measurements_model.measurements.classification_inputs import BASELINE_MANIFEST
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_masks
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.data.crops import BOX_COLUMNS
from glaucoma_project.shared.data.segmentation import read_image
from glaucoma_project.shared.freeze import read_record, sha256_file
from glaucoma_project.shared.runtime import pick_device

SIDE_FACTOR = 3.0
MIN_SIDE = 100  # pixels of the 512 px photo; smaller boxes are stray blobs (the smallest real CHAKSU box is 147)


def crop_box(disc, factor=SIDE_FACTOR):
    """(left, top, right, bottom) of a square centred on the disc, factor times the disc's longer
    side. The box may go past the photo's edge. No disc, or a tiny box, gives the whole photo."""
    whole_photo = (0, 0, disc.shape[1], disc.shape[0])
    blob = largest_component(disc > 0)
    if not blob.any():
        return whole_photo
    rows = np.flatnonzero(blob.any(axis=1))
    cols = np.flatnonzero(blob.any(axis=0))
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1
    half = factor * max(bottom - top, right - left) / 2
    if 2 * half < MIN_SIDE:
        return whole_photo
    centre_y = (top + bottom) / 2
    centre_x = (left + right) / 2
    return (round(centre_x - half), round(centre_y - half), round(centre_x + half), round(centre_y + half))


def predicted_boxes(rows, model, root=PREPARED_ROOT, batch_size=8):
    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start:start + batch_size]
        images = torch.stack([read_image(root / path, "RGB") for path in batch.segmentation_image])
        for image_id, masks in zip(batch.image_id, predict_masks(model, images)):
            box = crop_box(masks[0].numpy())
            records.append({"image_id": image_id, **dict(zip(BOX_COLUMNS, box))})
    return pd.DataFrame(records, columns=["image_id", *BOX_COLUMNS])


def write_boxes(out, manifest=BASELINE_MANIFEST, root=PREPARED_ROOT):
    """A box for every classification photo, from the U-Net recorded in manifest. Won't overwrite."""
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    record = read_record(manifest)
    weights = REPO_ROOT / record["files"]["segmentation_weights"]["path"]
    model = load_model(weights.parent, device=pick_device())
    rows = pd.concat(load_common_split().values(), ignore_index=True)
    table = predicted_boxes(rows, model, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print("sha256", sha256_file(out))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(len(write_boxes(parser.parse_args().out)), "boxes")
