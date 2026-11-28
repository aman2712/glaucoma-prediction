"""A small loader for the prepared classification photos, using NumPy only (no torch).

The test sets can only be loaded on purpose: pass internal_evaluation=True for the CHAKSU
in-domain test and external_evaluation=True for PAPILA, once the model is final.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline_files import read_csv

IMAGENET_MEAN = np.array([.485, .456, .406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([.229, .224, .225], dtype=np.float32)[:, None, None]
# the dataset and CHAKSU release each split must come from
SOURCES = {
    "train": ("chaksu", "train"),
    "validation": ("chaksu", "train"),
    "in_domain_test": ("chaksu", "test"),
    "external_test": ("papila", ""),
}


class ClassificationData:
    def __init__(self, prepared, partition="train", internal_evaluation=False, external_evaluation=False):
        if partition not in SOURCES:
            raise ValueError(f"partition must be one of {list(SOURCES)}")
        if partition == "in_domain_test" and not internal_evaluation:
            raise ValueError("Load the CHAKSU in-domain test only once the model and its settings are final.")
        if partition == "external_test" and not external_evaluation:
            raise ValueError("Load PAPILA only once the model and its threshold are final.")
        self.root = Path(prepared)
        self.rows = read_csv(self.root / "splits" / f"{partition}_classification.csv")
        dataset, release = SOURCES[partition]
        if any(row["dataset"] != dataset for row in self.rows):
            raise ValueError(f"{partition} has photos from the wrong dataset")
        if release and any(row.get("chaksu_release") != release for row in self.rows):
            raise ValueError(f"{partition} has photos from the wrong CHAKSU release")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        """The normalised photo (3 x H x W), its label and its image ID."""
        row = self.rows[index]
        with Image.open(self.root / row["classification_image"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255
        return (rgb - IMAGENET_MEAN) / IMAGENET_STD, int(row["binary_label"]), row["image_id"]
