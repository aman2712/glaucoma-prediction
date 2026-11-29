"""A small made-up dataset in the same format as the prepared data, so the code can be tested
without any patient photos."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from glaucoma_project.shared.data.segmentation import SPLITS
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import sha256_file

SIZES = {"train": 16, "validation": 12, "in_domain_test": 8, "external_test": 8}


def build_export(root):
    """Write random-noise photos and their split table under root. Labels alternate 0, 1, 0, 1, ..."""
    rng = np.random.default_rng(2440)
    rows = []
    for split, count in SIZES.items():
        if split == "external_test":
            dataset, release, camera = "papila", "", "Topcon"
        else:
            dataset, camera = "chaksu", "Remidio"
            release = "test" if split == "in_domain_test" else "train"
        for i in range(count):
            image_id = f"{dataset}_{split}_{i:03d}"
            label = i % 2
            relative = f"prepared/{dataset}/{image_id}/image_224.png"
            pixels = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            (root / relative).parent.mkdir(parents=True)
            Image.fromarray(pixels).save(root / relative)

            patient = f"papila_{i // 2:03d}" if dataset == "papila" else ""  # two PAPILA eyes per patient
            if dataset == "papila":
                original_label = str(label)
            else:
                original_label = "GLAUCOMA SUSPECT" if label else "NORMAL"
            rows.append({
                "image_id": image_id, "dataset": dataset, "chaksu_release": release, "camera": camera,
                "patient_id": patient, "patient_id_verified": "1" if dataset == "papila" else "0",
                "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                "group_id": patient or image_id, "split": split, "classification_eligible": "1",
                "segmentation_eligible": "1" if i % 4 else "0",
                "binary_label": str(label), "original_label": original_label,
                "classification_image": relative})
    table = pd.DataFrame(rows)
    write_export(root, table)
    return table


def write_export(root, table):
    """Write the manifest, split tables and a matching summary for this table."""
    (root / "splits").mkdir(exist_ok=True)
    table.to_csv(root / "prepared_manifest.csv", index=False)
    table.to_csv(root / "splits" / "all.csv", index=False)
    eligible = table[table.classification_eligible == "1"]
    for name in SPLITS:
        eligible[eligible["split"] == name].to_csv(root / "splits" / f"{name}_classification.csv", index=False)
    counts = {name: int((eligible["split"] == name).sum()) for name in SPLITS}
    write_json(root / "splits" / "split_summary.json", {
        "status": "PROVISIONAL", "near_duplicate_reviews_pending": 0,
        "all_splits_sha256": sha256_file(root / "splits" / "all.csv"),
        "manifest_sha256": sha256_file(root / "prepared_manifest.csv"),
        "classification_counts": counts})


@pytest.fixture
def export(tmp_path):
    """(root, table) of a fresh made-up dataset."""
    return tmp_path, build_export(tmp_path)


@pytest.fixture
def common_split(export, tmp_path):
    """The common split of the made-up dataset, in its own folder."""
    from glaucoma_project.shared.data.common_split import build_common_split
    build_common_split(export[0], tmp_path / "common")
    return tmp_path / "common"


@pytest.fixture
def rewrite_export():
    return write_export
