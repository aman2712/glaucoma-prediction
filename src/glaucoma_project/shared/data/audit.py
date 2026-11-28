"""Checks on the prepared data before any model reads an image.

Only the split tables are read, never the test images. The first problem found stops everything.
"""
import json
from pathlib import Path

from glaucoma_project import PREPARED_ROOT
from glaucoma_project.shared.data.segmentation import SPLITS
from glaucoma_project.shared.files import read_table
from glaucoma_project.shared.freeze import sha256_file

REQUIRED_COLUMNS = {
    "image_id", "dataset", "chaksu_release", "camera", "patient_id", "patient_id_verified",
    "pixel_sha256", "group_id", "split", "classification_eligible", "segmentation_eligible", "binary_label",
    "original_label", "classification_image",
}
# which dataset and CHAKSU release each split must come from
ROLES = {"train": ("chaksu", "train"), "validation": ("chaksu", "train"),
         "in_domain_test": ("chaksu", "test"), "external_test": ("papila", "")}
LABELS = {"chaksu": {"NORMAL": "0", "GLAUCOMA SUSPECT": "1"}, "papila": {"0": "0", "1": "1"}}
IDENTITY_COLUMNS = ("patient_id", "pixel_sha256", "group_id")


def audit_export(root=PREPARED_ROOT):
    """Return the split table and its summary, or raise if anything is missing, changed or leaks
    between splits."""
    root = Path(root)
    check_files_exist(root)
    summary = json.loads((root / "splits" / "split_summary.json").read_text())
    check_hashes(root, summary)
    table = read_table(root / "splits" / "all.csv")
    check_table(table)
    check_split_files(root, table, summary)
    if summary.get("near_duplicate_reviews_pending", 0):
        raise ValueError("Finish the near-duplicate review before training")
    active = table[table["split"].isin(SPLITS)]
    check_roles(active)
    check_labels(active[active.classification_eligible == "1"])
    check_no_leaks(active)
    return table, summary


def check_files_exist(root):
    needed = [root / "prepared_manifest.csv", root / "splits" / "all.csv", root / "splits" / "split_summary.json"]
    for name in SPLITS:
        needed.append(root / "splits" / f"{name}_classification.csv")
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        raise FileNotFoundError("The prepared data is incomplete. Rebuild it with data_pipeline/prepare_data.py "
                                "(don't recreate a split by hand). Missing:\n" + "\n".join(missing))


def check_hashes(root, summary):
    """The split table and manifest must be exactly the files the pipeline wrote."""
    for key, path in [("all_splits_sha256", root / "splits" / "all.csv"),
                      ("manifest_sha256", root / "prepared_manifest.csv")]:
        if not summary.get(key) or sha256_file(path) != summary[key]:
            raise ValueError(f"Data integrity check failed: {key}")


def check_table(table):
    missing = REQUIRED_COLUMNS - set(table)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    if table.empty or table.image_id.duplicated().any() or (table.image_id == "").any():
        raise ValueError("Empty or repeated image ID in all.csv")
    if not table.classification_eligible.isin(["0", "1"]).all():
        raise ValueError("Invalid classification eligibility flag")
    if (table.pixel_sha256 == "").any() or (table.group_id == "").any():
        raise ValueError("Missing pixel hash or group ID")


def sorted_by_id(frame, columns):
    return frame.sort_values("image_id").reset_index(drop=True)[list(columns)]


def check_split_files(root, table, summary):
    """Each per-split CSV must hold exactly the eligible rows of all.csv, and the expected count."""
    for name in SPLITS:
        part = read_table(root / "splits" / f"{name}_classification.csv")
        expected = table[(table["split"] == name) & (table.classification_eligible == "1")]
        if set(part.columns) != set(table.columns):
            raise ValueError(f"{name}: columns differ from all.csv")
        if not sorted_by_id(part, table.columns).equals(sorted_by_id(expected, table.columns)):
            raise ValueError(f"{name}: rows differ from all.csv")
        if len(part) != summary.get("classification_counts", {}).get(name):
            raise ValueError(f"{name}: count differs from the split summary")


def check_roles(active):
    """CHAKSU train release only in train/validation, CHAKSU test release only in the in-domain
    test, PAPILA only in the external test."""
    for row in active.itertuples():
        if (row.dataset, row.chaksu_release) != ROLES[row.split]:
            raise ValueError(f"Dataset or release in the wrong split: {row.image_id}")


def clean_label(label):
    """Upper case, single spaces, and fix the 'SUSUPECT' typo in the CHAKSU files."""
    return " ".join(label.upper().split()).replace("SUSUPECT", "SUSPECT")


def check_labels(eligible):
    if not eligible.binary_label.isin(["0", "1"]).all():
        raise ValueError("Label is not 0 or 1")
    for row in eligible.itertuples():
        if LABELS[row.dataset].get(clean_label(row.original_label)) != row.binary_label:
            raise ValueError(f"Unexpected label mapping: {row.image_id}")
    papila = eligible[eligible.dataset == "papila"]
    if ((papila.patient_id == "") | (papila.patient_id_verified != "1")).any():
        raise ValueError("Every PAPILA image needs a verified patient ID")


def check_no_leaks(active):
    """A known patient, pixel hash or duplicate group may never appear in two splits."""
    for column in IDENTITY_COLUMNS:
        known = active[active[column] != ""]
        if (known.groupby(column)["split"].nunique() > 1).any():
            raise ValueError(f"A known {column} appears in two splits; fix it in the data pipeline")
