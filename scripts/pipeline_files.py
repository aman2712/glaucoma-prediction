"""Reading and writing the pipeline's CSV, JSON and config files."""
import csv
import hashlib
import json
from pathlib import Path

DATASET_ROOTS = ("chaksu_train_root", "chaksu_test_root", "papila_root")
MASK_REFERENCES = ("STAPLE", "Majority", "Median")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    """Read config.json. The dataset folders in it are relative to the config file."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for key in DATASET_ROOTS:
        config[key] = str((path.parent / config[key]).resolve())
    if config["chaksu_mask_reference"] not in MASK_REFERENCES:
        raise ValueError(f"chaksu_mask_reference must be one of {MASK_REFERENCES}")
    if config["papila_reference_expert"] not in (1, 2):
        raise ValueError("papila_reference_expert must be 1 or 2")
    return config


def dataset_root(config, row):
    """The folder a row's image_path is relative to."""
    if row["dataset"] == "papila":
        return Path(config["papila_root"])
    return Path(config[f"chaksu_{row['chaksu_release']}_root"])
