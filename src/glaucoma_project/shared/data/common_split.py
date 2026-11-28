"""The one split every model uses, saved in splits/.

It is the data pipeline's split plus the extra patient grouping from effective_splits.py. It was
written once and committed, so no model recomputes it.

Build:  python -m glaucoma_project.shared.data.common_split           (won't overwrite)
Check:  python -m glaucoma_project.shared.data.common_split --check   (rebuild and compare)
"""
import argparse
import tempfile
from pathlib import Path

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT
from glaucoma_project.shared.data.audit import audit_export
from glaucoma_project.shared.data.effective_splits import effective_split, partition_rows
from glaucoma_project.shared.data.segmentation import SPLITS
from glaucoma_project.shared.files import read_table, write_json
from glaucoma_project.shared.freeze import sha256_file


def count_images(table):
    """How many images of each split each task can use."""
    counts = {}
    for name in SPLITS:
        in_split = table["split"] == name
        counts[name] = {"classification": int((in_split & (table.classification_eligible == "1")).sum()),
                        "segmentation": int((in_split & (table.segmentation_eligible == "1")).sum())}
    return counts


def build_common_split(root=PREPARED_ROOT, directory=COMMON_SPLIT_DIR):
    """Check the prepared data, apply the grouping rule and write all.csv, changes.csv and
    common_split.json into a new folder."""
    table, _ = audit_export(root)
    split, _ = effective_split(table)
    directory.mkdir(parents=True)  # fails if the folder already exists
    split.to_csv(directory / "all.csv", index=False)

    moved = split[split["split"] != split.original_split]
    moved[["image_id", "original_split", "split", "split_change_reason"]].to_csv(directory / "changes.csv", index=False)

    summary = {"source_all_csv_sha256": sha256_file(root / "splits" / "all.csv"),
               "all_csv_sha256": sha256_file(directory / "all.csv"),
               "images": len(split), "counts": count_images(split), "moved_images": len(moved)}
    write_json(directory / "common_split.json", summary)
    return summary


def load_common_split(directory=COMMON_SPLIT_DIR):
    """The classification rows of each split, read from the committed all.csv."""
    table = read_table(Path(directory) / "all.csv")
    return {name: partition_rows(table, name) for name in SPLITS}


def check_common_split(root=PREPARED_ROOT, directory=COMMON_SPLIT_DIR):
    """Rebuild the split from the local data and make sure every image lands in the same split and
    group. Pixel hashes can differ between machines, so only split and group are compared."""
    columns = ["image_id", "split", "analysis_group"]
    with tempfile.TemporaryDirectory() as scratch:
        build_common_split(root, Path(scratch) / "rebuilt")
        rebuilt = read_table(Path(scratch) / "rebuilt" / "all.csv")[columns]
    committed = read_table(directory / "all.csv")[columns]
    rebuilt = rebuilt.sort_values("image_id").reset_index(drop=True)
    committed = committed.sort_values("image_id").reset_index(drop=True)
    if not rebuilt.equals(committed):
        raise ValueError("The committed split is different from the one rebuilt from your data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the committed split")
    if parser.parse_args().check:
        check_common_split()
        print("The committed split matches your data.")
    else:
        print(build_common_split())
