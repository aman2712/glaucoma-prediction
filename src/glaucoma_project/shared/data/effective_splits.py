"""A stricter version of the pipeline's split.

CHAKSU Bosch photos named P<number>_Image<n> might be the same patient in both CHAKSU releases.
We can't confirm it, so to be safe every such photo is grouped by its P-number. These groups are
joined with the known ones (same patient, same pixels, same duplicate group). Then:

- a group that spans two datasets or two CHAKSU releases, or holds an image that was already
  quarantined, is quarantined (taken out), because it could leak between training and testing;
- a group that spans train and validation moves entirely to train.

The rule looks only at names and IDs, never at the pictures or at any model result.
"""
import re

import pandas as pd

from glaucoma_project.shared.data.segmentation import SPLITS

BOSCH_ID = re.compile(r"chaksu_Bosch_(?:train|test)_P(\d+)_Image[12]", re.IGNORECASE)
GROUP_COLUMNS = ("group_id", "patient_id", "pixel_sha256", "possible_filename_group")


class DisjointSets:
    """Union-find: keeps track of which image IDs belong together.
    The representative of each set is its smallest ID."""

    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]  # shortcut the path as we go
            item = self.parent[item]
        return item

    def union(self, a, b):
        a = self.find(a)
        b = self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def bosch_groups(table):
    """'possible_bosch_P<n>' for Bosch photos with a P-number in their name, '' for all others."""
    numbers = table.image_id.str.extract(r"^" + BOSCH_ID.pattern + r"$", flags=re.IGNORECASE, expand=False)
    is_bosch = (table.dataset == "chaksu") & (table.camera == "Bosch")
    names = numbers.map(lambda n: f"possible_bosch_P{int(n)}" if isinstance(n, str) else "")
    return names.where(is_bosch, "")


def analysis_groups(table):
    """Join every two images that share any ID column. Each image gets its group's representative."""
    sets = DisjointSets(table.image_id)
    for column in GROUP_COLUMNS:
        known = table[table[column] != ""]
        for _, ids in known.groupby(column).image_id:
            first = ids.iloc[0]
            for other in ids.iloc[1:]:
                sets.union(first, other)
    return table.image_id.map(sets.find)


def new_split_for(group):
    """(new split, reason) if the group has to move, otherwise None."""
    splits = set(group["split"])
    releases = set(group.chaksu_release[group.dataset == "chaksu"])
    if any(name.startswith("quarantine") for name in splits):
        return "quarantine_inherited", "component includes previously quarantined image"
    if group.dataset.nunique() > 1:
        return "quarantine_cross_dataset", "possible shared identity across datasets"
    if len(releases) > 1:
        return "quarantine_possible_patient_overlap", "possible Bosch filename identity spans releases"
    if splits == {"train", "validation"}:
        return "train", "possible filename identity crosses development split; keep together in train"
    return None


def partition_rows(table, name):
    """The rows of one split that can be used for classification, with an integer label."""
    rows = table[(table["split"] == name) & (table.classification_eligible == "1")].reset_index(drop=True)
    return rows.assign(binary_label=rows.binary_label.astype(int))


def effective_split(all_rows):
    """Apply the grouping rule. Returns the whole table (with the columns original_split,
    possible_filename_group, analysis_group and split_change_reason added) and the
    classification rows of each split. The input table is not changed."""
    table = all_rows.copy()
    table["original_split"] = table["split"]
    table["possible_filename_group"] = bosch_groups(table)
    table["analysis_group"] = analysis_groups(table)
    table["split_change_reason"] = ""
    for _, group in table.groupby("analysis_group"):
        move = new_split_for(group)
        if move:
            table.loc[group.index, ["split", "split_change_reason"]] = move

    active = table[table["split"].isin(SPLITS)]
    if (active.groupby("analysis_group")["split"].nunique() > 1).any():
        raise ValueError("A group still appears in two splits")
    partitions = {name: partition_rows(table, name) for name in SPLITS}
    for name, rows in partitions.items():
        if set(rows.binary_label) != {0, 1}:
            raise ValueError(f"{name}: only one class is left after grouping")
    return table, partitions


def split_counts(partitions):
    table = []
    for name, rows in partitions.items():
        table.append({"partition": name, "total": len(rows),
                      "negatives": int((rows.binary_label == 0).sum()),
                      "positives": int((rows.binary_label == 1).sum()),
                      "positive_fraction": rows.binary_label.mean()})
    return pd.DataFrame(table)


def save_effective_split(table, partitions, directory):
    """Write the split, the images that moved and the counts. Returns the moved images."""
    directory.mkdir(parents=True)
    table.to_csv(directory / "all.csv", index=False)
    for name, rows in partitions.items():
        rows.to_csv(directory / f"{name}_classification.csv", index=False)
    changes = table[table["split"] != table.original_split]
    changes.to_csv(directory / "changes.csv", index=False)
    split_counts(partitions).to_csv(directory / "counts.csv", index=False)
    return changes
