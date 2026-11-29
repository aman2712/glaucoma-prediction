import pandas as pd
import pytest

from glaucoma_project.shared.data.common_split import build_common_split, check_common_split


def test_builds_the_split_with_counts_and_moved_images(export, tmp_path):
    root, _ = export
    folder = tmp_path / "common"
    summary = build_common_split(root, folder)
    table = pd.read_csv(folder / "all.csv")
    assert summary["images"] == len(table) == 44
    assert summary["moved_images"] == 0
    assert summary["counts"]["train"] == {"classification": 16, "segmentation": 12}
    assert {"analysis_group", "original_split"} <= set(table.columns)
    assert (folder / "changes.csv").exists()
    assert (folder / "common_split.json").exists()


def test_refuses_to_overwrite_an_existing_split(export, tmp_path):
    root, _ = export
    build_common_split(root, tmp_path / "common")
    with pytest.raises(FileExistsError):
        build_common_split(root, tmp_path / "common")


def test_check_passes_for_a_true_copy_and_fails_for_a_changed_one(export, tmp_path):
    root, _ = export
    folder = tmp_path / "common"
    build_common_split(root, folder)
    check_common_split(root, folder)

    changed = pd.read_csv(folder / "all.csv", dtype=str, keep_default_na=False)
    changed.loc[0, "split"] = "validation"
    changed.to_csv(folder / "all.csv", index=False)
    with pytest.raises(ValueError, match="is different"):
        check_common_split(root, folder)
