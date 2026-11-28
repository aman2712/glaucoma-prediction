import pytest

from glaucoma_project.shared.data.audit import audit_export
from glaucoma_project.shared.files import read_table


def test_a_valid_export_passes(export):
    root, table = export
    audited, summary = audit_export(root)
    assert audited.equals(table)
    assert summary["classification_counts"]["train"] == 16


def test_a_missing_export_says_what_is_wrong(tmp_path):
    with pytest.raises(FileNotFoundError, match="incomplete"):
        audit_export(tmp_path / "missing")


def test_a_changed_split_file_is_caught(export):
    root, _ = export
    with (root / "splits" / "all.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="integrity"):
        audit_export(root)


def test_a_per_split_file_that_disagrees_with_all_csv_is_caught(export):
    root, _ = export
    path = root / "splits" / "train_classification.csv"
    damaged = read_table(path)
    damaged.loc[0, "binary_label"] = "1"
    damaged.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differ"):
        audit_export(root)


def test_a_patient_in_two_splits_is_rejected(export, rewrite_export):
    root, table = export
    table.loc[[0, 16], "patient_id"] = "shared_patient"
    rewrite_export(root, table)
    with pytest.raises(ValueError, match="appears in two splits"):
        audit_export(root)


def test_a_papila_suspect_cannot_be_labelled_glaucoma(export, rewrite_export):
    root, table = export
    first_papila = table[table["split"] == "external_test"].index[0]
    table.loc[first_papila, "original_label"] = "2"
    rewrite_export(root, table)
    with pytest.raises(ValueError, match="label mapping"):
        audit_export(root)


def test_a_split_holding_the_wrong_dataset_is_rejected(export, rewrite_export):
    root, table = export
    table.loc[0, ["dataset", "chaksu_release"]] = ["papila", ""]
    rewrite_export(root, table)
    with pytest.raises(ValueError, match="in the wrong split"):
        audit_export(root)
