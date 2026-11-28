import pandas as pd

from glaucoma_project.shared.data.effective_splits import (DisjointSets, effective_split, partition_rows,
                                                           save_effective_split)


def test_nothing_moves_when_no_ids_overlap(export):
    _, table = export
    split, partitions = effective_split(table)
    assert (split["split"] == split.original_split).all()
    assert len(partitions["train"]) == 16
    assert partitions["train"].binary_label.dtype == int


def test_bosch_p_numbers_are_grouped(export):
    _, table = export
    test_row = table[table["split"] == "in_domain_test"].index[0]
    val_row = table[table["split"] == "validation"].index[0]
    # P10 appears in the train release and the test release
    table.loc[0, ["image_id", "camera"]] = ["chaksu_Bosch_train_P10_Image1", "Bosch"]
    table.loc[test_row, ["image_id", "camera"]] = ["chaksu_Bosch_test_P10_Image2", "Bosch"]
    table.loc[1, "group_id"] = table.loc[0, "group_id"]  # a known duplicate of the P10 train photo
    # P1 appears in train and validation
    table.loc[2, ["image_id", "camera"]] = ["chaksu_Bosch_train_P1_Image1", "Bosch"]
    table.loc[val_row, ["image_id", "camera"]] = ["chaksu_Bosch_train_P1_Image2", "Bosch"]

    split, _ = effective_split(table)
    assert split.loc[[0, 1, test_row], "split"].str.startswith("quarantine").all()  # spans two releases
    assert split.loc[val_row, "split"] == "train"  # kept together in train
    assert split.loc[2, "analysis_group"] == split.loc[val_row, "analysis_group"]
    assert table.loc[val_row, "split"] == "validation"  # the input is not changed


def test_the_result_does_not_depend_on_row_order(export):
    _, table = export
    columns = ["image_id", "split", "analysis_group"]
    a, _ = effective_split(table)
    b, _ = effective_split(table.sample(frac=1, random_state=7))
    a = a[columns].sort_values("image_id").reset_index(drop=True)
    b = b[columns].sort_values("image_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_each_set_is_named_after_its_smallest_id():
    sets = DisjointSets(["c", "a", "b", "d"])
    sets.union("c", "b")
    sets.union("b", "a")
    assert {sets.find(i) for i in "abc"} == {"a"}
    assert sets.find("d") == "d"


def test_the_saved_split_reads_back_the_same(export, tmp_path):
    _, table = export
    split, partitions = effective_split(table)
    changes = save_effective_split(split, partitions, tmp_path / "out")
    saved = pd.read_csv(tmp_path / "out" / "all.csv", dtype=str, keep_default_na=False)
    assert changes.empty
    assert partition_rows(saved, "validation").image_id.tolist() == partitions["validation"].image_id.tolist()
