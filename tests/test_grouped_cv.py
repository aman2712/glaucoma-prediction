import pandas as pd
import pytest

from glaucoma_project.family1_image_classifier.grouped_cv import assignments, task_settings


def make_development():
    """200 photos, two eyes per patient, half the patients with glaucoma."""
    return pd.DataFrame([{"image_id": f"image_{i}", "analysis_group": f"patient_{i // 2}",
                          "binary_label": (i // 2) % 2} for i in range(200)])


def test_both_eyes_stay_together_and_every_photo_is_held_out_once():
    data = make_development()
    table = assignments(data)
    held = table[table.role == "held"]
    assert len(held) == len(data)
    assert not held.image_id.duplicated().any()
    for _, rows in table.groupby("fold"):
        assert (rows.groupby("analysis_group").role.nunique() == 1).all()
        assert set(rows.image_id) == set(data.image_id)


def test_the_folds_do_not_depend_on_row_order():
    a = assignments(make_development())
    b = assignments(make_development().sample(frac=1, random_state=42))
    pd.testing.assert_frame_equal(a, b)


def test_a_missing_group_or_repeated_id_is_refused():
    data = make_development()
    data.loc[0, "analysis_group"] = ""
    with pytest.raises(ValueError):
        assignments(data)
    data = make_development()
    data.loc[0, "image_id"] = data.loc[1, "image_id"]
    with pytest.raises(ValueError):
        assignments(data)


def test_tasks_cover_every_fold_network_and_seed_once():
    settings = [task_settings(task) for task in range(30)]
    assert len(set(settings)) == 30
    assert settings[0] == (0, "resnet_reference", 2440)
    assert settings[5] == (0, "efficientnet", 2442)
    with pytest.raises(ValueError):
        task_settings(30)
