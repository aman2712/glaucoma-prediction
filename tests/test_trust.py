import numpy as np
import pandas as pd
import pytest

from glaucoma_project.family3_fusion_measurement import trust


def fake_results(tmp_path):
    """Saved test results for 40 made-up photos: 20 CHAKSU (two cameras) and 20 PAPILA."""
    rng = np.random.default_rng(0)
    rows = []
    for split, cameras in [("in_domain_test", ["Remidio", "Bosch"]), ("external_test", ["Topcon"])]:
        for i in range(20):
            label = float(i % 4 == 0)
            rows.append({"image_id": f"{split}_{i}", "split": split, "binary_label": label,
                         "score": float(np.clip(0.6 * label + rng.uniform(0, 0.5), 0, 1)),
                         "camera": cameras[i % len(cameras)], "vcdr": 0.4 + 0.2 * label,
                         "expert_vcdr": 0.3 + 0.3 * label, "dice_disc": 0.9, "dice_cup": 0.7})
    table = pd.DataFrame(rows)
    table[["image_id", "split", "binary_label", "score"]].to_csv(tmp_path / "scores.csv", index=False)
    table.drop(columns="score").to_csv(tmp_path / "measurements_test.csv", index=False)
    return tmp_path


def test_each_photo_gets_one_outcome():
    assert trust.outcome(1, 0.9, 0.5) == "caught"
    assert trust.outcome(1, 0.1, 0.5) == "missed"
    assert trust.outcome(0, 0.9, 0.5) == "false alarm"
    assert trust.outcome(0, 0.1, 0.5) == "cleared"


def test_the_post_hoc_threshold_catches_the_asked_share():
    results = pd.DataFrame({"split": "external_test", "binary_label": [1, 1, 1, 1, 0],
                            "score": [0.9, 0.7, 0.5, 0.3, 0.2]})
    assert trust.threshold_for_sensitivity(results, "external_test", 0.5) == 0.7
    assert trust.threshold_for_sensitivity(results, "external_test", 0.75) == 0.5
    assert trust.threshold_for_sensitivity(results, "external_test", 1.0) == 0.3


def test_a_camera_with_few_glaucoma_photos_is_marked(tmp_path):
    results = trust.load_results(fake_results(tmp_path))
    cameras = trust.by_camera(results, 0.5)
    assert set(cameras.camera) == {"Remidio", "Bosch", "Topcon"}
    # Remidio and Topcon get 5 glaucoma photos each, Bosch none
    assert set(cameras[cameras.too_few_to_judge].camera) == {"Bosch"}


def test_everything_is_written_and_the_figure_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(trust, "frozen_threshold", lambda: 0.5)
    tables = trust.write_all(out=tmp_path / "out", test_dir=fake_results(tmp_path))
    written = {path.name for path in (tmp_path / "out").iterdir()}
    assert written == {f"{name}.csv" for name in tables} | {"trust.png"}
    assert list(tables["test_sets"].test_set) == ["CHAKSU test", "PAPILA"]
    assert tables["thresholds"]["PAPILA sensitivity"].iloc[2] >= 0.9


def test_a_scored_photo_without_measurements_is_an_error(tmp_path):
    folder = fake_results(tmp_path)
    measurements = pd.read_csv(folder / "measurements_test.csv")
    measurements.iloc[1:].to_csv(folder / "measurements_test.csv", index=False)
    with pytest.raises(ValueError, match="no saved measurements"):
        trust.load_results(folder)


def test_paired_comparisons_use_only_the_photos_both_models_scored():
    names = [f"i{k}" for k in range(40)]
    label = np.tile([0, 1], 20)
    scored = lambda values, ids: pd.DataFrame({"image_id": ids, "score": values})
    models = {"good": scored(label + np.linspace(0, 0.2, 40), names), "poor": scored(np.linspace(0, 1, 40)[:30], names[:30])}
    truth = pd.DataFrame({"image_id": names, "binary_label": label, "analysis_group": names})
    table = trust.paired_comparisons({"external_test": models}, [("good", "poor")], truth, n_bootstrap=50, seed=0)
    row = table.iloc[0]
    assert (row.test_set, row.first, row.second, row.photos, row.glaucoma) == ("PAPILA", "good", "poor", 30, 15)
    assert row.difference > 0 and row.ci_low <= row.difference <= row.ci_high


def test_calibration_is_reported_for_each_model():
    results = pd.DataFrame({"split": ["in_domain_test"] * 4 + ["external_test"] * 4,
                            "binary_label": [0.0, 1.0] * 4, "score": [0.5] * 8})
    table = trust.calibration_by_model({"a": results, "b": results.assign(score=results.binary_label)})
    assert sorted(set(table.model)) == ["a", "b"] and len(table) == 4
    assert table[table.model == "b"].brier.max() == 0 and np.allclose(table[table.model == "a"].brier, 0.25)
