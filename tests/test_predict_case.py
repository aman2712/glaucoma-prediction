import joblib
import pandas as pd
import pytest
import torch

from glaucoma_project.family3_fusion_measurement import predict_case as pc
from glaucoma_project.family3_fusion_measurement import robust_final as rf

from test_robust_final import CONFIG, MEASUREMENT_BASELINE, StubNet, paint_by_label
from test_robust_segmentation import write_rows

CPU = torch.device("cpu")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A tiny split with test photos, a frozen stub model and classifier, and a recorded score file."""
    names = [(f"t{i}", "Remidio", "train") for i in range(8)] + [(f"v{i}", "Remidio", "validation") for i in range(4)]
    names += [(f"p{i}", "Topcon", "external_test") for i in range(4)]
    splits = write_rows(tmp_path, names)
    table = pd.read_csv(splits / "all.csv")
    table["binary_label"] = [i % 2 for i in range(len(table))]
    table["analysis_group"] = table.image_id
    paint_by_label(tmp_path, table)
    table.to_csv(splits / "all.csv", index=False)

    joblib.dump(rf.fit_classifier(StubNet(), table, tmp_path, CONFIG, CPU, MEASUREMENT_BASELINE),
                tmp_path / "classifier.joblib")
    (tmp_path / "classifier.yaml").write_text("features: [vcdr, hcdr, area_cdr]\n")
    (tmp_path / "variant.yaml").write_text("run_name: x9\nencoder: resnet18\nbatch_size: 2\nnum_workers: 0\n")
    study = {"name": "x9", "final_seed": 1, "variant_config": str(tmp_path / "variant.yaml"),
             "classifier_config": str(tmp_path / "classifier.yaml"), "runs_dir": str(tmp_path / "runs")}
    recorded = tmp_path / "runs" / "test"
    recorded.mkdir(parents=True)
    pd.DataFrame({"image_id": ["p1"], "split": ["external_test"], "binary_label": [1.0], "score": [0.5]}).to_csv(
        recorded / "scores.csv", index=False)

    record = {"files": {"segmentation_weights": {"path": str(tmp_path / "best.pt")},
                        "classifier": {"path": str(tmp_path / "classifier.joblib")}}}
    monkeypatch.setattr(pc, "read_record", lambda manifest: record)
    monkeypatch.setattr(pc, "load_model", lambda *args, **kwargs: StubNet())
    return study, tmp_path, splits


def test_a_case_gets_ratios_a_score_and_its_recorded_score(setup):
    study, root, splits = setup
    result = pc.predict_case("p1", root, CPU, splits, study)
    assert 0 < result["ratios"]["vcdr"] < 1
    assert 0 <= result["score"] <= 1
    assert result["recorded_score"] == 0.5
    text = pc.report(result)
    assert "PAPILA test" in text
    assert "True label  glaucoma" in text
    assert "Result" in text


def test_a_bright_photo_is_flagged_and_a_dark_one_is_not(setup):
    study, root, splits = setup
    glaucoma = pc.predict_case("p1", root, CPU, splits, study)  # label 1, so painted bright: a big cup
    healthy = pc.predict_case("p0", root, CPU, splits, study)
    assert glaucoma["score"] > healthy["score"]
    assert "Decision    glaucoma suspect" in pc.report(glaucoma)


def test_the_picture_is_saved(setup, tmp_path):
    study, root, splits = setup
    path = pc.save_picture(pc.predict_case("p0", root, CPU, splits, study), tmp_path / "demo" / "p0.png")
    assert path.stat().st_size > 0


def test_an_unknown_case_is_refused_with_example_ids(setup):
    _, _, splits = setup
    with pytest.raises(ValueError, match="IDs look like: p0"):
        pc.find_case("nope", splits)


def test_a_photo_without_a_usable_outline_is_refused(setup):
    _, _, splits = setup
    table = pd.read_csv(splits / "all.csv")
    table.loc[table.image_id == "p2", "segmentation_eligible"] = 0
    table.to_csv(splits / "all.csv", index=False)
    with pytest.raises(ValueError, match="no usable expert outline"):
        pc.find_case("p2", splits)


def test_a_suspect_label_is_named_as_such():
    assert pc.label_text(float("nan")).startswith("suspect")
    assert pc.label_text(1.0) == "glaucoma"


def test_the_failure_case_is_the_lowest_scored_papila_glaucoma_eye(tmp_path):
    folder = tmp_path / "runs" / "test"
    folder.mkdir(parents=True)
    pd.DataFrame({"image_id": ["a", "b", "c", "d"],
                  "split": ["external_test", "external_test", "external_test", "in_domain_test"],
                  "binary_label": [1.0, 1.0, 0.0, 1.0],
                  "score": [0.30, 0.05, 0.01, 0.001]}).to_csv(folder / "scores.csv", index=False)
    # c is healthy and d is CHAKSU, so neither counts even though they score lower
    assert pc.worst_missed_glaucoma({"runs_dir": str(tmp_path / "runs")}) == "b"
