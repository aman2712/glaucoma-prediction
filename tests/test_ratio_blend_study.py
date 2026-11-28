from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from glaucoma_project import REPO_ROOT
from glaucoma_project.baselines.measurements_model.measurements.classification_inputs import (adapted_measurements,
                                                                                              repo_relative)
from glaucoma_project.family3_fusion_measurement import ratio_blend_study as rb
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.freeze import sha256_file

from test_robust_final import StubNet, rows_with_labels

CPU = torch.device("cpu")
RATIOS = ["vcdr", "hcdr", "area_cdr"]
TEST_SETS = ("in_domain_test", "external_test")


def test_adapted_measurements_give_three_ratios_per_row_and_leave_the_model_alone(tmp_path):
    _, table = rows_with_labels(tmp_path)
    model = StubNet()
    before = model.norm.running_mean.clone()
    measured = adapted_measurements(table, model, tmp_path, CPU)
    assert list(measured.columns) == ["image_id", *RATIOS]
    assert list(measured.image_id) == list(table.image_id)
    glaucoma = table.binary_label.values == 1
    assert measured[glaucoma].vcdr.mean() > measured[~glaucoma].vcdr.mean()
    assert torch.equal(model.norm.running_mean, before)


def write_scores(path, image_ids, **columns):
    pd.DataFrame({"image_id": image_ids, **columns}).to_csv(path, index=False)


@pytest.fixture
def study(export, common_split, tmp_path):
    """Made-up held-out image logits, test image logits, new ratios and two reference scores."""
    rng = np.random.default_rng(0)
    parts = load_common_split(common_split)
    development = pd.concat([parts["train"], parts["validation"]], ignore_index=True)
    label = development.binary_label.astype(int).to_numpy()
    for seed in (1, 2):
        folder = tmp_path / "score_blend" / f"seed{seed}"
        folder.mkdir(parents=True)
        write_scores(folder / "oof_logits.csv", development.image_id, label=label,
                     analysis_group=development.analysis_group, logit=label + rng.normal(0, 1, len(label)))

    final = tmp_path / "score_blend" / "final"
    final.mkdir()
    for name in TEST_SETS:
        rows = parts[name]
        y = rows.binary_label.astype(int).to_numpy()
        write_scores(final / f"{name}.csv", rows.image_id, label=y, analysis_group=rows.analysis_group,
                     image_logit=y + rng.normal(0, 1, len(y)), blend_logit=y + rng.normal(0, 1, len(y)))

    everything = pd.concat([development] + [parts[name] for name in TEST_SETS], ignore_index=True)
    write_scores(tmp_path / "measurements.csv", everything.image_id,
                 **{c: rng.uniform(0.2, 0.8, len(everything)) for c in RATIOS})

    tests = pd.concat([parts[name].assign(split=name) for name in TEST_SETS])
    write_scores(tmp_path / "x5_scores.csv", tests.image_id, split=tests.split,
                 binary_label=tests.binary_label.astype(float), score=rng.uniform(size=len(tests)))
    write_scores(tmp_path / "baseline_scores.csv", tests.image_id, split=tests.split, source="predicted",
                 score=rng.uniform(size=len(tests)))

    return {"name": "x9", "runs_dir": str(tmp_path / "runs"), "image_runs_dir": str(tmp_path / "score_blend"),
            "image_scores": str(tmp_path / "score_blend" / "final"), "measurements": str(tmp_path / "measurements.csv"),
            "references": {"robust_segmentation": str(tmp_path / "x5_scores.csv"),
                           "measurement_baseline": str(tmp_path / "baseline_scores.csv")},
            "n_folds": 2, "fold_seed": 2440, "seeds": [1, 2], "c_grid": [0.1, 1], "n_bootstrap": 30, "bootstrap_seed": 0}


def test_fitting_uses_p01b_scores_with_the_new_ratios_and_writes_to_its_own_folder(study, tmp_path):
    summary = rb.fit_study(study)
    assert summary["c"] in study["c_grid"]
    assert {"image_only_auc", "blend_cv_auc"} <= set(summary)
    assert (tmp_path / "runs" / "blend.joblib").is_file()
    assert (tmp_path / "runs" / "development.json").is_file()
    assert not (tmp_path / "score_blend" / "blend.joblib").exists()  # score_blend's folder is not touched
    with pytest.raises(FileExistsError):
        rb.fit_study(study)


def test_scoring_writes_the_tables_and_runs_only_once(study, tmp_path, monkeypatch):
    rb.fit_study(study)
    files = {"blend": tmp_path / "runs" / "blend.joblib", "measurements": tmp_path / "measurements.csv"}
    record = {"files": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in files.items()}}
    monkeypatch.setattr(rb, "read_record", lambda manifest: record)
    out = tmp_path / "scores"
    rb.score_test_sets(study, out, manifest=tmp_path / "m.json")
    table = pd.read_csv(out / "external_test.csv")
    assert {"image_id", "label", "analysis_group", "image_logit", "score_blend_logit", "blend_logit"} <= set(table.columns)
    assert not table.blend_logit.isna().any()
    with pytest.raises(FileExistsError):
        rb.score_test_sets(study, out, manifest=tmp_path / "m.json")


def test_the_analysis_compares_the_blend_with_every_reference(study, tmp_path, monkeypatch):
    rb.fit_study(study)
    monkeypatch.setattr(rb, "read_record", lambda manifest: {"files": {}})
    rb.score_test_sets(study, tmp_path / "scores", manifest=tmp_path / "m.json")
    tables = rb.analyse_study(study, tmp_path / "scores", tmp_path / "analysis")
    primary = tables["primary"]
    secondary = tables["secondary"]
    assert set(primary.partition) == set(TEST_SETS)
    assert set(primary.comparison) == {"x9 blend minus robust_segmentation"}
    assert set(secondary.comparison) == {"x9 blend minus image score", "x9 blend minus score_blend",
                                         "x9 blend minus measurement_baseline"}
    assert {"difference", "ci_low", "ci_high", "auc_a", "auc_b"} <= set(primary.columns)
    assert (primary.n > 0).all()


def test_a_path_is_recorded_relative_to_the_repository(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    assert repo_relative(Path("docs/records/frozen/robust_segmentation.json")) == "docs/records/frozen/robust_segmentation.json"
    assert repo_relative(REPO_ROOT / "docs" / "records" / "frozen" / "robust_segmentation.json") == "docs/records/frozen/robust_segmentation.json"
