import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from glaucoma_project.baselines.image_model.develop import develop
from glaucoma_project.family3_fusion_measurement import study as study_module
from glaucoma_project.family3_fusion_measurement.study import run_names, score_test_sets
from glaucoma_project.shared.analysis import analyse, ensemble
from glaucoma_project.shared.freeze import sha256_file
from glaucoma_project.shared.runtime import git_commit

pytestmark = pytest.mark.filterwarnings("ignore:Software test only")
torch.set_num_threads(2)
CPU = torch.device("cpu")
RECIPE = {"model_name": "resnet18", "pretrained": False, "seed": 0, "batch_size": 8, "epochs": 2,
          "warmup_epochs": 1, "patience": 2, "head_lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": 1e-4,
          "augment": False, "target_sensitivity": 0.9, "n_bootstrap": 20}
COLUMNS = ["vcdr", "hcdr", "area_cdr"]
TEST_SETS = ["in_domain_test", "external_test"]
RUN_NAMES = {"image_only": "photo_only", "combined": "photo_with_ratios"}


@pytest.fixture
def trained(export, common_split, tmp_path):
    """Two arms x two seeds trained on the made-up dataset, and the study that lists them."""
    root, rows = export
    measurements = tmp_path / "measurements.csv"
    rows[["image_id", "binary_label"]].assign(**{c: np.linspace(0.2, 0.8, len(rows)) for c in COLUMNS}).to_csv(
        measurements, index=False)
    arms = {}
    for arm, extra in [("image_only", {}), ("combined", {"measurement_columns": COLUMNS})]:
        arms[arm] = tmp_path / f"{arm}.yaml"
        arms[arm].write_text(yaml.safe_dump({**RECIPE, **extra, "run_name": RUN_NAMES[arm]}))
    study = {"arms": {arm: str(path) for arm, path in arms.items()}, "seeds": [1, 2],
             "runs_dir": str(tmp_path / "runs"), "measurements": str(measurements), "n_bootstrap": 30,
             "bootstrap_seed": 0, "target_sensitivity": 0.9}
    for (arm, seed), name in run_names(study).items():
        config = {**yaml.safe_load(arms[arm].read_text()), "seed": seed, "run_name": name}
        develop(config, root=root, runs_dir=tmp_path / "runs", splits_dir=common_split,
                measurements=measurements if arm == "combined" else None)
    return root, common_split, study, tmp_path


def write_manifest(study, tmp_path):
    files = {}
    for (arm, seed), name in run_names(study).items():
        path = tmp_path / "runs" / name / "best.pt"
        files[f"{arm}_seed{seed}"] = {"path": str(path), "sha256": sha256_file(path)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"git_commit": git_commit(), "files": files}))
    return manifest


def test_run_names_cover_every_arm_and_seed(trained):
    _, _, study, _ = trained
    assert sorted(run_names(study).values()) == ["photo_only_seed1", "photo_only_seed2",
                                                 "photo_with_ratios_seed1", "photo_with_ratios_seed2"]


def test_freezing_needs_every_run(tmp_path, monkeypatch):
    monkeypatch.setattr(study_module, "REPO_ROOT", tmp_path)
    arm = tmp_path / "arm.yaml"
    arm.write_text("run_name: x\n")
    study = {"arms": {"image_only": str(arm)}, "seeds": [1], "runs_dir": "runs", "measurements": "m.csv"}
    with pytest.raises(FileNotFoundError, match="Runs not finished"):
        study_module.freeze_study(study, tmp_path / "m.json")


def test_test_sets_are_scored_once_and_analysed(trained):
    root, common, study, tmp_path = trained
    manifest = write_manifest(study, tmp_path)
    scores = tmp_path / "scores"
    score_test_sets(study, scores, manifest, root, CPU, common)
    assert len(list(scores.iterdir())) == 8  # 2 arms x 2 seeds x 2 test sets
    with pytest.raises(FileExistsError):
        score_test_sets(study, scores, manifest, root, CPU, common)

    parts = [pd.read_csv(scores / f"photo_with_ratios_seed1_{name}.csv")[["image_id"]].assign(
        split=name, source="predicted", score=0.5) for name in TEST_SETS]
    measured = pd.read_csv(study["measurements"])
    measured["vcdr"] = measured.vcdr.where(measured.index % 5 != 0, np.nan)  # pretend some discs weren't found
    tables = analyse(study, scores, tmp_path / "runs", tmp_path / "analysis", pd.concat(parts), measured)
    assert set(tables["no_disc"].group) == {"no_disc_found", "disc_found"}
    assert len(tables["no_disc"]) == 8
    assert set(tables["primary"].partition) == set(TEST_SETS)
    assert {"difference", "ci_low", "ci_high"} <= set(tables["primary"].columns)
    assert len(tables["per_seed"]) == 4
    assert len(tables["secondary"]) == 4
    assert set(tables["arm_metrics"].arm) == {"image_only", "combined"}


def seed_table(logits, ids=("a", "b")):
    return pd.DataFrame({"image_id": ids, "label": [0, 1], "logit": logits, "probability": 0.5, "seed": 1})


def test_ensemble_averages_logits_and_refuses_different_images():
    mean = ensemble([seed_table([0.0, 2.0]), seed_table([2.0, 4.0])])
    assert mean.logit.tolist() == [1.0, 3.0]
    assert np.allclose(mean.probability, 1 / (1 + np.exp(-mean.logit)))
    with pytest.raises(ValueError, match="different images"):
        ensemble([seed_table([0.0, 1.0]), seed_table([0.0, 1.0], ids=("a", "c"))])
