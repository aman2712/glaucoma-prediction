import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from glaucoma_project.baselines.image_model.develop import develop
from glaucoma_project.family1_image_classifier import variant_study as vs
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.freeze import sha256_file
from glaucoma_project.shared.runtime import git_commit

pytestmark = pytest.mark.filterwarnings("ignore:Software test only")
torch.set_num_threads(2)
CPU = torch.device("cpu")
RECIPE = {"model_name": "resnet18", "pretrained": False, "seed": 0, "batch_size": 8, "epochs": 2,
          "warmup_epochs": 1, "patience": 2, "head_lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": 1e-4,
          "augment": False, "target_sensitivity": 0.9, "n_bootstrap": 20}


def partitions_with_two_cameras(common_split):
    """The made-up split, with every third train and validation photo moved to a Bosch camera."""
    partitions = load_common_split(common_split)
    for name in ("train", "validation"):
        rows = partitions[name].copy()
        rows.loc[rows.index[::3], "camera"] = "Bosch"
        partitions[name] = rows
    return partitions


@pytest.fixture
def study(export, common_split, tmp_path):
    for name, run_name in [("variant", "x9_variant"), ("baseline", "p01_image_only")]:
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({**RECIPE, "run_name": run_name}))
    return {"name": "x9", "variant_config": str(tmp_path / "variant.yaml"),
            "baseline_config": str(tmp_path / "baseline.yaml"), "baseline_scores": str(tmp_path / "baseline_scores"),
            "seeds": [1, 2], "gate_seeds": [1, 2], "source_camera": "Bosch", "runs_dir": str(tmp_path / "runs"),
            "n_bootstrap": 30, "bootstrap_seed": 0, "target_sensitivity": 0.9}


def test_gate_jobs_list_the_variant_then_the_baseline_for_each_seed(study):
    assert vs.gate_jobs(study) == [("variant", 1), ("variant", 2), ("baseline", 1), ("baseline", 2)]
    assert vs.jobs(study) == [1, 2]


def test_the_gate_trains_on_one_camera_and_scores_the_others(common_split):
    gate = vs.gate_rows(partitions_with_two_cameras(common_split), source_camera="Bosch")
    assert set(gate.train.camera) == {"Bosch"}
    assert set(gate.validation.camera) == {"Bosch"}
    assert "Bosch" not in set(gate.shifted.camera)
    assert len(gate.shifted) > 0
    assert not set(gate.shifted.image_id) & set(gate.train.image_id)


def test_the_gate_never_uses_a_test_photo(common_split):
    gate = vs.gate_rows(partitions_with_two_cameras(common_split), source_camera="Bosch")
    tests = load_common_split(common_split)
    test_ids = set(tests["in_domain_test"].image_id) | set(tests["external_test"].image_id)
    gate_ids = set(gate.train.image_id) | set(gate.validation.image_id) | set(gate.shifted.image_id)
    assert not test_ids & gate_ids


def test_a_gate_run_scores_the_other_cameras_and_never_reuses_a_folder(study, export, common_split):
    root, _ = export
    gate = vs.gate_rows(partitions_with_two_cameras(common_split), source_camera="Bosch")
    folder = vs.run_gate(study, "variant", 1, gate, root)
    scores = pd.read_csv(folder / "scores.csv")
    assert set(scores.image_id) == set(gate.shifted.image_id)
    with pytest.raises(FileExistsError):
        vs.run_gate(study, "variant", 1, gate, root)


def test_the_variant_passes_only_with_the_higher_mean_auc(study):
    runs = vs.runs_directory(study) / "gate"
    labels = np.tile([0, 1], 10)
    for arm, signal in [("variant", 2.0), ("baseline", 0.5)]:  # the variant separates the classes better
        for seed in [1, 2]:
            folder = runs / f"{arm}_seed{seed}"
            folder.mkdir(parents=True)
            noise = np.random.default_rng(seed).standard_normal(20)
            pd.DataFrame({"image_id": [f"i{k}" for k in range(20)], "label": labels,
                          "logit": signal * labels + noise}).to_csv(folder / "scores.csv", index=False)
    verdict = vs.gate_verdict(study)
    assert verdict["passes"] is True
    assert verdict["variant"]["mean_auc"] > verdict["baseline"]["mean_auc"]


def test_no_verdict_while_runs_are_missing(study):
    with pytest.raises(FileNotFoundError):
        vs.gate_verdict(study)


@pytest.fixture
def trained(study, export, common_split, tmp_path):
    root, _ = export
    for seed in study["seeds"]:
        for arm in ["variant", "baseline"]:
            config = yaml.safe_load(open(study[f"{arm}_config"]).read())
            config["seed"] = seed
            config["run_name"] = f"{config['run_name']}_seed{seed}"
            runs = vs.runs_directory(study) if arm == "variant" else tmp_path / "baseline_runs"
            develop(config, root=root, runs_dir=runs, splits_dir=common_split)
    return root, common_split


def write_manifest(study, tmp_path):
    files = {}
    for seed in study["seeds"]:
        path = vs.runs_directory(study) / f"x9_variant_seed{seed}" / "best.pt"
        files[f"seed{seed}"] = {"path": str(path), "sha256": sha256_file(path)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"git_commit": git_commit(), "files": files}))
    return manifest


def test_scoring_writes_one_file_per_seed_and_test_set_and_runs_once(study, trained, tmp_path):
    root, splits = trained
    manifest = write_manifest(study, tmp_path)
    out = tmp_path / "final"
    vs.score_test_sets(study, out, manifest, root, CPU, splits)
    expected = [f"x9_variant_seed{seed}_{name}.csv" for seed in (1, 2) for name in ("external_test", "in_domain_test")]
    assert sorted(p.name for p in out.glob("*.csv")) == expected
    with pytest.raises(FileExistsError):
        vs.score_test_sets(study, out, manifest, root, CPU, splits)


def test_the_analysis_compares_variant_and_baseline_on_each_test_set(study, trained, tmp_path):
    root, splits = trained
    manifest = write_manifest(study, tmp_path)
    out = tmp_path / "final"
    vs.score_test_sets(study, out, manifest, root, CPU, splits)

    # fake baseline scores: the variant's tables with random logits
    base = tmp_path / "baseline_scores"
    base.mkdir()
    for seed in study["seeds"]:
        for partition in vs.TEST_PARTITIONS:
            table = pd.read_csv(out / f"x9_variant_seed{seed}_{partition}.csv")
            table["logit"] = np.random.default_rng(seed).standard_normal(len(table))
            table.to_csv(base / f"p01_image_only_seed{seed}_{partition}.csv", index=False)

    tables = vs.analyse_study(study, out, tmp_path / "analysis")
    assert set(tables["primary"].partition) == set(vs.TEST_PARTITIONS)
    assert {"difference", "ci_low", "ci_high"} <= set(tables["primary"].columns)
    assert len(tables["per_seed"]) == 4
