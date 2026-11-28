"""X2, X3 and X4: one change to the photo-only CNN, compared with P01's image-only model.

Usage, in order (design in docs/experiment_log.md, "X-series design"):
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG gate-job N          prints "arm seed" of gate job N
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG gate-run ARM --seed S
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG gate-verdict
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG job N               seed of training job N
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG train --seed S
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG freeze
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG score --out DIR     both test sets, once
  python -m glaucoma_project.family1_image_classifier.variant_study CONFIG analyse --scores DIR --out DIR

The gate trains on one camera of the development data and scores the other cameras, which stand
in for a new camera. A variant that fails the gate is never scored on a test set. The small helpers
at the top (GateRows, load_study, arm_config, ...) are also used by X5, X6 and X7.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.image_model.develop import develop
from glaucoma_project.baselines.image_model.model import restore_model
from glaucoma_project.baselines.image_model.predict import predict_rows
from glaucoma_project.baselines.image_model.train import fit
from glaucoma_project.shared.analysis import ensemble
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.evaluation.compare import paired_auc_difference
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import freeze, read_record
from glaucoma_project.shared.runtime import environment_record, pick_device

TEST_PARTITIONS = ("in_domain_test", "external_test")
ARMS = ("variant", "baseline")


@dataclass
class GateRows:
    """Train and validation photos of the source camera, and the development photos of every other camera."""
    train: pd.DataFrame
    validation: pd.DataFrame
    shifted: pd.DataFrame


def load_study(path):
    return yaml.safe_load(Path(path).read_text())


def runs_directory(study):
    return REPO_ROOT / study["runs_dir"]


def manifest_path(study):
    return REPO_ROOT / "docs" / f"frozen_{study['name']}.json"


def arm_config(study, arm, seed):
    """The settings of one arm for one seed. The run name gets the seed added."""
    config = yaml.safe_load((REPO_ROOT / study[f"{arm}_config"]).read_text())
    return {**config, "seed": seed, "run_name": f"{config['run_name']}_seed{seed}"}


def jobs(study):
    return list(study["seeds"])


def gate_jobs(study):
    return [(arm, seed) for arm in ARMS for seed in study["gate_seeds"]]


def gate_rows(partitions, source_camera):
    """Development photos only; no test photo is listed."""
    train = partitions["train"]
    validation = partitions["validation"]
    development = pd.concat([train, validation], ignore_index=True)
    return GateRows(train[train.camera == source_camera],
                    validation[validation.camera == source_camera],
                    development[development.camera != source_camera])


def run_gate(study, arm, seed, gate, root, device=None):
    """Train one arm on the source camera and save its scores on the other cameras. Never reuses a folder."""
    device = device or pick_device()
    config = arm_config(study, arm, seed)
    folder = runs_directory(study) / "gate" / f"{arm}_seed{seed}"
    folder.mkdir(parents=True)
    write_json(folder / "run.json", environment_record(device))
    for rows in [gate.train, gate.validation, gate.shifted]:
        check_images(root, rows)
    model, _, _ = fit(gate.train, gate.validation, root, folder, config, device)
    predictions = predict_rows(model, gate.shifted, root, config, device)
    predictions[["image_id", "label", "logit"]].to_csv(folder / "scores.csv", index=False)
    return folder


def gate_verdict(study):
    """Each arm's mean AUC over the gate seeds on the other cameras. The variant passes if it is higher."""
    runs = runs_directory(study) / "gate"
    verdict = {}
    for arm in ARMS:
        aucs = []
        for seed in study["gate_seeds"]:
            scores = pd.read_csv(runs / f"{arm}_seed{seed}" / "scores.csv")
            aucs.append(float(roc_auc_score(scores.label, scores.logit)))
        verdict[arm] = {"aucs": aucs, "mean_auc": float(np.mean(aucs))}
    verdict["passes"] = bool(verdict["variant"]["mean_auc"] > verdict["baseline"]["mean_auc"])
    return verdict


def train_seed(study, seed, root=PREPARED_ROOT, splits_dir=COMMON_SPLIT_DIR):
    return develop(arm_config(study, "variant", seed), root=root, runs_dir=runs_directory(study), splits_dir=splits_dir)


def checkpoint_name(seed):
    return f"seed{seed}"


def checkpoint_path(study, seed):
    return runs_directory(study) / arm_config(study, "variant", seed)["run_name"] / "best.pt"


def freeze_study(study, manifest=None):
    """Record the fingerprint of every checkpoint, every extra input and the split."""
    files = {checkpoint_name(seed): checkpoint_path(study, seed) for seed in study["seeds"]}
    files["common_split"] = COMMON_SPLIT_DIR / "all.csv"
    for path in study.get("inputs", []):
        files[Path(path).name] = REPO_ROOT / path
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Not finished: {missing}")
    return freeze(files, {"study": study}, manifest or manifest_path(study))


def score_test_sets(study, out_dir, manifest=None, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Score both test sets with every frozen checkpoint: one <run>_<test set>.csv each. Won't run twice."""
    device = device or pick_device()
    record = read_record(manifest or manifest_path(study))
    out_dir.mkdir(parents=True)  # fails if it exists: the test sets are scored only once
    partitions = load_common_split(splits_dir)
    for seed in study["seeds"]:
        model, checkpoint = restore_model(REPO_ROOT / record["files"][checkpoint_name(seed)]["path"], device)
        name = arm_config(study, "variant", seed)["run_name"]
        for partition in TEST_PARTITIONS:
            rows = partitions[partition]
            check_images(root, rows)
            predictions = predict_rows(model, rows, root, checkpoint["config"], device)
            predictions.assign(seed=seed).to_csv(out_dir / f"{name}_{partition}.csv", index=False)


def seed_scores(directory, study, arm, partition):
    """{seed: test scores} of one arm."""
    scores = {}
    for seed in study["seeds"]:
        name = arm_config(study, arm, seed)["run_name"]
        scores[seed] = pd.read_csv(directory / f"{name}_{partition}.csv", float_precision="round_trip")
    return scores


def analyse_study(study, scores, out):
    """The variant minus P01's image-only model: seed-averaged logits, paired bootstrap over patient
    groups, and the same difference seed by seed. No photo or model is opened."""
    baseline_dir = REPO_ROOT / study["baseline_scores"]
    primary, per_seed = [], []
    for partition in TEST_PARTITIONS:
        variant = seed_scores(scores, study, "variant", partition)
        baseline = seed_scores(baseline_dir, study, "baseline", partition)
        a = ensemble(list(variant.values()))
        b = ensemble(list(baseline.values()))
        merged = a.merge(b[["image_id", "logit"]], on="image_id", suffixes=("", "_baseline"), validate="one_to_one")
        result = paired_auc_difference(merged.label, merged.logit, merged.logit_baseline, merged.analysis_group,
                                       study["n_bootstrap"], study["bootstrap_seed"])
        primary.append({"partition": partition, "comparison": f"{study['name']} minus P01 image-only", **result})
        for seed in study["seeds"]:
            per_seed.append({"partition": partition, "seed": seed,
                             "variant_auc": roc_auc_score(variant[seed].label, variant[seed].logit),
                             "baseline_auc": roc_auc_score(baseline[seed].label, baseline[seed].logit)})
    per_seed = pd.DataFrame(per_seed)
    per_seed["difference"] = per_seed.variant_auc - per_seed.baseline_auc
    tables = {"primary": pd.DataFrame(primary), "per_seed": per_seed}
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    parser.add_argument("action", choices=["gate-job", "gate-run", "gate-verdict", "job", "train", "freeze",
                                           "score", "analyse"])
    parser.add_argument("target", nargs="?", help="job number (gate-job, job) or arm (gate-run)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    study = load_study(args.study)
    if args.action == "gate-job":
        print(*gate_jobs(study)[int(args.target)])
    elif args.action == "gate-run":
        gate = gate_rows(load_common_split(), study["source_camera"])
        print("Run folder:", run_gate(study, args.target, args.seed, gate, PREPARED_ROOT))
    elif args.action == "gate-verdict":
        verdict = gate_verdict(study)
        write_json(runs_directory(study) / "gate" / "verdict.json", verdict)
        print(json.dumps(verdict, indent=2))
    elif args.action == "job":
        print(jobs(study)[int(args.target)])
    elif args.action == "train":
        print("Run folder:", train_seed(study, args.seed))
    elif args.action == "freeze":
        print(freeze_study(study)["git_commit"])
    elif args.action == "score":
        score_test_sets(study, args.out or runs_directory(study) / "final")
    else:
        print(analyse_study(study, args.scores, args.out)["primary"].to_string(index=False))


if __name__ == "__main__":
    main()
