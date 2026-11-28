"""P01b: cross-fitted image scores blended with the three ratios.

Usage, in order (design in docs/experiment_log.md, "P01b design"):
  python -m glaucoma_project.family3_fusion_measurement.blend_study train --seed S   5 networks, each scores its held-out fold
  python -m glaucoma_project.family3_fusion_measurement.blend_study job N            seed of Slurm array task N
  python -m glaucoma_project.family3_fusion_measurement.blend_study fit              picks C and fits the blend (development data only)
  python -m glaucoma_project.family3_fusion_measurement.blend_study freeze
  python -m glaucoma_project.family3_fusion_measurement.blend_study score --out DIR  both test sets, once
  python -m glaucoma_project.family3_fusion_measurement.blend_study analyse --scores DIR --out DIR
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.image_model.model import restore_model
from glaucoma_project.baselines.image_model.predict import predict_rows
from glaucoma_project.family3_fusion_measurement.blend import (RATIOS, blend_logits, choose_regularisation,
                                                               development_diagnostic, development_table, fit_blend)
from glaucoma_project.family3_fusion_measurement.crossfit import fold_assignments, held_out_logits, train_fold_models
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.evaluation.compare import paired_auc_difference
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import freeze, read_record
from glaucoma_project.shared.runtime import environment_record, pick_device

STUDY_CONFIG = REPO_ROOT / "configs" / "p01b.yaml"
MANIFEST = REPO_ROOT / "docs" / "frozen_p01b.json"
TEST_PARTITIONS = ("in_domain_test", "external_test")


def load_study(path=STUDY_CONFIG):
    return yaml.safe_load(path.read_text())


def runs_directory(study):
    return REPO_ROOT / study["runs_dir"]


def seed_directory(study, seed):
    return runs_directory(study) / f"seed{seed}"


def checkpoint_name(seed, fold):
    return f"seed{seed}_fold{fold}"


def development_rows(splits_dir):
    parts = load_common_split(splits_dir)
    return pd.concat([parts["train"], parts["validation"]], ignore_index=True)


def read_measurements(study):
    return pd.read_csv(REPO_ROOT / study["measurements"])


# training: development data only

def train_seed(study, seed, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Train the fold networks of one seed and save them with their held-out scores (oof_logits.csv).
    Won't reuse the seed's folder."""
    device = device or pick_device()
    directory = seed_directory(study, seed)
    directory.mkdir(parents=True)
    write_json(directory / "run.json", environment_record(device))
    development = development_rows(splits_dir)
    check_images(root, development)
    folds = fold_assignments(development, study["n_folds"], study["fold_seed"])
    config = {**study["recipe"], "seed": seed}
    checkpoints = train_fold_models(development, folds, config, root, directory, device, study["epochs"])
    logits = held_out_logits(development, folds, checkpoints, config, root, device)
    logits.to_csv(directory / "oof_logits.csv", index=False)
    return directory


def read_held_out_logits(study):
    logits = {}
    for seed in study["seeds"]:
        logits[seed] = pd.read_csv(seed_directory(study, seed) / "oof_logits.csv", float_precision="round_trip")
    return logits


def fit_study(study):
    """Pick C by grouped cross-validation and fit the blend on all development photos."""
    blend_path = runs_directory(study) / "blend.joblib"
    if blend_path.exists():
        raise FileExistsError(f"{blend_path} already exists: the blend is already fitted")
    table = development_table(read_held_out_logits(study), read_measurements(study))
    c = choose_regularisation(table, study["c_grid"], study["n_folds"], study["fold_seed"])
    joblib.dump(fit_blend(table, c), blend_path)
    summary = {"c": c, "n_development_images": len(table),
               **development_diagnostic(table, c, study["n_folds"], study["fold_seed"])}
    write_json(runs_directory(study) / "development.json", summary)
    return summary


# freezing and scoring the test sets once

def freeze_study(study, manifest=MANIFEST):
    """Record the fingerprint of every checkpoint, the blend, the measurements and the split."""
    files = {}
    for seed in study["seeds"]:
        for fold in range(study["n_folds"]):
            files[checkpoint_name(seed, fold)] = seed_directory(study, seed) / f"fold{fold}.pt"
    files["blend"] = runs_directory(study) / "blend.joblib"
    files["measurements"] = REPO_ROOT / study["measurements"]
    files["common_split"] = COMMON_SPLIT_DIR / "all.csv"
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Not finished: {missing}")
    return freeze(files, {"study": study}, manifest)


def frozen_checkpoints(study, record):
    paths = []
    for seed in study["seeds"]:
        for fold in range(study["n_folds"]):
            paths.append(REPO_ROOT / record["files"][checkpoint_name(seed, fold)]["path"])
    return paths


def mean_image_logits(partitions, checkpoints, root, device):
    """For each test set, every photo's logit averaged over all networks (one network in memory at a time)."""
    totals = {name: np.zeros(len(rows)) for name, rows in partitions.items()}
    for path in checkpoints:
        model, checkpoint = restore_model(path, device)
        for name, rows in partitions.items():
            predictions = predict_rows(model, rows, root, checkpoint["config"], device)
            logits = predictions.set_index("image_id").logit.reindex(rows.image_id)
            totals[name] += logits.to_numpy()
    return {name: total / len(checkpoints) for name, total in totals.items()}


def load_test_partitions(root, splits_dir):
    partitions = load_common_split(splits_dir)
    selected = {name: partitions[name] for name in TEST_PARTITIONS}
    for rows in selected.values():
        check_images(root, rows)
    return selected


def score_test_sets(study, out_dir, manifest=MANIFEST, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Score both test sets with the frozen networks and blend: one table per test set. Won't run twice."""
    device = device or pick_device()
    record = read_record(manifest)
    out_dir.mkdir(parents=True)  # fails if it exists: the test sets are scored only once
    blend = joblib.load(REPO_ROOT / record["files"]["blend"]["path"])
    measurements = read_measurements(study)
    partitions = load_test_partitions(root, splits_dir)
    image_logits = mean_image_logits(partitions, frozen_checkpoints(study, record), root, device)
    for name, rows in partitions.items():
        table = rows[["image_id", "binary_label", "analysis_group"]].merge(
            measurements[["image_id", *RATIOS]], on="image_id", how="left", validate="one_to_one")
        table["image_logit"] = image_logits[name]
        table["blend_logit"] = blend_logits(blend, table)
        table = table.rename(columns={"binary_label": "label"}).drop(columns=RATIOS)
        table.to_csv(out_dir / f"{name}.csv", index=False)


# analysis: opens no photo

def compare_scores(label, partition, table, first, second, study):
    result = paired_auc_difference(table.label, table[first], table[second], table.analysis_group,
                                   study["n_bootstrap"], study["bootstrap_seed"])
    return {"partition": partition, "comparison": label, **result}


def analyse_study(study, scores_dir, out, baseline_a):
    """For each test set: blend minus image score (main question) and blend minus Baseline A."""
    out.mkdir(parents=True, exist_ok=True)
    primary, secondary = [], []
    for partition in TEST_PARTITIONS:
        scores = pd.read_csv(scores_dir / f"{partition}.csv")
        primary.append(compare_scores("blend minus image score", partition, scores, "blend_logit", "image_logit", study))
        measured = baseline_a[(baseline_a.split == partition) & (baseline_a.source == "predicted")]
        shared = scores.merge(measured[["image_id", "score"]], on="image_id")
        secondary.append(compare_scores("blend minus measurements_only", partition, shared, "blend_logit", "score", study))
    tables = {"primary": pd.DataFrame(primary), "secondary": pd.DataFrame(secondary)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["train", "job", "fit", "freeze", "score", "analyse"])
    parser.add_argument("index", nargs="?", type=int, help="array task number (job only)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    study = load_study()
    if args.action == "job":
        print(study["seeds"][args.index])
    elif args.action == "train":
        print("Run folder:", train_seed(study, args.seed))
    elif args.action == "fit":
        print(json.dumps(fit_study(study), indent=2))
    elif args.action == "freeze":
        print(freeze_study(study)["git_commit"])
    elif args.action == "score":
        score_test_sets(study, args.out or runs_directory(study) / "final")
    else:
        baseline = pd.read_csv(REPO_ROOT / study["baseline_a_scores"])
        print(analyse_study(study, args.scores, args.out, baseline)["primary"].to_string(index=False))


if __name__ == "__main__":
    main()
