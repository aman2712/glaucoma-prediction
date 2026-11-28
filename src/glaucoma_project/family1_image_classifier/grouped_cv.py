"""E30: does EfficientNet-B0 (E2) beat ResNet-18 (E0) on five grouped resplits of the development data?

Usage:
  python -m glaucoma_project.family1_image_classifier.grouped_cv prepare --study DIR    fix the folds once
  python -m glaucoma_project.family1_image_classifier.grouped_cv run --study DIR --task N   N = 0..29, one training each
  python -m glaucoma_project.family1_image_classifier.grouped_cv summarize --study DIR

Each of the 5 outer folds holds out about a fifth of the 1,008 development photos. The rest is split
again: "fit" photos train the network, "select" photos pick its epoch and cutoff, and only then are
the held-out photos scored. Patient groups never cross roles. 5 folds x 2 networks x 3 seeds = 30 runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from glaucoma_project import PREPARED_ROOT
from glaucoma_project.baselines.image_model.predict import attach_metadata
from glaucoma_project.family2_anatomy_guided.anatomy_study import (development_rows, load_experiment, make_loader,
                                                                   run_epoch, train_experiment)
from glaucoma_project.family2_anatomy_guided.anatomy_cnn import AnatomyModel
from glaucoma_project.shared.analysis import probability_ensemble
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.evaluation.screening import metric_values
from glaucoma_project.shared.files import read_table, write_json
from glaucoma_project.shared.runtime import pick_device

N_FOLDS = 5
OUTER_SEED = 73115
INNER_SEED = 83115  # plus the fold number
BOOTSTRAP_SEED = 93115
BOOTSTRAP_RESAMPLES = 2000
EXPERIMENTS = ["E0", "E2"]
SEEDS = [2440, 2441, 2442]


def assignments(development):
    """One row per (photo, fold) with the photo's role in that fold: fit, select or held."""
    data = development.sort_values("image_id").reset_index(drop=True)
    if data.analysis_group.eq("").any() or data.image_id.duplicated().any():
        raise ValueError("Missing group or repeated image ID")
    rows = []
    outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=OUTER_SEED)
    for fold, (remaining, held) in enumerate(outer.split(data, data.binary_label, data.analysis_group)):
        pool = data.iloc[remaining]
        inner = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=INNER_SEED + fold)
        fit, select = next(inner.split(pool, pool.binary_label, pool.analysis_group))
        for role, part in [("fit", pool.iloc[fit]), ("select", pool.iloc[select]), ("held", data.iloc[held])]:
            for row in part.itertuples():
                rows.append({"image_id": row.image_id, "analysis_group": row.analysis_group,
                             "binary_label": int(row.binary_label), "fold": fold, "role": role})
    table = pd.DataFrame(rows)
    check_assignments(table, data)
    return table


def check_assignments(table, data):
    for fold, rows in table.groupby("fold"):
        if rows.image_id.duplicated().any() or (rows.groupby("analysis_group").role.nunique() > 1).any():
            raise ValueError(f"A patient group is in two roles in fold {fold}")
        for _, part in rows.groupby("role"):
            if set(part.binary_label) != {0, 1}:
                raise ValueError("A role in a fold has only one class")
    if set(table[table.role == "held"].image_id) != set(data.image_id):
        raise ValueError("Not every photo is held out exactly once")


def prepare(study):
    """Write the folds and the design to a new study folder."""
    parts = development_rows()
    development = pd.concat(list(parts.values()), ignore_index=True)
    table = assignments(development)
    study.mkdir(parents=True)
    table.to_csv(study / "assignments.csv", index=False)
    development.to_csv(study / "development.csv", index=False)
    write_json(study / "protocol.json", {
        "folds": N_FOLDS, "seeds": SEEDS, "experiments": EXPERIMENTS, "outer_seed": OUTER_SEED,
        "inner_seed_base": INNER_SEED,
        "primary": "Mean paired outer-fold AUROC difference, E2 minus E0, using mean-logit seed ensembles within fold",
        "success_rule": "Primary difference positive with grouped-bootstrap 95% interval above zero"})
    counts = table.groupby(["fold", "role"]).binary_label.agg(["count", "sum"])
    counts.to_csv(study / "fold_counts.csv")
    print(counts)


def task_settings(task):
    """Task 0..29 -> (fold, experiment, seed): 6 tasks per fold, E0 then E2, 3 seeds each."""
    if not 0 <= task < N_FOLDS * len(EXPERIMENTS) * len(SEEDS):
        raise ValueError("Task must be 0 to 29")
    fold = task // 6
    experiment = EXPERIMENTS[(task % 6) // 3]
    seed = SEEDS[task % 3]
    return fold, experiment, seed


def run_task(study, root, task, device):
    """Train one network on its fold's fit photos (epoch and cutoff from the select photos), then
    score the fold's held-out photos."""
    fold, experiment, seed = task_settings(task)
    out = study / "runs" / f"{experiment}_fold{fold}_seed{seed}"
    if out.exists():
        raise FileExistsError(f"{out} exists: look at it before running again")
    data = read_table(study / "development.csv")
    data["binary_label"] = data.binary_label.astype(int)
    mapping = pd.read_csv(study / "assignments.csv")
    data["cv_role"] = data.image_id.map(mapping[mapping.fold == fold].set_index("image_id").role)
    parts = {}
    for split, role in [("train", "fit"), ("validation", "select")]:
        part = data[data.cv_role == role].copy()
        part["split"] = split
        parts[split] = part.reset_index(drop=True)

    config = load_experiment(experiment, seed)
    config["outer_fold"] = fold
    summary = train_experiment(config, parts, root, out, device)

    # the epoch and cutoff are fixed now; only here are the held-out photos opened
    held = data[data.cv_role == "held"].copy()
    held["split"] = "validation"
    check_images(root, held)
    model = AnatomyModel(config, pretrained=False).to(device)
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    _, predictions = run_epoch(model, make_loader(held, root, config, False, {}), device)
    predictions = attach_metadata(predictions, held)
    predictions.to_csv(out / "outer_predictions.csv", index=False)
    metrics = metric_values(predictions.label, predictions.probability, summary["threshold"])
    write_json(out / "outer_metrics.json", metrics)
    write_json(out / "outer_completion.json", {"complete": True, "fold": fold, "experiment": experiment,
                                               "seed": seed, "threshold": summary["threshold"]})
    print("Held-out fold scored:", fold, experiment, seed, metrics)


def read_fold(study, fold, experiment):
    """The three seeds' held-out predictions and metrics of one network in one fold."""
    frames, records = [], []
    for seed in SEEDS:
        run = study / "runs" / f"{experiment}_fold{fold}_seed{seed}"
        if not (run / "outer_completion.json").is_file():
            raise ValueError(f"Run not finished: {run}")
        metrics = json.loads((run / "outer_metrics.json").read_text())
        records.append({"fold": fold, "experiment": experiment, "seed": seed, **metrics})
        frames.append(pd.read_csv(run / "outer_predictions.csv"))
    return frames, records


def mean_fold_difference(ensembles, rng):
    """One bootstrap draw: resample patient groups inside each fold, return the mean AUC
    difference E2 - E0 over the folds, or None if a fold lost a class."""
    differences = []
    for fold in range(N_FOLDS):
        e0, e2 = ensembles[fold, "E0"], ensembles[fold, "E2"]
        groups = [np.asarray(rows) for rows in e0.groupby("analysis_group").indices.values()]
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        labels = e0.label.to_numpy()[rows]
        if len(np.unique(labels)) < 2:
            return None
        differences.append(roc_auc_score(labels, e2.probability.to_numpy()[rows])
                           - roc_auc_score(labels, e0.probability.to_numpy()[rows]))
    return float(np.mean(differences))


def summarize(study):
    """Write the per-seed and per-fold tables and the primary result (comparison/primary.json)."""
    records = []
    ensembles = {}
    for fold in range(N_FOLDS):
        for experiment in EXPERIMENTS:
            frames, fold_records = read_fold(study, fold, experiment)
            records += fold_records
            ensembles[fold, experiment] = probability_ensemble(frames)

    out = study / "comparison"
    out.mkdir()
    pd.DataFrame(records).to_csv(out / "per_seed_fold_metrics.csv", index=False)
    rows = []
    key = ["image_id", "label", "analysis_group"]
    for fold in range(N_FOLDS):
        if not ensembles[fold, "E0"][key].equals(ensembles[fold, "E2"][key]):
            raise ValueError("The two networks scored different photos")
        for experiment in EXPERIMENTS:
            scores = ensembles[fold, experiment]
            rows.append({"fold": fold, "experiment": experiment,
                         "auroc": roc_auc_score(scores.label, scores.probability),
                         "average_precision": average_precision_score(scores.label, scores.probability)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "ensemble_fold_metrics.csv", index=False)

    by_fold = table.pivot(index="fold", columns="experiment", values="auroc")
    point = float((by_fold.E2 - by_fold.E0).mean())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        difference = mean_fold_difference(ensembles, rng)
        if difference is not None:
            samples.append(difference)
    low, high = np.quantile(samples, [0.025, 0.975])
    result = {"mean_paired_fold_auroc_difference": point, "lower_95": float(low), "upper_95": float(high),
              "valid_bootstrap_resamples": len(samples), "success_rule_met": bool(point > 0 and low > 0),
              "interpretation": "Development split sensitivity analysis after model selection; "
                                "not independent clinical validation"}
    write_json(out / "primary.json", result)
    print(table.to_string(index=False))
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "run", "summarize"])
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.study)
    elif args.action == "run":
        run_task(args.study, PREPARED_ROOT, args.task, pick_device())
    else:
        summarize(args.study)


if __name__ == "__main__":
    main()
