"""ratio_inputs analysis of the saved test scores, plus ensemble(), which the other studies use too.

No image or model is opened. Each arm's score is the average logit of its seeds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from glaucoma_project import REPO_ROOT
from glaucoma_project.family3_fusion_measurement.study import TEST_PARTITIONS, load_study, run_names
from glaucoma_project.shared.evaluation.bootstrap import grouped_bootstrap
from glaucoma_project.shared.evaluation.compare import paired_auc_difference
from glaucoma_project.shared.evaluation.screening import select_threshold

PRIMARY = ("combined", "image_only")


def ensemble(frames):
    """Average the logits of several runs (one table per seed). All tables must have the same
    images and labels. Returns one row per image with the mean logit and its probability."""
    first = frames[0].sort_values("image_id").reset_index(drop=True)
    logits = []
    for frame in frames:
        frame = frame.sort_values("image_id").reset_index(drop=True)
        if not frame[["image_id", "label"]].equals(first[["image_id", "label"]]):
            raise ValueError("Runs scored different images or labels")
        logits.append(frame.logit.to_numpy())
    mean_logit = np.mean(logits, axis=0)
    result = first.drop(columns=["logit", "probability", "seed"], errors="ignore")
    return result.assign(logit=mean_logit, probability=1 / (1 + np.exp(-mean_logit)))


def probability_ensemble(frames):
    """Like ensemble(), for tables that hold probabilities instead of logits (Indira's study):
    each probability is clipped away from 0 and 1, turned into a logit, averaged over the tables
    and turned back into a probability."""
    frames = [frame.sort_values("image_id").reset_index(drop=True) for frame in frames]
    first = frames[0].copy()
    key = ["image_id", "label", "analysis_group"]
    for frame in frames[1:]:
        if not frame[key].equals(first[key]):
            raise ValueError("Runs scored different images or labels")
    logits = []
    for frame in frames:
        p = np.clip(frame.probability.to_numpy(), 1e-7, 1 - 1e-7)
        logits.append(np.log(p / (1 - p)))
    first["probability"] = 1 / (1 + np.exp(-np.mean(logits, axis=0)))
    return first


def read_seed_scores(directory, study, arm, partition):
    """{seed: score table} for one arm on one test set."""
    names = run_names(study)
    scores = {}
    for seed in study["seeds"]:
        scores[seed] = pd.read_csv(directory / f"{names[arm, seed]}_{partition}.csv", float_precision="round_trip")
    return scores


def validation_threshold(runs_dir, study, arm):
    """Cutoff from the seed-averaged validation scores, with the photo_baseline rule (best specificity
    that still reaches the target sensitivity). Only used to describe the arms."""
    names = run_names(study)
    frames = [pd.read_csv(runs_dir / names[arm, seed] / "validation_predictions.csv", float_precision="round_trip")
              for seed in study["seeds"]]
    validation = ensemble(frames)
    return select_threshold(validation.label, validation.probability, study["target_sensitivity"])


def no_disc_table(arms, measurements):
    """AUC of each arm on the test images where no disc was found (their ratios were filled with
    the training median), and on the others. NaN if a group has only one class."""
    missing = set(measurements.loc[measurements.vcdr.isna(), "image_id"])
    rows = []
    for (arm, part), scores in arms.items():
        no_disc = scores.image_id.isin(missing)
        for name, group in [("no_disc_found", scores[no_disc]), ("disc_found", scores[~no_disc])]:
            auroc = float("nan")
            if group.label.nunique() == 2:
                auroc = roc_auc_score(group.label, group.logit)
            rows.append({"arm": arm, "partition": part, "group": name, "n": len(group),
                         "positives": int(group.label.sum()), "auroc": auroc})
    return pd.DataFrame(rows)


def analyse(study, scores, runs_dir, out, measurement_baseline, measurements):
    """Write and return the ratio_inputs tables. measurement_baseline holds measurement_baseline's test scores (image_id, split,
    source, score); measurements holds the ratios the combined arm was given."""
    out.mkdir(parents=True, exist_ok=True)
    n = study["n_bootstrap"]
    seed = study["bootstrap_seed"]

    seed_scores = {}
    arms = {}
    for arm in study["arms"]:
        for part in TEST_PARTITIONS:
            seed_scores[arm, part] = read_seed_scores(scores, study, arm, part)
            arms[arm, part] = ensemble(list(seed_scores[arm, part].values()))
    thresholds = {arm: validation_threshold(runs_dir, study, arm) for arm in study["arms"]}

    metrics, primary, secondary, per_seed = [], [], [], []
    for part in TEST_PARTITIONS:
        for arm in study["arms"]:
            table = grouped_bootstrap(arms[arm, part], thresholds[arm], seed, n)
            metrics.append(table.assign(arm=arm, partition=part, threshold=thresholds[arm]))

        # main question: combined minus image-only
        a = arms["combined", part]
        b = arms["image_only", part]
        primary.append({"partition": part, "comparison": "combined minus image_only",
                        **paired_auc_difference(a.label, a.logit, b.logit, a.analysis_group, n, seed)})

        # each arm against measurement_baseline on the images both scored
        measured = measurement_baseline[(measurement_baseline.split == part) & (measurement_baseline.source == "predicted")]
        for arm in study["arms"]:
            joined = arms[arm, part].merge(measured[["image_id", "score"]], on="image_id")
            secondary.append({"partition": part, "comparison": f"{arm} minus measurements_only",
                              **paired_auc_difference(joined.label, joined.logit, joined.score,
                                                      joined.analysis_group, n, seed)})

        # how much the difference moves from seed to seed
        for run_seed in study["seeds"]:
            aucs = {}
            for arm in PRIMARY:
                one = seed_scores[arm, part][run_seed]
                aucs[arm] = roc_auc_score(one.label, one.logit)
            per_seed.append({"partition": part, "seed": run_seed, **aucs,
                             "difference": aucs["combined"] - aucs["image_only"]})

    tables = {"arm_metrics": pd.concat(metrics, ignore_index=True), "primary": pd.DataFrame(primary),
              "secondary": pd.DataFrame(secondary), "per_seed": pd.DataFrame(per_seed),
              "no_disc": no_disc_table(arms, measurements)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    settings = load_study()
    baseline = pd.read_csv(REPO_ROOT / settings["measurement_baseline_scores"])
    measured = pd.read_csv(REPO_ROOT / settings["measurements"])
    results = analyse(settings, args.scores, REPO_ROOT / settings["runs_dir"], args.out, baseline, measured)
    print(results["primary"].to_string(index=False))
