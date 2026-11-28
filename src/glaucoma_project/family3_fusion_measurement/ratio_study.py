"""X1: does rescaling the cup-to-disc ratios within each dataset move the cutoff to a better place?

Usage (design in docs/experiment_log.md, "X-series design"):
  python -m glaucoma_project.family3_fusion_measurement.ratio_study gate           development data only, no test photo
  python -m glaucoma_project.family3_fusion_measurement.ratio_study freeze
  python -m glaucoma_project.family3_fusion_measurement.ratio_study run --out DIR  both test sets, once
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from glaucoma_project import COMMON_SPLIT_DIR, REPO_ROOT
from glaucoma_project.baselines.measurements_model.classification.baseline import (cross_validated_auc, grouped_folds,
                                                                                   make_model)
from glaucoma_project.family3_fusion_measurement.standardise import standardise_within
from glaucoma_project.shared.evaluation.classification import (balanced_accuracy, classification_metrics,
                                                               youden_threshold)
from glaucoma_project.shared.evaluation.compare import paired_difference
from glaucoma_project.shared.files import read_table, write_json
from glaucoma_project.shared.freeze import freeze, read_record

STUDY_CONFIG = REPO_ROOT / "configs" / "x1.yaml"
MANIFEST = REPO_ROOT / "docs" / "frozen_x1.json"
PARTITION_OF_SPLIT = {"train": "development", "validation": "development",
                      "in_domain_test": "in_domain_test", "external_test": "external_test"}
TEST_PARTITIONS = ("in_domain_test", "external_test")


@dataclass
class Fit:
    model: object
    threshold: float
    c: float


def load_table(measurements, split):
    """The predicted ratios of every classification photo, with its camera taken from the split."""
    table = measurements.merge(split[["image_id", "camera"]], on="image_id", how="left")
    if table.camera.isna().any():
        raise ValueError("Some photos have no camera in the split")
    return add_partition(table)


def add_partition(table):
    """train and validation become 'development'; the two test sets keep their names."""
    return table.assign(partition=table.split.map(PARTITION_OF_SPLIT))


def fit_classifier(development, config):
    """The Baseline A recipe: C by grouped cross-validated AUC, cutoff by Youden on the out-of-fold scores."""
    features = config["features"]
    folds = config["cv_folds"]
    seed = config["seed"]
    y = development.binary_label
    cv_auc = {c: cross_validated_auc(make_model(c), development, features, folds, seed) for c in config["c_grid"]}
    best_c = max(cv_auc, key=cv_auc.get)
    out_of_fold = cross_val_predict(make_model(best_c), development[features], y,
                                    cv=grouped_folds(development, folds, seed), method="predict_proba")[:, 1]
    threshold = youden_threshold(y.to_numpy(), out_of_fold)
    return Fit(make_model(best_c).fit(development[features], y), threshold, best_c)


def score(fit, rows, features):
    return fit.model.predict_proba(rows[features])[:, 1]


def arm_scores(table, config, standardised):
    """One arm: the ratios as measured, or rescaled within each partition. Fitted on development,
    scored on the test sets."""
    features = config["features"]
    if standardised:
        table = standardise_within(table, features, "partition")
    fit = fit_classifier(table[table.partition == "development"], config)
    tests = table[table.partition.isin(TEST_PARTITIONS)]
    values = score(fit, tests, features)
    return pd.DataFrame({"image_id": tests.image_id, "score": values, "decision": (values >= fit.threshold).astype(int)})


def run_study(table, config):
    """Scores and decisions of both arms on the test sets, and the paired comparison."""
    arms = {"raw": arm_scores(table, config, False), "standardised": arm_scores(table, config, True)}
    scores = table[table.partition.isin(TEST_PARTITIONS)][["image_id", "partition", "analysis_group", "binary_label"]]
    scores = scores.copy()
    for name, arm in arms.items():
        arm = arm.rename(columns={"score": f"{name}_score", "decision": f"{name}_decision"})
        scores = scores.merge(arm, on="image_id")
    return scores, compare_scores(scores, config)


def compare_scores(scores, config):
    """Rescaled minus raw, per test set: balanced accuracy at each arm's own cutoff (the main
    question), and AUC."""
    metrics = {"balanced_accuracy": ("decision", balanced_accuracy), "auc": ("score", roc_auc_score)}
    rows = []
    for partition, part in scores.groupby("partition"):
        for metric, (column, function) in metrics.items():
            result = paired_difference(part.binary_label, part[f"standardised_{column}"], part[f"raw_{column}"],
                                       part.analysis_group, function, config["n_bootstrap"], config["seed"])
            rows.append({"partition": partition, "metric": metric, "raw": result["metric_b"],
                         "standardised": result["metric_a"], "difference": result["difference"],
                         "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                         "n_images": result["n_images"], "n_positives": result["n_positives"]})
    return pd.DataFrame(rows)


def compare_partitions(table, config):
    return run_study(table, config)[1]


def camera_gate(table, config, source_camera="Remidio"):
    """Development-only check: fit on one camera and score the others, with and without rescaling
    per camera."""
    features = config["features"]
    development = table[table.partition == "development"]
    outcome = {}
    for name, standardised in [("raw", False), ("standardised", True)]:
        prepared = standardise_within(development, features, "camera") if standardised else development
        source = prepared[prepared.camera == source_camera]
        other = prepared[prepared.camera != source_camera]
        fit = fit_classifier(source, config)
        outcome[name] = classification_metrics(other.binary_label.to_numpy(), score(fit, other, features), fit.threshold)
        outcome[name]["n_images"] = len(other)
        outcome[name]["n_positives"] = int(other.binary_label.sum())
    outcome["passes"] = bool(outcome["standardised"]["balanced_accuracy"] > outcome["raw"]["balanced_accuracy"])
    return outcome


def load_study(path=STUDY_CONFIG):
    return yaml.safe_load(path.read_text())


def study_table(study):
    split = read_table(COMMON_SPLIT_DIR / "all.csv")
    return load_table(pd.read_csv(REPO_ROOT / study["measurements"]), split)


def freeze_study(study, manifest=MANIFEST):
    files = {"measurements": REPO_ROOT / study["measurements"], "common_split": COMMON_SPLIT_DIR / "all.csv"}
    return freeze(files, {"study": study}, manifest)


def run_once(study, out_dir, manifest=MANIFEST):
    """Score both test sets and write the tables. Won't run twice."""
    read_record(manifest)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists: the test sets are scored only once")
    scores, comparison = run_study(study_table(study), study)
    out_dir.mkdir(parents=True)
    scores.to_csv(out_dir / "scores.csv", index=False)
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["gate", "freeze", "run"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    study = load_study()
    if args.action == "gate":
        gate = camera_gate(study_table(study), study)
        print(json.dumps(gate, indent=2))
        if args.out:
            write_json(args.out, gate)
    elif args.action == "freeze":
        print(freeze_study(study)["git_commit"])
    else:
        print(run_once(study, args.out).to_string(index=False))


if __name__ == "__main__":
    main()
