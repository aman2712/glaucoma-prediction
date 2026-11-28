"""E31: score the three-seed EfficientNet (E2) and ResNet-18 (E0) ensembles once on both test sets.

Usage:
  python -m glaucoma_project.family1_image_classifier.ensemble_test prepare --out DIR --runs DIR \
      --selection FILE [--historical RUN]     fix the runs and the validation cutoffs
  python -m glaucoma_project.family1_image_classifier.ensemble_test evaluate --out DIR   score the test sets once

Each ensemble averages its three seeds (mean logit of the probabilities). The cutoff of each
ensemble comes from CHAKSU validation only. --historical adds the saved scores of Baseline B's
original run as a third comparator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from glaucoma_project import PREPARED_ROOT
from glaucoma_project.baselines.image_model.plots import plot_diagnostics
from glaucoma_project.baselines.image_model.predict import attach_metadata
from glaucoma_project.baselines.image_model.report import evaluation_tables
from glaucoma_project.family2_anatomy_guided.anatomy_cnn import AnatomyModel
from glaucoma_project.family2_anatomy_guided.anatomy_study import PhotoDataset, development_rows, run_epoch
from glaucoma_project.shared.analysis import probability_ensemble
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.evaluation.screening import metric_values, select_threshold
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.runtime import pick_device

ARMS = ["E0", "E2"]
SEEDS = [2440, 2441, 2442]
TEST_PARTITIONS = ["in_domain_test", "external_test"]
TARGET_SENSITIVITY = 0.9
HISTORICAL_THRESHOLD = 0.00786661822348833  # Baseline B's original cutoff
BOOTSTRAP_SEED = 151126
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_METRICS = ["auroc", "average_precision", "sensitivity", "specificity", "balanced_accuracy", "brier"]


def arm_runs(runs, selected, arm, validation):
    """The selected runs of one arm: their saved validation predictions and a short record of each."""
    frames, entries = [], []
    truth = validation.set_index("image_id").binary_label
    for name in selected:
        path = runs / name
        summary = json.loads((path / "summary.json").read_text())
        if summary["config"]["experiment"] != arm:
            continue
        if not summary["pretrained"]:
            raise ValueError("Use finished runs with pretrained weights")
        predictions = pd.read_csv(path / "validation_predictions.csv")
        if set(predictions.image_id) != set(validation.image_id):
            raise ValueError("A run was validated on different photos")
        if not np.array_equal(predictions.label, truth.loc[predictions.image_id].to_numpy()):
            raise ValueError("A run's validation labels don't match the split")
        frames.append(predictions)
        entries.append({"run": str(path.resolve()), "seed": summary["config"]["seed"],
                        "best_epoch": summary["best_epoch"]})
    if sorted(entry["seed"] for entry in entries) != SEEDS:
        raise ValueError(f"Need exactly the seeds {SEEDS} for {arm}")
    return frames, entries


def prepare(out, runs, selection, historical=None):
    """Fix each ensemble's runs and its validation cutoff, and write them to out/protocol.json."""
    validation = development_rows()["validation"]
    selected = json.loads(selection.read_text())
    arms = {}
    for arm in ARMS:
        frames, entries = arm_runs(runs, selected, arm, validation)
        ensemble = probability_ensemble(frames)
        threshold = select_threshold(ensemble.label, ensemble.probability, TARGET_SENSITIVITY)
        arms[arm] = {"runs": entries, "threshold": threshold,
                     "validation_metrics": metric_values(ensemble.label, ensemble.probability, threshold)}
    previous = {}
    if historical:
        for partition in TEST_PARTITIONS:
            previous[partition] = str((historical / "final_evaluation" / f"{partition}_predictions.csv").resolve())
    out.mkdir(parents=True)
    write_json(out / "protocol.json", {
        "arms": arms, "historical": previous, "historical_threshold": HISTORICAL_THRESHOLD,
        "method": "mean of clipped probability logits across three seeds",
        "threshold_source": "CHAKSU validation only; >=90% sensitivity",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "test_reuse": "Earlier experiments already scored these test sets: exploratory evidence only."})
    for arm, entry in arms.items():
        print(arm, "validation cutoff", entry["threshold"])


def aligned_scores(predictions):
    """Put every model's probabilities in the same image order. Returns (labels, groups, {model: scores})."""
    names = list(predictions)
    reference = predictions[names[0]].sort_values("image_id").reset_index(drop=True)
    key = ["image_id", "label", "analysis_group"]
    scores = {}
    for name in names:
        table = predictions[name].sort_values("image_id").reset_index(drop=True)
        if not table[key].equals(reference[key]):
            raise ValueError("The models scored different photos")
        scores[name] = table.probability.to_numpy()
    groups = [np.asarray(rows) for rows in reference.groupby("analysis_group").indices.values()]
    return reference.label.to_numpy(), groups, scores


def quantiles(values):
    low, high = np.quantile(values, [0.025, 0.975])
    return low, high


def bootstrap(predictions, thresholds, seed, iterations):
    """Intervals for each model's metrics, and for E2's AUC minus every other model's, from the
    same resampled patient groups."""
    y, groups, scores = aligned_scores(predictions)
    names = list(scores)
    rng = np.random.default_rng(seed)
    samples = {name: {metric: [] for metric in BOOTSTRAP_METRICS} for name in names}
    differences = {name: [] for name in names if name != "E2"}
    for _ in range(iterations):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[rows])) < 2:
            continue
        values = {name: metric_values(y[rows], score[rows], thresholds[name]) for name, score in scores.items()}
        for name in names:
            for metric in BOOTSTRAP_METRICS:
                samples[name][metric].append(values[name][metric])
        for name in differences:
            differences[name].append(values["E2"]["auroc"] - values[name]["auroc"])

    intervals = []
    for name in names:
        estimate = metric_values(y, scores[name], thresholds[name])
        for metric in BOOTSTRAP_METRICS:
            low, high = quantiles(samples[name][metric])
            intervals.append({"model": name, "metric": metric, "estimate": estimate[metric], "lower_95": low,
                              "upper_95": high, "valid_resamples": len(samples[name][metric]),
                              "analysis_groups": len(groups)})
    paired = []
    for name, values in differences.items():
        low, high = quantiles(values)
        estimate = roc_auc_score(y, scores["E2"]) - roc_auc_score(y, scores[name])
        paired.append({"comparison": f"E2 minus {name}", "metric": "auroc", "estimate": estimate,
                       "lower_95": low, "upper_95": high, "valid_resamples": len(values),
                       "analysis_groups": len(groups)})
    return pd.DataFrame(intervals), pd.DataFrame(paired)


def score_arm(name, arm, rows, root, device, dest, partition):
    """Score the test rows with each seed of one arm; save each seed's scores and return the ensemble."""
    loader = DataLoader(PhotoDataset(rows, root), batch_size=16, shuffle=False, num_workers=0)
    frames = []
    for entry in arm["runs"]:
        checkpoint = torch.load(Path(entry["run"]) / "best.pt", map_location="cpu", weights_only=True)
        model = AnatomyModel(checkpoint["config"], pretrained=False).to(device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        _, predictions = run_epoch(model, loader, device)
        predictions = attach_metadata(predictions, rows)
        predictions.to_csv(dest / f"{partition}_{name}_seed{entry['seed']}_predictions.csv", index=False)
        frames.append(predictions)
    return probability_ensemble(frames)


def evaluate(out, root, device):
    """Score both test sets once with the fixed ensembles and cutoffs."""
    protocol = json.loads((out / "protocol.json").read_text())
    dest = out / "evaluation"
    dest.mkdir()  # fails if it exists: the test sets are scored only once
    partitions = load_common_split()
    metrics, intervals, paired = [], [], []
    for partition in TEST_PARTITIONS:
        rows = partitions[partition]
        check_images(root, rows)
        predictions, thresholds = {}, {}
        for name, arm in protocol["arms"].items():
            predictions[name] = score_arm(name, arm, rows, root, device, dest, partition)
            thresholds[name] = arm["threshold"]
        if protocol["historical"]:
            historical = pd.read_csv(protocol["historical"][partition])
            if set(historical.image_id) != set(rows.image_id):
                raise ValueError("Baseline B's saved scores cover different photos")
            predictions["historical_B"] = attach_metadata(historical[["image_id", "label", "probability"]], rows)
            thresholds["historical_B"] = protocol["historical_threshold"]

        for name, table in predictions.items():
            table.to_csv(dest / f"{partition}_{name}_predictions.csv", index=False)
            metrics.append({"partition": partition, "model": name,
                            **metric_values(table.label, table.probability, thresholds[name])})
            _, cameras = evaluation_tables(table, thresholds[name])
            cameras.to_csv(dest / f"{partition}_{name}_camera_metrics.csv", index=False)
            plot_diagnostics(table, thresholds[name], f"{partition} {name}", dest / f"{partition}_{name}_curves.png")
        ci, difference = bootstrap(predictions, thresholds, protocol["bootstrap_seed"], protocol["bootstrap_resamples"])
        ci.insert(0, "partition", partition)
        difference.insert(0, "partition", partition)
        intervals.append(ci)
        paired.append(difference)

    pd.DataFrame(metrics).to_csv(dest / "metrics.csv", index=False)
    pd.concat(intervals).to_csv(dest / "confidence_intervals.csv", index=False)
    pd.concat(paired).to_csv(dest / "paired_auroc_differences.csv", index=False)
    write_json(dest / "completion.json", {"complete": True})
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.concat(paired).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "evaluate"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--historical", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out, args.runs, args.selection, args.historical)
    else:
        evaluate(args.out, PREPARED_ROOT, pick_device())


if __name__ == "__main__":
    main()
