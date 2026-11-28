"""Tables for E24 to E29 from the finished runs: one row per run, the mean and spread over seeds
for each experiment, and the per-seed difference of each controlled pair.

Usage: python -m glaucoma_project.family2_anatomy_guided.anatomy_summary --runs runs/anatomy_cnn --out DIR
       [--selection-file runs.json]   (a list of run folder names, chosen before looking at the scores)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["auroc", "average_precision", "sensitivity", "specificity", "brier", "log_loss"]
SEEDS = {2440, 2441, 2442}
# (changed experiment, its control): E1 vs E0 is E25 vs E24, and so on
PAIRS = [("E1", "E0"), ("E2", "E0"), ("E3", "E0"), ("E4", "E3"), ("E5", "E4")]


def check_selection(runs_dir, selected):
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("The selection must list each run folder once")
    for name in selected:
        if Path(name).name != name or not (Path(runs_dir) / name / "summary.json").is_file():
            raise ValueError(f"Selected run is missing: {name}")


def read_runs(runs_dir, selected=None):
    """One row per finished run that used pretrained weights (software-test runs are skipped)."""
    if selected is not None:
        check_selection(runs_dir, selected)
    rows = []
    for path in sorted(Path(runs_dir).glob("*/summary.json")):
        if selected is not None and path.parent.name not in selected:
            continue
        summary = json.loads(path.read_text())
        if not summary["pretrained"]:
            if selected is not None:
                raise ValueError("A selected run is a software test without pretrained weights")
            continue
        config = summary["config"]
        rows.append({"experiment": config["experiment"], "seed": config["seed"], "name": config["name"],
                     "hypothesis": config["hypothesis"], "best_epoch": summary["best_epoch"],
                     "threshold": summary["threshold"], **{m: summary["metrics"][m] for m in METRICS},
                     "run_directory": str(path.parent)})
    if not rows:
        raise ValueError("No finished runs with pretrained weights")
    runs = pd.DataFrame(rows)
    if runs.duplicated(["experiment", "seed"]).any():
        raise ValueError("Two runs for the same experiment and seed: choose one set of runs up front")
    return runs


def experiment_table(runs):
    """Mean and standard deviation over seeds, best experiment first."""
    rows = []
    for experiment, group in runs.groupby("experiment"):
        row = {"experiment": experiment, "name": group.name.iloc[0], "n_seeds": len(group),
               "seeds": ",".join(str(s) for s in sorted(group.seed)),
               "complete_three_seed_comparison": set(group.seed) == SEEDS}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["auroc_mean", "average_precision_mean"], ascending=False)


def paired_table(runs):
    """For each controlled pair: changed minus control, seed by seed."""
    rows = []
    for changed, control in PAIRS:
        left = runs[runs.experiment == changed].set_index("seed")
        right = runs[runs.experiment == control].set_index("seed")
        for seed in sorted(set(left.index) & set(right.index)):
            rows.append({"treatment": changed, "control": control, "seed": seed,
                         "delta_validation_auroc": left.loc[seed, "auroc"] - right.loc[seed, "auroc"],
                         "delta_validation_ap": left.loc[seed, "average_precision"]
                         - right.loc[seed, "average_precision"]})
    return pd.DataFrame(rows)


def summarize(runs_dir, selected=None):
    runs = read_runs(runs_dir, selected)
    return runs, experiment_table(runs), paired_table(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection-file", type=Path)
    args = parser.parse_args()
    selected = json.loads(args.selection_file.read_text()) if args.selection_file else None
    runs, experiments, pairs = summarize(args.runs, selected)
    args.out.mkdir(parents=True)
    if selected is not None:
        (args.out / "selected_runs.json").write_text(json.dumps(selected, indent=2) + "\n")
    runs.to_csv(args.out / "experiment_log.csv", index=False)
    experiments.to_csv(args.out / "validation_comparison.csv", index=False)
    pairs.to_csv(args.out / "paired_seed_differences.csv", index=False)
    print(experiments.to_string(index=False))


if __name__ == "__main__":
    main()
