"""Error and trust analysis of the main model (robust_segmentation), from its saved test results.

It reads only the frozen test run's per-photo scores and measurements, so it opens no photo and
changes nothing. It was done after the test results were seen, so it describes the model; it is
not used to change the model or its threshold. The small summary tables and one figure go to
docs/records/trust/, which notebooks/09_trust_and_errors.ipynb shows.

With --comparisons it instead writes the paired AUC differences between the main models
(comparisons.csv) and the calibration of measurement_baseline next to the main model's
(calibration_by_model.csv), both also post hoc. That needs the photo_baseline per-photo scores, which are kept
locally in data/ and are not in the repository.
"""
import argparse
import math

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from glaucoma_project import COMMON_SPLIT_DIR, FROZEN_DIR, RECORDS_DIR, REPO_ROOT
from glaucoma_project.shared.evaluation.compare import paired_auc_difference
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.evaluation.screening import calibration_metrics, confusion_metrics, ranking_metrics, reliability_table
from glaucoma_project.shared.freeze import read_record, sha256_file

TEST_DIR = REPO_ROOT / "runs" / "robust_segmentation" / "test"
OUT_DIR = RECORDS_DIR / "trust"
TEST_SETS = {"in_domain_test": "CHAKSU test", "external_test": "PAPILA"}
RELIABILITY_BINS = 5  # few photos per test set, so wide bins
SMALL_GROUP = 5  # fewer glaucoma photos than this: too few to judge
POST_HOC_SENSITIVITIES = (0.80, 0.90)
MEASUREMENT_SCORES = REPO_ROOT / "runs" / "final" / "common_split" / "scores.csv"
PHOTO_SCORES_DIR = REPO_ROOT / "data" / "teammate_scores"  # local only: it holds patient ids
COMPARED_PAIRS = [("measurement_baseline", "photo_baseline"), ("robust_segmentation", "photo_baseline"),
                  ("robust_segmentation", "expert_outlines"), ("measurement_baseline", "expert_outlines")]
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 2440


def load_results(test_dir=TEST_DIR):
    """One row per labelled test photo: its score, camera, ratios and outline quality."""
    scores = pd.read_csv(test_dir / "scores.csv")
    measurements = pd.read_csv(test_dir / "measurements_test.csv").drop(columns="binary_label")
    results = scores.merge(measurements, on=["image_id", "split"], how="left", validate="one_to_one")
    if results.camera.isna().any():
        raise ValueError(f"{results.camera.isna().sum()} scored photos have no saved measurements")
    return results


def frozen_threshold(record=FROZEN_DIR / "robust_segmentation.json"):
    classifier = REPO_ROOT / read_record(record)["files"]["classifier"]["path"]
    return float(joblib.load(classifier)["threshold"])


def outcome(label, score, threshold):
    """What the frozen threshold did with one photo."""
    if label == 1:
        return "caught" if score >= threshold else "missed"
    return "false alarm" if score >= threshold else "cleared"


def rates(part, threshold):
    """AUC, sensitivity and specificity of one group of photos."""
    y, p = part.binary_label.astype(int).to_numpy(), part.score.to_numpy()
    confusion = confusion_metrics(y, p, threshold)
    return {"photos": len(part), "glaucoma": int(y.sum()), "auroc": ranking_metrics(y, p)["auroc"],
            "sensitivity": confusion["sensitivity"], "specificity": confusion["specificity"],
            "missed": confusion["fn"], "false_alarms": confusion["fp"]}


def by_test_set(results, threshold):
    return pd.DataFrame([{"test_set": name, **rates(results[results.split == split], threshold)}
                         for split, name in TEST_SETS.items()])


def by_camera(results, threshold):
    """The same numbers per camera. Groups with few glaucoma photos are marked."""
    rows = []
    for split, name in TEST_SETS.items():
        for camera, part in results[results.split == split].groupby("camera"):
            row = {"test_set": name, "camera": camera, **rates(part, threshold)}
            row["too_few_to_judge"] = row["glaucoma"] < SMALL_GROUP
            rows.append(row)
    return pd.DataFrame(rows)


def error_profile(results, threshold):
    """For each kind of outcome: how big the cup is by the expert's outline and by the model's,
    and how well the model's outline overlaps the expert's (medians)."""
    table = results.assign(outcome=[outcome(label, score, threshold)
                                    for label, score in zip(results.binary_label, results.score)])
    table["test_set"] = table.split.map(TEST_SETS)
    profile = table.groupby(["test_set", "outcome"]).agg(
        photos=("image_id", "size"), expert_vertical_ratio=("expert_vcdr", "median"),
        model_vertical_ratio=("vcdr", "median"), disc_dice=("dice_disc", "median"),
        cup_dice=("dice_cup", "median"))
    return profile.reset_index()


def calibration(results):
    """Does the score mean what it says? Brier score and calibration error, and the average score
    next to the real share of glaucoma."""
    rows = []
    for split, name in TEST_SETS.items():
        part = results[results.split == split]
        metrics = calibration_metrics(part.binary_label.astype(int).to_numpy(), part.score.to_numpy())
        rows.append({"test_set": name, "mean_score": part.score.mean(), "glaucoma_share": part.binary_label.mean(),
                     "brier": metrics["brier"], "calibration_error": metrics["ece_10_bins"]})
    return pd.DataFrame(rows)


def reliability(results):
    """Photos grouped by score: average score against the share that had glaucoma."""
    tables = []
    for split, name in TEST_SETS.items():
        part = results[results.split == split]
        table = reliability_table(part.binary_label.astype(int).to_numpy(), part.score.to_numpy(), RELIABILITY_BINS)
        tables.append(table.assign(test_set=name))
    return pd.concat(tables, ignore_index=True)


def threshold_for_sensitivity(results, split, sensitivity):
    """The highest threshold that still catches this share of the split's glaucoma photos."""
    positives = np.sort(results[(results.split == split) & (results.binary_label == 1)].score.to_numpy())[::-1]
    return float(positives[math.ceil(sensitivity * len(positives)) - 1])


def thresholds(results, threshold):
    """The frozen threshold, and (after the fact, for discussion only) the thresholds that would
    have caught 80% and 90% of PAPILA's glaucoma eyes, each with its result on both test sets."""
    choices = [("frozen (chosen on CHAKSU development)", threshold)]
    choices += [(f"catches {s:.0%} of PAPILA glaucoma (post-hoc)", threshold_for_sensitivity(results, "external_test", s))
                for s in POST_HOC_SENSITIVITIES]
    rows = []
    for label, value in choices:
        row = {"threshold": label, "value": value}
        for split, name in TEST_SETS.items():
            part = rates(results[results.split == split], value)
            row[f"{name} sensitivity"] = part["sensitivity"]
            row[f"{name} specificity"] = part["specificity"]
        rows.append(row)
    return pd.DataFrame(rows)


def figure(results, reliability_rows, threshold):
    """Left: is the score a probability? Right: PAPILA scores by label, with the frozen threshold."""
    fig = Figure(figsize=(11, 4.2))
    left, right = fig.subplots(1, 2)
    left.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="perfectly calibrated")
    for name, part in reliability_rows.groupby("test_set", sort=False):
        left.plot(part.mean_score, part.observed_rate, marker="o", label=name)
    left.set(xlabel="average score in the group", ylabel="share with glaucoma", xlim=(0, 1), ylim=(0, 1),
             title="Can the score be read as a probability?")
    left.legend(loc="upper left", fontsize=8)
    papila = results[results.split == "external_test"]
    bins = np.linspace(0, 1, 21)
    right.hist(papila[papila.binary_label == 0].score, bins=bins, alpha=0.6, label="healthy")
    right.hist(papila[papila.binary_label == 1].score, bins=bins, alpha=0.6, label="glaucoma")
    right.axvline(threshold, color="black", lw=1)
    right.text(threshold + 0.01, right.get_ylim()[1] * 0.9, "frozen threshold", fontsize=8)
    right.set(xlabel="score", ylabel="PAPILA photos", title="PAPILA scores by true label")
    right.legend(fontsize=8)
    fig.tight_layout()
    return fig


def write_all(out=OUT_DIR, test_dir=TEST_DIR):
    """Compute every table and the figure and save them. Returns the tables."""
    results = load_results(test_dir)
    threshold = frozen_threshold()
    tables = {"test_sets": by_test_set(results, threshold), "cameras": by_camera(results, threshold),
              "error_profile": error_profile(results, threshold), "calibration": calibration(results),
              "reliability": reliability(results), "thresholds": thresholds(results, threshold)}
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    figure(results, tables["reliability"], threshold).savefig(out / "trust.png", dpi=130)
    return tables


def paired_comparisons(scores, pairs, truth, n_bootstrap=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """AUC of the first model minus the second, per test set, on the photos both scored.

    ``scores`` is {split: {model: table of image_id, score}}; ``truth`` holds image_id, binary_label and
    analysis_group, the patient group that the paired bootstrap resamples.
    """
    rows = []
    for split, models in scores.items():
        for first, second in pairs:
            shared = models[first].merge(models[second], on="image_id", suffixes=("_first", "_second"),
                                         validate="one_to_one")
            shared = shared.merge(truth, on="image_id", validate="one_to_one").dropna(subset=["binary_label"])
            result = paired_auc_difference(shared.binary_label, shared.score_first, shared.score_second,
                                           shared.analysis_group, n_bootstrap, seed)
            rows.append({"test_set": TEST_SETS[split], "first": first, "second": second, "photos": len(shared),
                         "glaucoma": int(shared.binary_label.sum()), "auc_first": result["auc_a"],
                         "auc_second": result["auc_b"], "difference": result["difference"],
                         "ci_low": result["ci_low"], "ci_high": result["ci_high"]})
    return pd.DataFrame(rows)


def calibration_by_model(models):
    """``calibration`` of several models, from {name: results with split, binary_label and score}."""
    return pd.concat([calibration(results).assign(model=name) for name, results in models.items()], ignore_index=True)


def write_comparisons(out=OUT_DIR, test_dir=TEST_DIR, measurement_scores=MEASUREMENT_SCORES,
                      photo_dir=PHOTO_SCORES_DIR):
    """Save the paired comparisons of the frozen models' saved scores, with the hash of every input."""
    photo_files = {split: photo_dir / f"{split}_predictions.csv" for split in TEST_SETS}
    measured = pd.read_csv(measurement_scores)
    robust = pd.read_csv(test_dir / "scores.csv")
    columns = ["image_id", "score"]
    scores = {}
    for split in TEST_SETS:
        part = measured[measured.split == split]
        photo = pd.read_csv(photo_files[split]).rename(columns={"probability": "score"})
        scores[split] = {"measurement_baseline": part[part.source == "predicted"][columns],
                         "expert_outlines": part[part.source == "expert"][columns],
                         "robust_segmentation": robust[robust.split == split][columns],
                         "photo_baseline": photo[columns]}
    truth = pd.read_csv(COMMON_SPLIT_DIR / "all.csv")[["image_id", "binary_label", "analysis_group"]]
    table = paired_comparisons(scores, COMPARED_PAIRS, truth)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "comparisons.csv", index=False)
    calibration_by_model({"measurement_baseline": measured[measured.source == "predicted"],
                          "robust_segmentation": robust}).to_csv(out / "calibration_by_model.csv", index=False)
    inputs = {"measurement_scores": measurement_scores, "robust_scores": test_dir / "scores.csv",
              **{f"photo_scores_{split}": path for split, path in photo_files.items()}}
    write_json(out / "comparisons_inputs.json", {"post_hoc": True, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
               "seed": BOOTSTRAP_SEED, "input_sha256": {name: sha256_file(path) for name, path in inputs.items()}})
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparisons", action="store_true", help="write the paired comparisons instead")
    if parser.parse_args().comparisons:
        print(write_comparisons().round(3).to_string(index=False))
    else:
        for name, table in write_all().items():
            print(f"\n{name}\n{table.round(3).to_string(index=False)}")
