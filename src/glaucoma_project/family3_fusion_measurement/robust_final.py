"""X5 after the gate: train the robust U-Net on CHAKSU train, fit the Baseline A classifier on its
measurements, freeze both, then score the two test sets once.

Usage (design in docs/experiment_log.md, "X5 clarification"):
  python -m glaucoma_project.family3_fusion_measurement.robust_final CONFIG train
  python -m glaucoma_project.family3_fusion_measurement.robust_final CONFIG fit-classifier
  python -m glaucoma_project.family3_fusion_measurement.robust_final CONFIG freeze
  python -m glaucoma_project.family3_fusion_measurement.robust_final CONFIG score --out DIR
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.measurements_model.classification.baseline import labelled, run_baseline
from glaucoma_project.baselines.measurements_model.measurements.cdr import measure
from glaucoma_project.baselines.measurements_model.measurements.extract import COLUMNS
from glaucoma_project.baselines.measurements_model.segmentation.model import DiscCupUNet
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_masks
from glaucoma_project.baselines.measurements_model.segmentation.train import fit
from glaucoma_project.family1_image_classifier.variant_study import arm_config, load_study, runs_directory
from glaucoma_project.family3_fusion_measurement.adapt import adapt_batchnorm
from glaucoma_project.shared.data.segmentation import make_loader, segmentation_rows
from glaucoma_project.shared.evaluation.classification import evaluate
from glaucoma_project.shared.evaluation.compare import paired_auc_difference
from glaucoma_project.shared.evaluation.metrics import agreement, dice
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import freeze, read_record
from glaucoma_project.shared.runtime import environment_record, pick_device, set_seed

DEVELOPMENT_SPLITS = ("train", "validation")
TEST_SPLITS = ("in_domain_test", "external_test")


def model_directory(study):
    return runs_directory(study) / "final"


def manifest_path(study):
    return REPO_ROOT / "docs" / f"frozen_{study['name']}.json"


def measure_rows(model, rows, root, config, device, adapt):
    """For each photo: the ratios from the predicted masks, the same ratios from the expert masks
    (named expert_...), and the Dice of disc and cup. With adapt=True the batch-norm statistics are
    first re-estimated on these photos (no labels or masks are used for that)."""
    loader = make_loader(None, config["batch_size"], root, config["num_workers"], training=False, rows=rows)
    if adapt:
        model = adapt_batchnorm(model, loader, device)
    records = []
    for batch in loader:
        predicted = predict_masks(model, batch["image"])
        expert = batch["mask"]
        overlap = dice(predicted, expert)
        for i, image_id in enumerate(batch["image_id"]):
            record = {"image_id": image_id}
            record.update(measure(predicted[i][0].numpy(), predicted[i][1].numpy()))
            for name, value in measure(expert[i][0].numpy(), expert[i][1].numpy()).items():
                record[f"expert_{name}"] = value
            record["dice_disc"] = overlap[i, 0].item()
            record["dice_cup"] = overlap[i, 1].item()
            records.append(record)
    return rows[[*COLUMNS, "split"]].merge(pd.DataFrame(records), on="image_id", validate="one_to_one")


def fit_classifier(model, rows, root, config, device, classifier_config):
    """The Baseline A recipe (C by grouped cross-validation, Youden cutoff) on this U-Net's
    measurements of the development photos. Each split is adapted on its own photos."""
    parts = []
    for split in DEVELOPMENT_SPLITS:
        parts.append(measure_rows(model, rows[rows.split == split], root, config, device, adapt=True))
    measurements = pd.concat(parts, ignore_index=True).assign(source="predicted")
    result = run_baseline(measurements, "predicted", classifier_config)
    return {"model": result.model, "threshold": result.threshold, "best_c": result.best_c}


def compare_with_baseline_a(measurements, score, baseline, n_bootstrap, seed):
    """For each test set: AUC of our score minus AUC of the frozen Baseline A score on the same
    photos, with a paired bootstrap over patient groups. measurements holds only labelled photos,
    in the same order as score."""
    table = measurements.assign(score=score)
    rows = []
    for split, part in table.groupby("split", sort=False):
        reference = baseline[(baseline.split == split) & (baseline.source == "predicted")]
        merged = part.merge(reference[["image_id", "score"]], on="image_id", suffixes=("", "_baseline"), how="left")
        if merged.score_baseline.isna().any():
            raise ValueError(f"A baseline score is missing for some photos of {split}")
        difference = paired_auc_difference(merged.binary_label, merged.score, merged.score_baseline,
                                           merged.analysis_group, n_bootstrap, seed)
        rows.append({"split": split, "n": len(merged), **difference})
    return pd.DataFrame(rows)


def train_final(study, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Train the robust U-Net on CHAKSU train; the best epoch is picked on CHAKSU validation.
    Never reuses a folder."""
    device = device or pick_device()
    config = arm_config(study, "variant", study["final_seed"])
    folder = model_directory(study)
    folder.mkdir(parents=True)
    write_json(folder / "run.json", environment_record(device))
    set_seed(config["seed"])
    train_loader = make_loader("train", config["batch_size"], root, config["num_workers"], training=True,
                               profile=config["augment_profile"], splits_dir=splits_dir)
    validation_loader = make_loader("validation", config["batch_size"], root, config["num_workers"],
                                    splits_dir=splits_dir)
    model = DiscCupUNet(config["encoder"], config["pretrained"]).to(device)
    fit(model, train_loader, validation_loader, folder, config, device)
    return folder


def fit_final_classifier(study, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    device = device or pick_device()
    config = arm_config(study, "variant", study["final_seed"])
    path = model_directory(study) / "classifier.joblib"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    classifier_config = yaml.safe_load((REPO_ROOT / study["classifier_config"]).read_text())
    model = load_model(model_directory(study), config["encoder"], device)
    rows = pd.concat([segmentation_rows(split, splits_dir) for split in DEVELOPMENT_SPLITS], ignore_index=True)
    joblib.dump(fit_classifier(model, rows, root, config, device, classifier_config), path)
    return path


def freeze_final(study, manifest=None):
    """Record the commit and the fingerprints of the weights, the classifier, the split and the
    Baseline A scores used in the comparison."""
    folder = model_directory(study)
    files = {"segmentation_weights": folder / "best.pt", "classifier": folder / "classifier.joblib",
             "common_split": COMMON_SPLIT_DIR / "all.csv", "baseline_a_scores": REPO_ROOT / study["baseline_scores"]}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Not finished: {missing}")
    return freeze(files, {"study": study}, manifest or manifest_path(study))


def score_test_sets(study, out_dir, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR, manifest=None):
    """Score both test sets once with the frozen U-Net and classifier, each test set adapted on its
    own photos. Won't run twice."""
    device = device or pick_device()
    files = read_record(manifest or manifest_path(study))["files"]
    out_dir.mkdir(parents=True)  # fails if it exists, which means the test sets were already used
    config = arm_config(study, "variant", study["final_seed"])
    weights = REPO_ROOT / files["segmentation_weights"]["path"]
    model = load_model(weights.parent, config["encoder"], device)
    classifier = joblib.load(REPO_ROOT / files["classifier"]["path"])
    baseline = pd.read_csv(REPO_ROOT / files["baseline_a_scores"]["path"])
    features = yaml.safe_load((REPO_ROOT / study["classifier_config"]).read_text())["features"]

    # measure with adaptation (the method) and without (only to describe the difference)
    measurements = {}
    for adapt in [True, False]:
        parts = [measure_rows(model, segmentation_rows(split, splits_dir), root, config, device, adapt)
                 for split in TEST_SPLITS]
        measurements[adapt] = pd.concat(parts, ignore_index=True)

    main = labelled(measurements[True])
    score = classifier["model"].predict_proba(main[features])[:, 1]
    n = study["n_bootstrap"]
    seed = study["bootstrap_seed"]
    comparison = compare_with_baseline_a(main, score, baseline, n, seed)

    tables = []
    for split, part in main.groupby("split", sort=False):
        table = evaluate(part.binary_label, score[main.split == split], classifier["threshold"], n, seed)
        tables.append(table.assign(split=split).reset_index(names="metric"))
    classification = pd.concat(tables, ignore_index=True)

    rows = []
    for adapt, table in measurements.items():
        for split, part in table.groupby("split", sort=False):
            vcdr = agreement(part.vcdr, part.expert_vcdr)
            rows.append({"split": split, "adapted": adapt, "dice_disc": part.dice_disc.mean(),
                         "dice_cup": part.dice_cup.mean(), "vcdr_mae": vcdr["mae"], "vcdr_pearson": vcdr["pearson"]})
    segmentation = pd.DataFrame(rows)

    comparison.to_csv(out_dir / "comparison.csv", index=False)
    classification.to_csv(out_dir / "classification.csv", index=False)
    segmentation.to_csv(out_dir / "segmentation.csv", index=False)
    measurements[True].to_csv(out_dir / "measurements_test.csv", index=False)
    main.assign(score=score)[["image_id", "split", "binary_label", "score"]].to_csv(out_dir / "scores.csv", index=False)
    return {"comparison": comparison, "segmentation": segmentation}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    parser.add_argument("action", choices=["train", "fit-classifier", "freeze", "score"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    study = load_study(args.study)
    if args.action == "train":
        print("Run folder:", train_final(study))
    elif args.action == "fit-classifier":
        print("Classifier:", fit_final_classifier(study))
    elif args.action == "freeze":
        print(freeze_final(study)["git_commit"])
    else:
        results = score_test_sets(study, args.out or runs_directory(study) / "test")
        print(results["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
