"""Freeze the developed image-only model, then score it once on the two test sets.

Usage: python -m glaucoma_project.baselines.image_model.final --run-dir RUN [--check-only]

The results go to RUN/final_evaluation/, which is never overwritten.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import pandas as pd
import torch

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT
from glaucoma_project.baselines.image_model.model import UNTRAINED, restore_model
from glaucoma_project.baselines.image_model.predict import operating_threshold, predict_rows
from glaucoma_project.baselines.image_model.report import save_report
from glaucoma_project.shared.data.classification import check_images
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.evaluation.bootstrap import grouped_bootstrap
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import sha256_file
from glaucoma_project.shared.runtime import pick_device

TEST_PARTITIONS = ("in_domain_test", "external_test")


def load_checkpoint(run_dir):
    return torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)


def refuse_measurements(config):
    if config.get("measurement_columns"):
        raise ValueError("Models with measurement inputs are scored by the combined-model study instead")


def freeze_run(run_dir, splits_dir=COMMON_SPLIT_DIR):
    """Write frozen_protocol.json: fingerprints of the checkpoint and the split, and the cutoff.
    If it already exists, return the saved one."""
    path = run_dir / "frozen_protocol.json"
    if path.exists():
        return json.loads(path.read_text())
    checkpoint = load_checkpoint(run_dir)
    config = checkpoint["config"]
    refuse_measurements(config)
    record = {
        "checkpoint_sha256": sha256_file(run_dir / "best.pt"),
        "common_split_sha256": sha256_file(splits_dir / "all.csv"),
        "threshold": operating_threshold(run_dir), "threshold_source": "CHAKSU validation only",
        "target_validation_sensitivity": config["target_sensitivity"],
        "model_name": config["model_name"], "weights": checkpoint["weights"],
        "best_epoch": checkpoint["best_epoch"],
        "label_definition": "CHAKSU normal vs glaucoma suspect; PAPILA healthy vs clinical glaucoma",
        "probability_note": "Uncalibrated sigmoid score; not a validated clinical disease probability"}
    write_json(path, record)
    return record


def check_saved_run(run_dir, splits_dir=COMMON_SPLIT_DIR):
    """Check that a finished development run hangs together, before freezing. No test data is read."""
    if (run_dir / "final_evaluation").exists():
        raise ValueError("final_evaluation already exists: look at it, never overwrite or delete it")
    audit = json.loads((run_dir / "input_audit.json").read_text())
    if sha256_file(splits_dir / "all.csv") != audit["common_split_sha256"]:
        raise ValueError("The split is different from the one used for training")
    if json.loads((run_dir / "config.json").read_text()) != load_checkpoint(run_dir)["config"]:
        raise ValueError("config.json is different from the checkpoint's settings")
    saved = pd.read_csv(run_dir / "validation_metrics.csv", float_precision="round_trip")
    saved = saved.loc[saved.operating_point == "validation_selected", "threshold"]
    if len(saved) != 1 or not math.isclose(saved.iloc[0], operating_threshold(run_dir), abs_tol=1e-12):
        raise ValueError("The saved cutoff doesn't match the saved validation predictions")


def final_evaluation(run_dir, device, root=PREPARED_ROOT, splits_dir=COMMON_SPLIT_DIR):
    """Score the frozen model once on the CHAKSU test split and on PAPILA, with the frozen cutoff.
    Returns the overall metrics of both."""
    protocol = json.loads((run_dir / "frozen_protocol.json").read_text())
    model, checkpoint = restore_model(run_dir / "best.pt", device)
    config = checkpoint["config"]
    refuse_measurements(config)
    if checkpoint["weights"] == UNTRAINED:
        warnings.warn("Software test only: this model has no pretrained weights")
    partitions = load_common_split(splits_dir)
    out_dir = run_dir / "final_evaluation"
    out_dir.mkdir()  # fails if it exists: the test sets are scored only once

    results = []
    for name in TEST_PARTITIONS:
        rows = partitions[name]
        check_images(root, rows)
        predictions = predict_rows(model, rows, root, config, device)
        results.append(save_report(name, predictions, protocol["threshold"], root, out_dir))
        intervals = grouped_bootstrap(predictions, protocol["threshold"], config["seed"], config["n_bootstrap"])
        intervals.to_csv(out_dir / f"{name}_confidence_intervals.csv", index=False)
    comparison = pd.concat(results, ignore_index=True)
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    write_json(out_dir / "completion.json", {"protocol": protocol, "complete": True})
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="only check the saved run; don't freeze or touch any test photo")
    args = parser.parse_args()
    check_saved_run(args.run_dir)
    print("Saved run is consistent; threshold", operating_threshold(args.run_dir))
    if not args.check_only:
        freeze_run(args.run_dir)
        print(final_evaluation(args.run_dir, pick_device()).to_string(index=False))
