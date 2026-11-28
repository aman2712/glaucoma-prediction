"""X5 gate: is a U-Net trained with zoom and colour augmentation (plus batch-norm adaptation)
better on new cameras than the Baseline A U-Net?

Both are trained on one camera of the development data and scored (Dice) on the other cameras,
which stand in for a new camera. A variant that fails the gate is never scored on a test set.
The design is in docs/experiment_log.md ("X-series design" and the X5 clarification).

Usage:
  python -m glaucoma_project.family3_fusion_measurement.robust_study CONFIG gate-job N          prints "arm seed" of job N
  python -m glaucoma_project.family3_fusion_measurement.robust_study CONFIG gate-run ARM --seed S
  python -m glaucoma_project.family3_fusion_measurement.robust_study CONFIG gate-verdict
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT
from glaucoma_project.baselines.measurements_model.segmentation.model import DiscCupUNet
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model
from glaucoma_project.baselines.measurements_model.segmentation.train import fit, validate
from glaucoma_project.family1_image_classifier.variant_study import (GateRows, arm_config, gate_jobs, load_study,
                                                                     runs_directory)
from glaucoma_project.family3_fusion_measurement.adapt import adapt_batchnorm
from glaucoma_project.shared.data.segmentation import make_loader, segmentation_rows
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.runtime import environment_record, pick_device, set_seed


def gate_rows(source_camera, splits_dir=COMMON_SPLIT_DIR):
    """Train and validation photos of the source camera, and all development photos from the other
    cameras. Only development data; no test photo is listed."""
    train = segmentation_rows("train", splits_dir)
    validation = segmentation_rows("validation", splits_dir)
    development = pd.concat([train, validation], ignore_index=True)
    return GateRows(train[train.camera == source_camera],
                    validation[validation.camera == source_camera],
                    development[development.camera != source_camera])


def dice_on(model, rows, root, config, device, adapt):
    """Mean disc and cup Dice on these rows. With adapt=True the batch-norm statistics are first
    re-estimated on the same photos (no labels or masks are used for that)."""
    loader = make_loader(None, config["batch_size"], root, config["num_workers"], training=False, rows=rows)
    if adapt:
        model = adapt_batchnorm(model, loader, device)
    scores = validate(model, loader, device)
    return {"disc": scores["val_dice_disc"], "cup": scores["val_dice_cup"]}


def run_gate(study, arm, seed, gate, root, device=None):
    """Train one arm on the source camera and save its Dice scores. Never reuses a folder."""
    device = device or pick_device()
    config = arm_config(study, arm, seed)
    folder = runs_directory(study) / "gate" / f"{arm}_seed{seed}"
    folder.mkdir(parents=True)
    write_json(folder / "run.json", environment_record(device))
    set_seed(seed)

    batch, workers = config["batch_size"], config["num_workers"]
    train_loader = make_loader(None, batch, root, workers, training=True, profile=config["augment_profile"],
                               rows=gate.train)
    validation_loader = make_loader(None, batch, root, workers, training=False, rows=gate.validation)
    model = DiscCupUNet(config["encoder"], config["pretrained"]).to(device)
    fit(model, train_loader, validation_loader, folder, config, device)

    best = load_model(folder, config["encoder"], device)
    adapt = config["adapt"]
    scores = {"remidio_validation": dice_on(best, gate.validation, root, config, device, adapt),
              "shifted": dice_on(best, gate.shifted, root, config, device, adapt)}
    if adapt:
        # only to describe what the augmentation does on its own
        scores["shifted_without_adabn"] = dice_on(best, gate.shifted, root, config, device, adapt=False)
    write_json(folder / "scores.json", scores)
    return folder


def mean_dice(study, arm, key):
    """Average over the gate seeds of (disc Dice + cup Dice) / 2."""
    values = []
    for seed in study["gate_seeds"]:
        path = runs_directory(study) / "gate" / f"{arm}_seed{seed}" / "scores.json"
        scores = json.loads(path.read_text())[key]
        values.append((scores["disc"] + scores["cup"]) / 2)
    return sum(values) / len(values)


def gate_verdict(study):
    """The variant passes if it has a higher Dice than the baseline on the other cameras, and loses
    at most max_remidio_loss Dice on the source camera's validation photos."""
    verdict = {}
    for arm in ["variant", "baseline"]:
        verdict[arm] = {"shifted_dice": mean_dice(study, arm, "shifted"),
                        "remidio_validation_dice": mean_dice(study, arm, "remidio_validation")}
    first = runs_directory(study) / "gate" / f"variant_seed{study['gate_seeds'][0]}" / "scores.json"
    if "shifted_without_adabn" in json.loads(first.read_text()):
        verdict["variant"]["shifted_dice_without_adabn"] = mean_dice(study, "variant", "shifted_without_adabn")

    better_on_new_cameras = verdict["variant"]["shifted_dice"] > verdict["baseline"]["shifted_dice"]
    loss_on_source = verdict["baseline"]["remidio_validation_dice"] - verdict["variant"]["remidio_validation_dice"]
    verdict["passes"] = bool(better_on_new_cameras and loss_on_source <= study["max_remidio_loss"])
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    parser.add_argument("action", choices=["gate-job", "gate-run", "gate-verdict"])
    parser.add_argument("target", nargs="?", help="job number (gate-job) or arm (gate-run)")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    study = load_study(args.study)
    if args.action == "gate-job":
        print(*gate_jobs(study)[int(args.target)])
    elif args.action == "gate-run":
        folder = run_gate(study, args.target, args.seed, gate_rows(study["source_camera"]), PREPARED_ROOT)
        print("Run folder:", folder)
    else:
        verdict = gate_verdict(study)
        write_json(runs_directory(study) / "gate" / "verdict.json", verdict)
        print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
