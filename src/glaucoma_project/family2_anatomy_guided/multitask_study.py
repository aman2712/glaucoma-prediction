"""X6: one network that outlines the disc and cup and classifies glaucoma, compared with P01's
image-only model.

Usage, in order (design in docs/experiment_log.md, "X-series design" and the X6 clarification):
  python -m glaucoma_project.family2_anatomy_guided.multitask_study CONFIG gate-run --seed S
  (gate-job and gate-verdict come from family1_image_classifier.variant_study; the baseline gate scores are copied)
  python -m glaucoma_project.family2_anatomy_guided.multitask_study CONFIG train --seed S
  python -m glaucoma_project.family2_anatomy_guided.multitask_study CONFIG freeze
  python -m glaucoma_project.family2_anatomy_guided.multitask_study CONFIG score --out DIR   both test sets, once
  (analyse also comes from family1_image_classifier.variant_study)

Only photos with both a glaucoma label and expert masks are used for training. Validation and test
photos don't need masks.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.image_model.predict import attach_metadata
from glaucoma_project.baselines.measurements_model.segmentation.model import DiscCupUNet
from glaucoma_project.family1_image_classifier.variant_study import (TEST_PARTITIONS, arm_config, checkpoint_name,
                                                                     checkpoint_path, gate_rows, load_study,
                                                                     manifest_path, runs_directory)
from glaucoma_project.family2_anatomy_guided.multitask import fit_multitask, predict_logits
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.data.segmentation import PhotographDataset, SegmentationDataset
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.freeze import freeze, read_record
from glaucoma_project.shared.runtime import environment_record, pick_device, set_seed


def with_masks(rows):
    """Rows that have expert disc and cup masks (the only ones the joint loss can use)."""
    return rows[pd.to_numeric(rows.segmentation_eligible) == 1]


def make_loaders(train_rows, validation_rows, config, root):
    train = DataLoader(SegmentationDataset(None, root, augment=True, rows=with_masks(train_rows)),
                       batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"])
    validation = DataLoader(PhotographDataset(validation_rows, root), batch_size=config["batch_size"],
                            num_workers=config["num_workers"])
    return train, validation


def train_network(config, train_rows, validation_rows, folder, root, device):
    """Train one network into a new folder and return it with the weights of its best epoch."""
    folder.mkdir(parents=True)
    write_json(folder / "run.json", environment_record(device))
    set_seed(config["seed"])
    model = DiscCupUNet(config["encoder"], config["pretrained"], classify=True).to(device)
    train_loader, validation_loader = make_loaders(train_rows, validation_rows, config, root)
    fit_multitask(model, train_loader, validation_loader, folder, config, device)
    return restore(folder / "best.pt", config, device)


def restore(path, config, device):
    model = DiscCupUNet(config["encoder"], pretrained=False, classify=True)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def score_rows(model, rows, config, root, device):
    """The glaucoma logit and probability of every row, with the row's details, in the same format
    as the image-only models."""
    loader = DataLoader(PhotographDataset(rows, root), batch_size=config["batch_size"], num_workers=config["num_workers"])
    predictions = predict_logits(model, loader, device)
    probability = torch.sigmoid(torch.tensor(predictions.logit.values)).numpy()
    return attach_metadata(predictions.assign(probability=probability), rows)


def run_gate(study, seed, gate, root, device=None):
    """Train the variant on the source camera and save its scores on the other cameras. Never reuses
    a folder. The gate's baseline arm is P01's image-only recipe, whose gate scores already exist."""
    device = device or pick_device()
    config = arm_config(study, "variant", seed)
    folder = runs_directory(study) / "gate" / f"variant_seed{seed}"
    model = train_network(config, gate.train, gate.validation, folder, root, device)
    scores = score_rows(model, gate.shifted, config, root, device)
    scores[["image_id", "label", "logit"]].to_csv(folder / "scores.csv", index=False)
    return folder


def train_seed(study, seed, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR):
    """Train one final network on CHAKSU train; the best epoch is picked on CHAKSU validation."""
    partitions = load_common_split(splits_dir)
    config = arm_config(study, "variant", seed)
    folder = runs_directory(study) / config["run_name"]
    train_network(config, partitions["train"], partitions["validation"], folder, root, device or pick_device())
    return folder


def freeze_study(study):
    """Record the fingerprint of every checkpoint and of the split."""
    files = {checkpoint_name(seed): checkpoint_path(study, seed) for seed in study["seeds"]}
    files["common_split"] = COMMON_SPLIT_DIR / "all.csv"
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Not finished: {missing}")
    return freeze(files, {"study": study}, manifest_path(study))


def score_test_sets(study, out_dir, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR, manifest=None):
    """Score both test sets with every frozen checkpoint: one <run>_<test set>.csv each. Won't run twice."""
    device = device or pick_device()
    record = read_record(manifest or manifest_path(study))
    out_dir.mkdir(parents=True)  # fails if it exists: the test sets are scored only once
    partitions = load_common_split(splits_dir)
    for seed in study["seeds"]:
        config = arm_config(study, "variant", seed)
        model = restore(REPO_ROOT / record["files"][checkpoint_name(seed)]["path"], config, device)
        for partition in TEST_PARTITIONS:
            scores = score_rows(model, partitions[partition], config, root, device).assign(seed=seed)
            scores.to_csv(out_dir / f"{config['run_name']}_{partition}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    parser.add_argument("action", choices=["gate-run", "train", "freeze", "score"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    study = load_study(args.study)
    if args.action == "gate-run":
        gate = gate_rows(load_common_split(), study["source_camera"])
        print("Run folder:", run_gate(study, args.seed, gate, PREPARED_ROOT))
    elif args.action == "train":
        print("Run folder:", train_seed(study, args.seed))
    elif args.action == "freeze":
        print(freeze_study(study)["git_commit"])
    else:
        score_test_sets(study, args.out or runs_directory(study) / "final")


if __name__ == "__main__":
    main()
