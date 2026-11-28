"""Train one experiment of Indira's CNN study (E24 to E29; her IDs E0 to E5) on the development data.

Usage: python -m glaucoma_project.family2_anatomy_guided.anatomy_study --experiment E3 --seed 2440

Each run trains on CHAKSU train, picks its best epoch and its cutoff on CHAKSU validation, and
writes everything to runs/anatomy_cnn/<experiment>_seed<seed>/. No test photo is opened here.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.image_model.plots import plot_diagnostics, plot_errors, plot_learning_curves
from glaucoma_project.baselines.image_model.predict import attach_metadata
from glaucoma_project.baselines.image_model.report import evaluation_tables
from glaucoma_project.family2_anatomy_guided.anatomy_cnn import (DEVELOPMENT_SPLITS, RATIO_NAMES, AnatomyModel,
                                                                 anatomy_targets, combined_loss)
from glaucoma_project.shared.data.classification import IMAGENET_MEAN, IMAGENET_STD, check_images, image_path
from glaucoma_project.shared.data.common_split import load_common_split
from glaucoma_project.shared.evaluation.screening import metric_values, select_threshold
from glaucoma_project.shared.files import write_json
from glaucoma_project.shared.runtime import environment_record, pick_device, set_seed

CONFIG_PATH = REPO_ROOT / "configs" / "anatomy_cnn.yaml"
RUNS_DIR = REPO_ROOT / "runs" / "anatomy_cnn"
STANDARD_JITTER = (0.10, 0.10, 0.05)  # brightness, contrast, saturation
STRONG_JITTER = (0.30, 0.30, 0.15)    # E29
MAX_GRAD_NORM = 5.0
TIE_TOLERANCE = 1e-8


def load_experiment(experiment, seed, path=CONFIG_PATH):
    """The settings of one experiment: base settings, then the experiment's changes."""
    plan = yaml.safe_load(Path(path).read_text())
    entry = plan["experiments"][experiment]
    config = {**plan["base"], **entry["changes"], "seed": seed, "experiment": experiment,
              "name": entry["name"], "hypothesis": entry["hypothesis"]}
    if config["fusion"] and not config["auxiliary"]:
        raise ValueError("Fusion needs the ratio head (auxiliary)")
    if config["partial"] and config["model_name"] != "resnet18":
        raise ValueError("Partial fine-tuning only works with ResNet-18")
    if not 0 < config["warmup_epochs"] < config["epochs"]:
        raise ValueError("Need at least one head-only epoch and one fine-tuning epoch")
    return config


def development_rows(splits_dir=COMMON_SPLIT_DIR):
    parts = load_common_split(splits_dir)
    return {"train": parts["train"], "validation": parts["validation"]}


class PhotoDataset(Dataset):
    """Items are (photo, label, ratio target, has target, image_id). Photos without a target get
    zeros and has_target=False."""

    def __init__(self, rows, root, jitter=None, targets=None):
        self.rows = rows.reset_index(drop=True)
        self.root = Path(root)
        self.targets = targets or {}
        steps = []
        if jitter:
            brightness, contrast, saturation = jitter
            steps.append(transforms.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation))
        steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(image_path(self.root, row.classification_image)) as image:
            photo = self.transform(image.convert("RGB"))
        target = self.targets.get(row.image_id)
        has_target = target is not None
        if not has_target:
            target = np.zeros(len(RATIO_NAMES))
        return (photo, torch.tensor(float(row.binary_label)), torch.tensor(target, dtype=torch.float32),
                torch.tensor(has_target), row.image_id)


def make_loader(rows, root, config, training, targets):
    """A loader over development photos; shuffled (seeded) and colour-jittered only while training."""
    if not set(rows.split) <= DEVELOPMENT_SPLITS:
        raise ValueError("The training run can't load test photos")
    jitter = None
    if training:
        jitter = STRONG_JITTER if config["strong_colour"] else STANDARD_JITTER
    generator = torch.Generator().manual_seed(config["seed"])
    return DataLoader(PhotoDataset(rows, root, jitter, targets), batch_size=config["batch_size"],
                      shuffle=training, num_workers=0, generator=generator)


def run_epoch(model, loader, device, optimizer=None, head_only=False):
    """One pass over the loader; trains if an optimizer is given. Returns (mean losses, one row per photo)."""
    if optimizer is None:
        model.eval()
    else:
        model.set_phase(head_only)
    total = {"loss": 0.0, "bce": 0.0, "ratio_sum": 0.0, "ratio_n": 0, "n": 0}
    records = []
    with torch.set_grad_enabled(optimizer is not None):
        for photos, labels, targets, has_target, ids in loader:
            photos, labels = photos.to(device), labels.to(device)
            targets, has_target = targets.to(device), has_target.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits, ratios = model(photos)
            loss, bce, ratio_loss = combined_loss(logits, ratios, labels, targets, has_target,
                                                  model.config["anatomy_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError("The training loss became infinite or NaN")
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

            size = len(labels)
            total["loss"] += loss.item() * size
            total["bce"] += bce.item() * size
            total["n"] += size
            if ratios is not None:
                total["ratio_sum"] += ratio_loss.item() * has_target.sum().item()
                total["ratio_n"] += has_target.sum().item()
            for i, image_id in enumerate(ids):
                record = {"image_id": image_id, "label": int(labels[i].item()),
                          "probability": float(logits[i].sigmoid().item())}
                if ratios is not None:
                    for j, name in enumerate(RATIO_NAMES):
                        record[name] = float(ratios[i, j].item())
                records.append(record)

    losses = {"loss": total["loss"] / total["n"], "bce": total["bce"] / total["n"], "anatomy_smooth_l1": None}
    if total["ratio_n"]:
        losses["anatomy_smooth_l1"] = total["ratio_sum"] / total["ratio_n"]
    return losses, pd.DataFrame(records)


def make_optimizer(model, config, head_only):
    """AdamW on the heads, plus the unfrozen part of the backbone at a smaller learning rate."""
    model.set_phase(head_only)
    groups = [{"params": model.head_parameters(), "lr": config["head_lr"]}]
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": config["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def is_better(auroc, bce, best_auroc, best_bce):
    """Higher validation AUC wins; if tied, lower validation loss wins."""
    if auroc > best_auroc + TIE_TOLERANCE:
        return True
    return abs(auroc - best_auroc) <= TIE_TOLERANCE and bce < best_bce


def save_checkpoint(model, config, epoch, path):
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.save({"model_state": state, "config": config, "weights": model.weights_id, "best_epoch": epoch}, path)


def fit(model, config, train_loader, val_loader, out, device):
    """Train with early stopping and keep best.pt. Returns the history of every epoch."""
    best_auroc, best_bce = -float("inf"), float("inf")
    waited = 0
    history = []
    optimizer = None
    for index in range(config["epochs"]):
        head_only = index < config["warmup_epochs"]
        if index == 0 or index == config["warmup_epochs"]:
            optimizer = make_optimizer(model, config, head_only)
        started = time.monotonic()
        train_losses, _ = run_epoch(model, train_loader, device, optimizer, head_only)
        val_losses, predictions = run_epoch(model, val_loader, device)
        metrics = metric_values(predictions.label, predictions.probability, 0.5)
        history.append({"epoch": index + 1, "phase": "head" if head_only else "fine_tune",
                        "train_bce": train_losses["bce"], "validation_bce": val_losses["bce"],
                        "train_loss": train_losses["loss"], "validation_loss": val_losses["loss"],
                        "train_anatomy_loss": train_losses["anatomy_smooth_l1"],
                        "validation_anatomy_loss": val_losses["anatomy_smooth_l1"],
                        "validation_auroc": metrics["auroc"],
                        "validation_average_precision": metrics["average_precision"],
                        "seconds": time.monotonic() - started})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(history[-1], flush=True)
        if head_only:
            continue

        if is_better(metrics["auroc"], val_losses["bce"], best_auroc, best_bce):
            best_auroc, best_bce = metrics["auroc"], val_losses["bce"]
            waited = 0
            save_checkpoint(model, config, index + 1, out / "best.pt")
        else:
            waited += 1
            if waited >= config["patience"]:
                break
    return pd.DataFrame(history)


def ratio_errors(predictions, targets):
    """Mean absolute error of each predicted ratio, on the validation photos that have expert masks."""
    scored = predictions[predictions.image_id.isin(targets)]
    errors = {"n": len(scored)}
    for j, name in enumerate(RATIO_NAMES):
        errors[name] = float(np.mean([abs(getattr(row, name) - targets[row.image_id][j]) for row in scored.itertuples()]))
    return errors


def train_experiment(config, parts, root, out, device, pretrained=True):
    """Train one run into the new folder out and report on validation. Returns the summary."""
    out = Path(out)
    out.mkdir(parents=True)  # fails if the run already exists
    set_seed(config["seed"], deterministic=True)
    write_json(out / "config.json", config)
    write_json(out / "run.json", environment_record(device))
    for split in ["train", "validation"]:
        check_images(root, parts[split])

    targets = {"train": {}, "validation": {}}
    if config["auxiliary"]:
        for split in ["train", "validation"]:
            targets[split] = anatomy_targets(parts[split], root)
            table = pd.DataFrame([{"image_id": image_id, **dict(zip(RATIO_NAMES, ratios))}
                                  for image_id, ratios in targets[split].items()])
            table.to_csv(out / f"{split}_anatomy_targets.csv", index=False)

    model = AnatomyModel(config, pretrained).to(device)
    train_loader = make_loader(parts["train"], root, config, True, targets["train"])
    val_loader = make_loader(parts["validation"], root, config, False, targets["validation"])
    history = fit(model, config, train_loader, val_loader, out, device)

    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    _, predictions = run_epoch(model, val_loader, device)
    predictions = attach_metadata(predictions, parts["validation"])
    threshold = select_threshold(predictions.label, predictions.probability, config["target_sensitivity"])
    predictions.to_csv(out / "validation_predictions.csv", index=False)
    overall, cameras = evaluation_tables(predictions, threshold)
    overall.to_csv(out / "validation_metrics.csv", index=False)
    cameras.to_csv(out / "validation_camera_metrics.csv", index=False)
    if config["auxiliary"]:
        write_json(out / "validation_anatomy_mae.json", ratio_errors(predictions, targets["validation"]))
    plot_diagnostics(predictions, threshold, "Development validation", out / "validation_curves.png")
    plot_errors(predictions, root, threshold, out / "validation_errors.png")
    plot_learning_curves(history, out / "learning_curves.png")

    summary = {"config": config, "pretrained": pretrained, "best_epoch": checkpoint["best_epoch"],
               "threshold": threshold,
               "metrics": metric_values(predictions.label, predictions.probability, threshold)}
    write_json(out / "summary.json", summary)
    return summary


def main():
    plan = yaml.safe_load(CONFIG_PATH.read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, choices=list(plan["experiments"]))
    parser.add_argument("--seed", type=int, default=2440)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args()
    config = load_experiment(args.experiment, args.seed)
    out = args.runs_dir / f"{args.experiment}_seed{args.seed}"
    summary = train_experiment(config, development_rows(), PREPARED_ROOT, out, pick_device())
    print("Run folder:", out)
    print(summary["metrics"])


if __name__ == "__main__":
    main()
