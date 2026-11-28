"""Train the image-only CNN: a few epochs training only the last layer, then the whole network."""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from glaucoma_project.baselines.image_model.engine import run_epoch
from glaucoma_project.baselines.image_model.model import build_model, head_parameters, restore_model
from glaucoma_project.shared.data.classification import make_loader
from glaucoma_project.shared.runtime import set_seed

TIE_TOLERANCE = 1e-8


def make_optimizer(model, head_only, config):
    """AdamW on the last layer. Once the backbone is unfrozen it is added with a smaller learning rate."""
    head = head_parameters(model)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    for parameter in backbone:
        parameter.requires_grad_(not head_only)
    groups = [{"params": head, "lr": config["head_lr"]}]
    if not head_only:
        groups.append({"params": backbone, "lr": config["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def is_better(auroc, loss, best):
    """Higher validation AUC wins. If the AUC is tied, the lower validation loss wins."""
    best_auroc, best_loss = best
    if auroc > best_auroc + TIE_TOLERANCE:
        return True
    return abs(auroc - best_auroc) <= TIE_TOLERANCE and loss < best_loss


def train_for_epochs(train_rows, root, config, device, epochs):
    """Train for exactly this many epochs and return the last model.

    No validation, early stopping or checkpoint choice, so only train_rows are ever looked at.
    The cross-fitting in score_blend needs exactly this.
    """
    if epochs <= config["warmup_epochs"]:
        raise ValueError("epochs must be more than warmup_epochs so the backbone gets trained")
    set_seed(config["seed"], deterministic=True)
    model, _ = build_model(config["model_name"], config["pretrained"],
                           n_measurements=len(config.get("measurement_columns", [])))
    model.to(device)
    loader = make_loader(train_rows, root, config, training=True)
    for epoch in range(1, epochs + 1):
        head_only = epoch <= config["warmup_epochs"]
        if epoch == 1 or epoch == config["warmup_epochs"] + 1:
            optimizer = make_optimizer(model, head_only, config)
        run_epoch(model, loader, device, optimizer, head_only)
    return model


def fit(train_rows, val_rows, root, run_dir, config, device, measurement_scaler=None):
    """Train and return (best model, its checkpoint, history of every epoch).

    The best epoch is picked by validation AUC, only among the epochs that train the whole network.
    history.csv is written after each epoch and best.pt whenever there is a new best. Training stops
    after `patience` epochs without improvement. For a model with measurements, the rows must
    already hold the scaled measurements, and measurement_scaler is saved in the checkpoint.
    """
    if (run_dir / "best.pt").exists():
        raise FileExistsError("A checkpoint already exists; use a new run folder")
    if config["epochs"] <= config["warmup_epochs"]:
        raise ValueError("epochs must be more than warmup_epochs so the backbone gets trained")
    set_seed(config["seed"], deterministic=True)
    model, weights = build_model(config["model_name"], config["pretrained"],
                                 n_measurements=len(config.get("measurement_columns", [])))
    model.to(device)
    train_loader = make_loader(train_rows, root, config, training=True)
    val_loader = make_loader(val_rows, root, config)

    best = (-np.inf, np.inf)  # (AUC, loss)
    bad_epochs = 0
    history = []
    for epoch in range(1, config["epochs"] + 1):
        head_only = epoch <= config["warmup_epochs"]
        if epoch == 1 or epoch == config["warmup_epochs"] + 1:
            optimizer = make_optimizer(model, head_only, config)
            bad_epochs = 0
        started = time.monotonic()
        train_loss, _ = run_epoch(model, train_loader, device, optimizer, head_only)
        val_loss, predictions = run_epoch(model, val_loader, device)
        auroc = float(roc_auc_score(predictions.label, predictions.probability))
        history.append({"epoch": epoch, "phase": "head" if head_only else "fine_tune",
                        "train_bce": train_loss, "validation_bce": val_loss, "validation_auroc": auroc,
                        "validation_average_precision": float(average_precision_score(predictions.label,
                                                                                      predictions.probability)),
                        "seconds": time.monotonic() - started})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(history[-1], flush=True)
        if head_only:
            continue

        if is_better(auroc, val_loss, best):
            best = (auroc, val_loss)
            bad_epochs = 0
            state = {name: value.cpu() for name, value in model.state_dict().items()}
            torch.save({"model_state": state, "config": dict(config), "weights": weights, "best_epoch": epoch,
                        "measurement_scaler": measurement_scaler,
                        "validation_auroc": auroc, "validation_bce": val_loss}, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= config["patience"]:
                print("Early stopping: validation AUC stopped improving", flush=True)
                break

    model, checkpoint = restore_model(run_dir / "best.pt", device)
    return model, checkpoint, pd.DataFrame(history)
