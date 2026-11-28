"""Cross-fitted image scores (score_blend): every development photo is scored by networks that never saw it.

The development photos are split into folds that keep patient groups together. A network is
trained on all folds but one and scores the fold it didn't see. A network scoring its own training
photos gives scores that are too good; these held-out scores are honest.
"""
import pandas as pd
import torch

from glaucoma_project.baselines.image_model.model import restore_model
from glaucoma_project.baselines.image_model.predict import predict_rows
from glaucoma_project.baselines.image_model.train import train_for_epochs
from glaucoma_project.baselines.measurements_model.classification.baseline import grouped_folds


def fold_assignments(development, n_folds, seed):
    """The fold number (0 to n_folds - 1) of every development photo. Photos of one group share a
    fold, and every fold has both classes."""
    folds = pd.Series(-1, index=development.index)
    for fold, (_, held_out) in enumerate(grouped_folds(development, n_folds, seed)):
        folds.iloc[held_out] = fold
    return folds


def training_rows(development, folds, held_out_fold):
    return development[folds != held_out_fold]


def held_out_rows(development, folds, held_out_fold):
    return development[folds == held_out_fold]


def save_checkpoint(model, config, path):
    """Save the weights in the format restore_model reads."""
    state = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    torch.save({"model_state": state, "config": dict(config)}, path)


def checkpoint_path(directory, fold):
    return directory / f"fold{fold}.pt"


def train_fold_models(development, folds, config, root, directory, device, epochs, trainer=train_for_epochs):
    """Train one network per fold on the other folds' photos, and save each one."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for fold in sorted(folds.unique()):
        model = trainer(training_rows(development, folds, fold), root, config, device, epochs)
        path = checkpoint_path(directory, fold)
        save_checkpoint(model, config, path)
        paths.append(path)
    return paths


def held_out_logits(development, folds, checkpoints, config, root, device):
    """The logit of every development photo, from the network that didn't train on it."""
    scored = []
    for fold, path in zip(sorted(folds.unique()), checkpoints):
        model, _ = restore_model(path, device)
        rows = held_out_rows(development, folds, fold)
        predictions = predict_rows(model, rows, root, config, device)
        scored.append(predictions[["image_id", "label", "analysis_group", "logit"]])
    return pd.concat(scored, ignore_index=True)
