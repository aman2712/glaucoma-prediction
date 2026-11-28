"""Scoring: predictions for labelled rows, the cutoff of a run, and scoring one new photo."""
import json

import pandas as pd
import torch

from glaucoma_project.baselines.image_model.engine import run_epoch
from glaucoma_project.baselines.image_model.model import restore_model
from glaucoma_project.shared.data.classification import letterbox, make_loader, make_transform
from glaucoma_project.shared.evaluation.screening import select_threshold

METADATA = ["image_id", "binary_label", "dataset", "camera", "patient_id", "analysis_group",
            "classification_image"]


def attach_metadata(predictions, rows):
    """Join each prediction to its row by image ID, and check the labels still match."""
    if predictions.image_id.duplicated().any() or set(predictions.image_id) != set(rows.image_id):
        raise ValueError("Predictions and rows don't have the same images")
    joined = predictions.merge(rows[METADATA], on="image_id", how="left", validate="one_to_one")
    if (joined.label != joined.binary_label.astype(int)).any():
        raise ValueError("Prediction label alignment failed")
    return joined


def predict_rows(model, rows, root, config, device):
    """A probability for every row, with the row's details attached."""
    _, predictions = run_epoch(model, make_loader(rows, root, config), device)
    return attach_metadata(predictions, rows)


def operating_threshold(run_dir):
    """The cutoff of a run: on its validation predictions, the best specificity that still reaches
    the target sensitivity."""
    # round_trip reads back exactly the numbers that were saved
    predictions = pd.read_csv(run_dir / "validation_predictions.csv", float_precision="round_trip")
    target = json.loads((run_dir / "config.json").read_text())["target_sensitivity"]
    return select_threshold(predictions.label, predictions.probability, target)


def score_photo(run_dir, photo, device):
    """Score one new photo of any size. Not for test photos during development.
    The score ranks risk; it is not a calibrated probability of disease."""
    model, _ = restore_model(run_dir / "best.pt", device)
    image = make_transform()(letterbox(photo)).unsqueeze(0).to(device)
    with torch.inference_mode():
        score = float(torch.sigmoid(model(image).reshape(-1))[0].cpu())
    threshold = operating_threshold(run_dir)
    return {"glaucoma_suspicion_score": score, "flag_at_threshold": score >= threshold,
            "threshold": threshold, "calibrated_clinical_probability": False}
