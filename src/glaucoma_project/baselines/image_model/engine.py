"""One pass over a loader, for training or for scoring."""
import pandas as pd
import torch
from torch import nn

MAX_GRAD_NORM = 5.0


def set_training_mode(model, head_only=False):
    """Put the model in training mode, but keep every batch-norm layer in eval mode, so the
    pretrained statistics don't drift on our small, unbalanced data. When only the last layer is
    trained, the whole backbone stays in eval mode."""
    if head_only:
        model.eval()
    else:
        model.train()
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()


def get_logits(model, inputs, device):
    """inputs is either the images, or (images, measurements) for the combined model."""
    if isinstance(inputs, (list, tuple)):
        parts = [part.to(device) for part in inputs]
        return model(*parts).reshape(-1)
    return model(inputs.to(device)).reshape(-1)


def run_epoch(model, loader, device, optimizer=None, head_only=False):
    """Go through the loader once. Trains if an optimizer is given.
    Returns the mean loss and a table with every image's logit and probability.

    The loss is not weighted by class. The imbalance is handled by using AUC and by choosing the
    cutoff, so the probabilities reflect how common glaucoma is in the training data.
    """
    training = optimizer is not None
    if training:
        set_training_mode(model, head_only)
    else:
        model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    labels, logit_values, image_ids = [], [], []
    with torch.set_grad_enabled(training):
        for inputs, targets, ids in loader:
            targets = targets.to(device)
            logits = get_logits(model, inputs, device)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("The loss became infinite or NaN")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
            total_loss += loss.item() * len(targets)
            labels.extend(targets.int().tolist())
            logit_values.extend(logits.detach().cpu().double().tolist())
            image_ids.extend(ids)
    if not labels:
        raise ValueError("The loader was empty")

    logit_values = torch.tensor(logit_values, dtype=torch.float64)
    table = pd.DataFrame({"image_id": image_ids, "label": labels,
                          "probability": torch.sigmoid(logit_values).tolist(),
                          "logit": logit_values.tolist()})
    return total_loss / len(labels), table
