"""Batch-norm adaptation: re-estimate the batch-norm statistics on unlabelled photos from a new
camera or hospital."""
import copy

import torch
from torch import nn


@torch.no_grad()
def adapt_batchnorm(model, loader, device):
    """Return a copy of the model whose batch-norm statistics are the average over one pass of the
    loader. The weights stay the same, only batch["image"] is read, and the original model is not changed."""
    adapted = copy.deepcopy(model).to(device).eval()
    for layer in adapted.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.reset_running_stats()
            layer.momentum = None  # plain average over all batches instead of a moving average
            layer.train()
    seen = 0
    for batch in loader:
        adapted(batch["image"].to(device))
        seen += len(batch["image"])
    if seen == 0:
        raise ValueError("Can't adapt batch norm: the loader gave no images")
    return adapted.eval()
