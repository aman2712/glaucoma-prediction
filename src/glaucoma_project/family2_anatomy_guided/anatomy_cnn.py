"""The CNN of Indira's study: a photo classifier that can also learn the three
cup-to-disc ratios (ratio_head), and feed its predicted ratios to the classifier (ratio_fusion, strong_colour).

The expert ratios are only training targets. At prediction time the model sees the photo alone.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models

RATIO_NAMES = ["vertical_cdr", "horizontal_cdr", "area_cdr"]
DEVELOPMENT_SPLITS = {"train", "validation"}
MASK_MODES = ("1", "L", "I", "I;16")
MASK_VALUES = {0, 1, 255, 65535}
UNTRAINED = "NONE_SYNTHETIC_ONLY"  # marks a model without pretrained weights; only used in tests


def ratios_from_masks(disc, cup):
    """[vertical, horizontal, area] cup-to-disc ratio of one pair of masks."""
    disc = np.asarray(disc) > 0
    cup = np.asarray(cup) > 0
    if disc.ndim != 2 or disc.shape != cup.shape:
        raise ValueError("Disc and cup masks must have the same 2-D shape")
    if not disc.any() or not cup.any() or (cup & ~disc).any():
        raise ValueError("Empty mask, or a cup outside the disc")
    disc_rows, disc_cols = np.where(disc)
    cup_rows, cup_cols = np.where(cup)
    vertical = (cup_rows.max() - cup_rows.min() + 1) / (disc_rows.max() - disc_rows.min() + 1)
    horizontal = (cup_cols.max() - cup_cols.min() + 1) / (disc_cols.max() - disc_cols.min() + 1)
    area = cup.sum() / disc.sum()
    return np.asarray([vertical, horizontal, area], dtype=np.float32)


def mask_path(root, relative):
    """root/relative, refusing a path that is empty, absolute or outside root."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not relative or Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("A mask path must be relative and inside the data folder")
    return path


def read_mask(path):
    with Image.open(path) as mask:
        if mask.mode not in MASK_MODES:
            raise ValueError(f"Expected a one-channel mask: {path}")
        array = np.asarray(mask)
    if array.ndim != 2 or not set(np.unique(array)) <= MASK_VALUES:
        raise ValueError(f"Mask is not 0/1: {path}")
    return array


def anatomy_targets(rows, root):
    """{image_id: expert ratios} for the development photos that have masks. Photos without
    masks get no target (not a ratio of zero)."""
    if not set(rows.split) <= DEVELOPMENT_SPLITS:
        raise ValueError("Ratio targets come from development photos only")
    targets = {}
    for row in rows.sort_values("image_id").itertuples():
        if str(row.segmentation_eligible) != "1":
            continue
        disc = read_mask(mask_path(root, row.disc_mask))
        cup = read_mask(mask_path(root, row.cup_mask))
        targets[row.image_id] = ratios_from_masks(disc, cup)
    if not targets:
        raise ValueError("No development masks found")
    return targets


def build_backbone(model_name, pretrained):
    """(backbone without its last layer, feature width, weights name)."""
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights if pretrained else None)
        width = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        backbone = models.efficientnet_b0(weights=weights if pretrained else None)
        width = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Identity()
    else:
        raise ValueError(f"Unknown architecture {model_name!r}")
    return backbone, width, str(weights) if pretrained else UNTRAINED


def seeded_layer(seed, n_inputs, n_outputs):
    """A linear layer whose starting weights depend only on seed, so paired experiments
    (resnet_reference/ratio_head for the classifier, ratio_head/ratio_fusion for the ratio head) start from the same weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Linear(n_inputs, n_outputs)


class AnatomyModel(nn.Module):
    """Returns (glaucoma logit, predicted ratios or None)."""

    def __init__(self, config, pretrained=True):
        super().__init__()
        self.config = dict(config)
        self.backbone, width, self.weights_id = build_backbone(config["model_name"], pretrained)
        n_inputs = width + (len(RATIO_NAMES) if config["fusion"] else 0)
        self.classifier = seeded_layer(config["seed"] + 101, n_inputs, 1)
        ratio_head = seeded_layer(config["seed"] + 102, width, len(RATIO_NAMES))
        self.anatomy = ratio_head if config["auxiliary"] else None

    def forward(self, image):
        features = self.backbone(image)
        ratios = None
        if self.anatomy is not None:
            ratios = torch.sigmoid(self.anatomy(features))
        if self.config["fusion"]:
            features = torch.cat([features, ratios], dim=1)
        return self.classifier(features).flatten(), ratios

    def head_parameters(self):
        heads = list(self.classifier.parameters())
        if self.anatomy is not None:
            heads += list(self.anatomy.parameters())
        return heads

    def set_phase(self, head_only):
        """Head-only phase: freeze the backbone. Fine-tuning: unfreeze it (only layer4 for last_block).
        Batch-norm layers always keep their pretrained statistics."""
        for name, parameter in self.backbone.named_parameters():
            trainable = not head_only and (not self.config["partial"] or name.startswith("layer4."))
            parameter.requires_grad_(trainable)
        self.train()
        if head_only:
            self.backbone.eval()
        for layer in self.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()


def combined_loss(logits, ratios, labels, targets, has_target, anatomy_weight):
    """(total, glaucoma BCE, ratio loss). Only photos with expert masks add to the ratio loss."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    if ratios is not None and has_target.any():
        ratio_loss = nn.functional.smooth_l1_loss(ratios[has_target], targets[has_target])
    else:
        ratio_loss = bce.new_zeros(())
    return bce + anatomy_weight * ratio_loss, bce, ratio_loss
