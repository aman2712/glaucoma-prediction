import torch
from torch import nn
from torch.nn import functional as F


class DiceBCELoss(nn.Module):
    """Binary cross-entropy plus Dice loss. The Dice part is averaged over disc and cup."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        overlap = (prob * target).sum(dim=(2, 3))
        total = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2 * overlap + self.eps) / (total + self.eps)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return bce + (1 - dice).mean()
