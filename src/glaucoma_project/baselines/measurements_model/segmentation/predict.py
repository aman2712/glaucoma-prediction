from pathlib import Path

import torch
from torch.utils.data import DataLoader

from glaucoma_project.baselines.measurements_model.segmentation.model import DiscCupUNet


def load_model(run_dir, encoder="resnet34", device=None):
    """Load best.pt from a training run, ready to predict."""
    model = DiscCupUNet(encoder, pretrained=False)
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return model.to(device or "cpu").eval()


@torch.no_grad()
def predict_masks(model, images):
    """0/1 masks (N, 2, H, W) for disc and cup, returned on the CPU."""
    device = next(model.parameters()).device
    probabilities = torch.sigmoid(model(images.to(device)))
    return (probabilities > 0.5).cpu()


def predict_dataset(model, dataset, batch_size=8):
    """Masks for every photo of a dataset, in the dataset's order."""
    masks = []
    for batch in DataLoader(dataset, batch_size=batch_size):
        masks.append(predict_masks(model, batch["image"]))
    return torch.cat(masks)
