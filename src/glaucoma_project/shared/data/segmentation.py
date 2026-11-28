"""Photos with disc and cup masks, for the U-Net. The split comes from splits/all.csv and the
pictures from the prepared data folder."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT

SPLITS = ("train", "validation", "in_domain_test", "external_test")
PROFILES = ("standard", "robust")
SCALE_RANGE = (0.6, 1.6)  # zoom range of the robust augmentation (robust_segmentation)


def read_image(path, mode):
    """Load a PNG as a float tensor (channels, height, width) with values from 0 to 1."""
    array = np.asarray(Image.open(path).convert(mode), dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[..., None]  # a grey mask has no channel axis yet
    return torch.from_numpy(array).permute(2, 0, 1)


def get_label(row):
    if "binary_label" in row:
        return float(row["binary_label"])
    return float("nan")


def segmentation_rows(split, splits_dir=COMMON_SPLIT_DIR):
    """The rows of one split that have expert masks."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    table = pd.read_csv(Path(splits_dir) / "all.csv")
    keep = (table["split"] == split) & (table["segmentation_eligible"] == 1)
    return table[keep].reset_index(drop=True)


def window(old, new, place):
    """Along one axis, which part of the zoomed picture is copied to which part of the canvas."""
    offset = int(place * abs(new - old))
    if new >= old:
        return slice(offset, offset + old), slice(0, old)
    return slice(0, new), slice(offset, offset + new)


def rescale(image, mask, factor, position):
    """Zoom image and mask together by factor and give them back at the original size.

    Zooming in cuts a window out of the bigger picture. Zooming out puts the smaller picture on a
    black canvas. position = (row, column), each from 0 to 1, says where.
    """
    height, width = image.shape[-2:]
    size = (max(1, round(height * factor)), max(1, round(width * factor)))
    zoomed = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
    zoomed_mask = (F.interpolate(mask[None], size=size, mode="nearest")[0] > 0.5).float()

    rows_from, rows_to = window(height, size[0], position[0])
    cols_from, cols_to = window(width, size[1], position[1])
    canvas = torch.zeros_like(image)
    canvas_mask = torch.zeros_like(mask)
    canvas[..., rows_to, cols_to] = zoomed[..., rows_from, cols_from]
    canvas_mask[..., rows_to, cols_to] = zoomed_mask[..., rows_from, cols_from]
    return canvas, canvas_mask


class SegmentationDataset(Dataset):
    """Each item is a dict:
      image:    (3, H, W), values 0 to 1
      mask:     (2, H, W), channel 0 is the disc and channel 1 the cup
      label:    1.0 glaucoma, 0.0 healthy, NaN if unknown
      image_id: text

    With augment=True the standard profile flips and changes brightness and contrast. The robust
    profile (robust_segmentation) also zooms and changes the colours more. rows= replaces the rows of the split.
    """

    def __init__(self, split, root=PREPARED_ROOT, augment=False, splits_dir=COMMON_SPLIT_DIR,
                 profile="standard", rows=None):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
        if rows is None:
            rows = segmentation_rows(split, splits_dir)
        self.table = rows.reset_index(drop=True)
        self.root = Path(root)
        self.augment = augment
        self.profile = profile

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        image = read_image(self.root / row["segmentation_image"], "RGB")
        disc = read_image(self.root / row["disc_mask"], "L")
        cup = read_image(self.root / row["cup_mask"], "L")
        mask = (torch.cat([disc, cup]) > 0.5).float()
        if self.augment and self.profile == "robust":
            image, mask = self._augment_robust(image, mask)
        elif self.augment:
            image, mask = self._augment(image, mask)
        return {"image": image, "mask": mask, "label": get_label(row), "image_id": row["image_id"]}

    @staticmethod
    def _augment(image, mask):
        if torch.rand(1) < 0.5:
            image, mask = image.flip(-1), mask.flip(-1)
        contrast = 1 + 0.4 * (torch.rand(1) - 0.5)
        brightness = 0.2 * (torch.rand(1) - 0.5)
        return (image * contrast + brightness).clamp(0, 1), mask

    @staticmethod
    def _augment_robust(image, mask):
        """Flip and zoom image and mask together, then change the colours of the image only.
        The random draws happen in this order; changing it would change the training."""
        if torch.rand(1) < 0.5:
            image, mask = image.flip(-1), mask.flip(-1)
        factor = float(torch.empty(1).uniform_(*SCALE_RANGE))
        position = tuple(torch.rand(2).tolist())
        image, mask = rescale(image, mask, factor, position)
        contrast = torch.empty(1).uniform_(0.6, 1.4)
        brightness = torch.empty(1).uniform_(-0.2, 0.2)
        gain = torch.empty(3, 1, 1).uniform_(0.85, 1.15)  # one gain per colour channel
        image = ((image * contrast + brightness) * gain).clamp(0, 1)
        gamma = float(torch.empty(1).uniform_(0.7, 1.4))
        return image ** gamma, mask


def make_loader(split, batch_size=8, root=PREPARED_ROOT, num_workers=0, training=None,
                splits_dir=COMMON_SPLIT_DIR, profile="standard", rows=None):
    """Shuffle and augment only while training (by default: only the train split)."""
    if training is None:
        training = split == "train"
    dataset = SegmentationDataset(split, root, augment=training, splits_dir=splits_dir, profile=profile, rows=rows)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=num_workers)


class PhotographDataset(Dataset):
    """Photos without masks, for scoring and for batch-norm adaptation. Items: image, label, image_id."""

    def __init__(self, rows, root=PREPARED_ROOT):
        self.table = rows.reset_index(drop=True)
        self.root = Path(root)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        image = read_image(self.root / row["segmentation_image"], "RGB")
        return {"image": image, "label": get_label(row), "image_id": row["image_id"]}
