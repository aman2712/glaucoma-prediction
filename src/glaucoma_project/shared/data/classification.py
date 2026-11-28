"""Whole photos for the image-only CNN: dataset, loader and preparing a single new photo."""
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from glaucoma_project import REPO_ROOT
from glaucoma_project.shared.data.crops import load_boxes

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PHOTO_NAMES = {"image_224.png", "image_classification.png"}
SEGMENTATION_PHOTO_NAMES = {"image_segmentation.png"}
STRONG_COLOUR = {"brightness": 0.4, "contrast": 0.4, "saturation": 0.4, "hue": 0.1}  # colour_augment
GAMMA_RANGE = (0.7, 1.4)
GREYSCALE_PROBABILITY = 0.1
PROFILES = ("standard", "strong")


def safe_photo_path(root, relative, allowed_names):
    """Join root and relative, but refuse anything outside root or anything that isn't a photo
    (so a mask can never be loaded by mistake)."""
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Image paths must be relative to the prepared data folder")
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Image path points outside the prepared data folder")
    if path.name not in allowed_names:
        raise ValueError("Expected a prepared photo, not a mask or overlay")
    return path


def image_path(root, relative):
    """Path of a 224 px classification photo."""
    return safe_photo_path(root, relative, PHOTO_NAMES)


def segmentation_photo_path(root, relative):
    """Path of a 512 px segmentation photo."""
    return safe_photo_path(root, relative, SEGMENTATION_PHOTO_NAMES)


def check_images(root, rows):
    """Open every photo and make sure it is a 224 x 224 RGB image."""
    for row in rows.itertuples():
        path = image_path(root, row.classification_image)
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared image: {path}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected a {IMAGE_SIZE}x{IMAGE_SIZE} RGB image: {path}")
            image.load()


class RandomGamma:
    """Raise the image to a random power: makes the mid-tones lighter or darker."""

    def __init__(self, low, high):
        self.low = low
        self.high = high

    def __call__(self, image):
        gamma = float(torch.empty(1).uniform_(self.low, self.high))
        return image.clamp(0, 1) ** gamma


class PerImageNormalise:
    """Give each colour channel of one image mean 0 and spread 1, so a camera's overall brightness
    and contrast cancel out (colour_augment)."""

    def __call__(self, image):
        mean = image.mean(dim=(1, 2), keepdim=True)
        spread = image.std(dim=(1, 2), keepdim=True, unbiased=False)
        return (image - mean) / spread.clamp_min(1e-6)


def colour_steps(profile):
    if profile == "standard":
        return [transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05)]
    if profile == "strong":
        return [transforms.ColorJitter(**STRONG_COLOUR), transforms.RandomGrayscale(GREYSCALE_PROBABILITY)]
    raise ValueError(f"Unknown augmentation profile {profile!r}; choose from {PROFILES}")


def make_transform(augment=False, profile="standard", per_image=False):
    """Colour augmentation (if asked), then to tensor, then normalisation. No flips or rotations."""
    steps = colour_steps(profile) if augment else []
    steps.append(transforms.ToTensor())
    if augment and profile == "strong":
        steps.append(RandomGamma(*GAMMA_RANGE))
    if per_image:
        steps.append(PerImageNormalise())
    else:
        steps.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(steps)


class FundusDataset(Dataset):
    """Items are (image, label, image_id). With measurement_columns the first part is
    (image, measurements) instead."""

    def __init__(self, rows, root, augment=False, measurement_columns=None, boxes=None,
                 profile="standard", per_image=False):
        self.rows = rows.reset_index(drop=True)
        self.root = Path(root)
        self.boxes = boxes
        self.transform = make_transform(augment, profile, per_image)
        self.measurements = None
        if measurement_columns:
            values = self.rows[measurement_columns].to_numpy(float)
            self.measurements = torch.tensor(values, dtype=torch.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = self.transform(self.load_photo(row))
        label = torch.tensor(float(row.binary_label))
        if self.measurements is None:
            return image, label, row.image_id
        return (image, self.measurements[index]), label, row.image_id

    def load_photo(self, row):
        """The 224 px photo, or (with crop boxes, disc_crop) the area around the disc cut from the
        512 px photo and resized to 224 px."""
        if self.boxes is None:
            with Image.open(image_path(self.root, row.classification_image)) as image:
                return image.convert("RGB")
        with Image.open(segmentation_photo_path(self.root, row.segmentation_image)) as image:
            crop = image.convert("RGB").crop(self.boxes[row.image_id])  # parts outside the photo are black
        return crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)


def make_loader(rows, root, config, training=False):
    """Shuffle (with a seeded generator) and augment only while training."""
    boxes = None
    if config.get("crop_boxes"):
        boxes = load_boxes(REPO_ROOT / config["crop_boxes"])
    dataset = FundusDataset(rows, root,
                            augment=training and config["augment"],
                            measurement_columns=config.get("measurement_columns"),
                            boxes=boxes,
                            profile=config.get("augment_profile", "standard"),
                            per_image=config.get("per_image_normalisation", False))
    generator = torch.Generator().manual_seed(config["seed"])
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=training, generator=generator)


def letterbox(path):
    """Pad a new photo to a black square and resize it, the same way data_pipeline/prepare_data.py
    prepares the classification photos."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), 0)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
