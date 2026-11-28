import numpy as np
import pandas as pd
import pytest
from PIL import Image

from glaucoma_project.shared.data import SegmentationDataset, make_loader
from glaucoma_project.shared.visualization import overlay

SIZE = 32


def train_dataset(root, **kwargs):
    return SegmentationDataset("train", root, splits_dir=root / "splits", **kwargs)


@pytest.fixture
def root(tmp_path):
    """3 tiny train photos with a disc and a smaller cup. The last one has no masks to use."""
    (tmp_path / "splits").mkdir()
    rows = []
    for i in range(3):
        photo = np.full((SIZE, SIZE, 3), 100, np.uint8)
        disc = np.zeros((SIZE, SIZE), np.uint8)
        disc[8:24, 4:20] = 255
        disc[12:20, 8:16] = 255
        cup = np.zeros((SIZE, SIZE), np.uint8)
        cup[12:20, 8:16] = 255
        Image.fromarray(photo).save(tmp_path / f"image_{i}.png")
        Image.fromarray(disc).save(tmp_path / f"disc_{i}.png")
        Image.fromarray(cup).save(tmp_path / f"cup_{i}.png")
        rows.append({"image_id": f"img{i}", "dataset": "chaksu", "camera": "Remidio",
                     "segmentation_eligible": int(i < 2), "segmentation_image": f"image_{i}.png",
                     "disc_mask": f"disc_{i}.png", "cup_mask": f"cup_{i}.png", "split": "train"})
    pd.DataFrame(rows).to_csv(tmp_path / "splits" / "all.csv", index=False)
    return tmp_path


def test_item_shapes_and_values(root):
    item = train_dataset(root)[0]
    assert item["image"].shape == (3, SIZE, SIZE)
    assert 0 <= item["image"].min() <= item["image"].max() <= 1
    assert item["mask"].shape == (2, SIZE, SIZE)
    assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
    assert item["mask"][1].sum() < item["mask"][0].sum()  # the cup is smaller than the disc
    assert item["image_id"] == "img0"


def test_photos_without_masks_are_left_out(root):
    assert len(train_dataset(root)) == 2


def test_an_unknown_split_is_refused(root):
    with pytest.raises(ValueError):
        SegmentationDataset("test", root, splits_dir=root / "splits")


def test_augmentation_keeps_masks_0_or_1_and_the_photo_in_range(root):
    dataset = train_dataset(root, augment=True)
    for _ in range(20):
        item = dataset[0]
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
        assert 0 <= item["image"].min()
        assert item["image"].max() <= 1


def test_the_loader_makes_batches(root):
    batch = next(iter(make_loader("train", batch_size=2, root=root, splits_dir=root / "splits")))
    assert batch["image"].shape == (2, 3, SIZE, SIZE)
    assert batch["mask"].shape == (2, 2, SIZE, SIZE)


def test_overlay_draws_on_the_photo(root):
    item = train_dataset(root)[0]
    drawn = overlay(item["image"], item["mask"])
    assert drawn.shape == (SIZE, SIZE, 3)
    assert (drawn != item["image"].permute(1, 2, 0)).any()
