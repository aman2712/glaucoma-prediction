import numpy as np
import pytest
from PIL import Image

from glaucoma_project.shared.data.classification import (IMAGENET_MEAN, IMAGENET_STD, FundusDataset, check_images,
                                                         image_path, letterbox, make_loader)
from glaucoma_project.shared.data.effective_splits import effective_split


def train_rows(table):
    return effective_split(table)[1]["train"]


def test_an_item_is_the_imagenet_normalised_photo(export):
    root, table = export
    rows = train_rows(table)
    check_images(root, rows)
    tensor, label, image_id = FundusDataset(rows, root)[0]

    with Image.open(root / rows.iloc[0].classification_image) as image:
        rgb = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    np.testing.assert_allclose(tensor.numpy(), (rgb - mean) / std, atol=1e-6)
    assert tensor.shape == (3, 224, 224)
    assert float(label) == 0
    assert image_id == rows.iloc[0].image_id


@pytest.mark.parametrize("relative", ["../outside/image_224.png", "prepared/x/overlay_review.png", "/tmp/image_224.png"])
def test_only_prepared_photos_inside_the_data_folder_are_allowed(export, relative):
    with pytest.raises(ValueError):
        image_path(export[0], relative)


def test_check_images_rejects_the_wrong_size(export):
    root, table = export
    rows = train_rows(table)
    Image.new("RGB", (100, 100)).save(root / rows.iloc[0].classification_image)
    with pytest.raises(ValueError, match="224x224"):
        check_images(root, rows)


def test_training_loader_shuffles_the_same_way_each_time_and_validation_does_not_shuffle(export):
    root, table = export
    rows = train_rows(table)
    config = {"seed": 1, "batch_size": 4, "augment": False}

    def order(training):
        return [i for _, _, ids in make_loader(rows, root, config, training=training) for i in ids]

    assert order(True) == order(True)
    assert order(True) != rows.image_id.tolist()
    assert order(False) == rows.image_id.tolist()


def test_letterbox_pads_with_black_and_centres_the_photo(tmp_path):
    Image.new("RGB", (80, 40), (200, 100, 50)).save(tmp_path / "photo.png")
    image = letterbox(tmp_path / "photo.png")
    assert image.size == (224, 224)
    assert image.getpixel((112, 0)) == (0, 0, 0)          # top edge is padding
    assert image.getpixel((112, 112)) == (200, 100, 50)   # centre is the photo
