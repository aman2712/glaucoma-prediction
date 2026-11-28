import numpy as np
import pandas as pd
import pytest

from glaucoma_project.baselines.measurements_model.measurements.disc_boxes import crop_box
from glaucoma_project.shared.data.crops import load_boxes

SIZE = 512
WHOLE_IMAGE = (0, 0, SIZE, SIZE)


def disc_at(top, left, height, width):
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[top:top + height, left:left + width] = 1
    return mask


def test_the_box_is_a_square_around_the_disc_three_times_its_longer_side():
    # disc centre (row 220, column 130), longer side 60, so the half-side is 90
    assert crop_box(disc_at(200, 100, 40, 60), factor=3.0) == (130 - 90, 220 - 90, 130 + 90, 220 + 90)


def test_a_speck_away_from_the_disc_does_not_move_the_box():
    mask = disc_at(200, 100, 40, 60)
    mask[5, 5] = 1
    assert crop_box(mask, factor=3.0) == crop_box(disc_at(200, 100, 40, 60), factor=3.0)


def test_no_disc_gives_the_whole_image():
    assert crop_box(np.zeros((SIZE, SIZE), dtype=np.uint8), factor=3.0) == WHOLE_IMAGE


def test_a_tiny_blob_counts_as_no_disc():
    assert crop_box(disc_at(200, 100, 8, 9), factor=3.0) == WHOLE_IMAGE


def test_boxes_are_read_by_image_id(tmp_path):
    path = tmp_path / "boxes.csv"
    pd.DataFrame({"image_id": ["a"], "left": [1], "top": [2], "right": [30], "bottom": [40]}).to_csv(path, index=False)
    assert load_boxes(path) == {"a": (1, 2, 30, 40)}


def test_a_missing_boxes_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_boxes(tmp_path / "absent.csv")
