"""Crop boxes around the optic disc, one row per image (made by measurements/disc_boxes.py)."""
import pandas as pd

BOX_COLUMNS = ["left", "top", "right", "bottom"]


def load_boxes(path):
    """Return {image_id: (left, top, right, bottom)}."""
    boxes = {}
    for row in pd.read_csv(path).itertuples():
        boxes[row.image_id] = (row.left, row.top, row.right, row.bottom)
    return boxes
