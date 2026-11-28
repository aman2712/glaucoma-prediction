"""Cup-to-disc ratios from disc and cup masks. Sizes are in pixels."""
import numpy as np
from scipy import ndimage


def largest_component(mask):
    """Keep only the biggest connected blob, so small stray specks don't count."""
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return labels == (np.argmax(sizes) + 1)


def height_and_width(mask):
    """Height and width of the box around a mask (0, 0 if the mask is empty)."""
    rows = np.flatnonzero(np.any(mask, axis=1))
    cols = np.flatnonzero(np.any(mask, axis=0))
    if len(rows) == 0:
        return 0, 0
    return int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1)


def divide(top, bottom):
    if bottom > 0:
        return top / bottom
    return float("nan")


def measure(disc, cup):
    """The three ratios and the two areas.

    vcdr: cup height / disc height
    hcdr: cup width / disc width
    area_cdr: cup area / disc area
    The ratios are NaN when no disc was found.
    """
    disc = largest_component(disc > 0)
    cup = largest_component(cup > 0)
    disc_height, disc_width = height_and_width(disc)
    cup_height, cup_width = height_and_width(cup)
    return {
        "vcdr": divide(cup_height, disc_height),
        "hcdr": divide(cup_width, disc_width),
        "area_cdr": divide(cup.sum(), disc.sum()),
        "disc_area": int(disc.sum()),
        "cup_area": int(cup.sum()),
    }
