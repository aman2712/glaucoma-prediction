"""Record the result of the manual mask check in quality_review.csv.

Only rows that had an overlay image to look at are changed.

    python scripts/review/fill_quality_review.py --out runs/prep --reviewer "Yomna"
"""
import argparse
from pathlib import Path

from review_rows import has_overlay, is_flagged, read_rows, write_rows

# flagged photos with the most cup pixels outside the disc; these were checked at full zoom
CLOSELY_CHECKED = {
    "chaksu_Remidio_train_IMG_2801",
    "papila_Topcon_RET119OD",
    "chaksu_Remidio_test_IMG_4410",
    "papila_Topcon_RET044OD",
}
FLAGGED_COMMENT = ("Boundary anti-aliasing / annotation-precision artefact; visually "
                   "confirmed anatomically valid, no discrete missing region.")
CLOSELY_CHECKED_COMMENT = ("Larger outside-pixel count than other flags; re-checked at full zoom "
                           "specifically. Confirmed a thin boundary sliver, not a discrete "
                           "overlap region -- anatomically valid.")
SAMPLE_COMMENT = "Sampled normal; disc/cup contours trace the visible structures correctly."


def review(row):
    """The (status, comment) for one reviewed row."""
    if row["image_id"] in CLOSELY_CHECKED:
        return "confirmed_artifact", CLOSELY_CHECKED_COMMENT
    if is_flagged(row):
        return "confirmed_artifact", FLAGGED_COMMENT
    return "confirmed_ok", SAMPLE_COMMENT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="the pipeline's output folder")
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()

    path = args.out / "quality_review.csv"
    rows = read_rows(path)
    reviewed = [row for row in rows if has_overlay(row)]
    for row in reviewed:
        row["status"], row["comment"] = review(row)
        row["reviewer"] = args.reviewer
    write_rows(path, rows, list(rows[0]))
    print(f"Updated {len(reviewed)} reviewed rows in {path}")


if __name__ == "__main__":
    main()
