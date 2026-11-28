"""Copy every quality-review overlay into one folder, so they can be flipped through in Finder.

    python scripts/review/make_quality_review_folder.py --out runs/prep --dest ~/Desktop/quality_review

Then fill in reviewer, status and comment in quality_review.csv (or use fill_quality_review.py).
"""
import argparse
import shutil
from pathlib import Path

from review_rows import has_overlay, is_flagged, read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="the pipeline's output folder")
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()

    rows = read_rows(args.out / "quality_review.csv")
    to_review = [row for row in rows if has_overlay(row)]
    args.dest.mkdir(parents=True, exist_ok=True)
    for row in to_review:
        kind = "FLAGGED" if is_flagged(row) else "sample"
        name = f"{kind}_{row['dataset']}_{row['camera']}_{row['image_id']}.png"
        shutil.copy(args.out / row["overlay"], args.dest / name)
    flagged = sum(is_flagged(row) for row in to_review)
    print(f"Copied {len(to_review)} of {len(rows)} overlays to {args.dest}: {flagged} flagged, "
          "the rest are a sample of normal ones.")


if __name__ == "__main__":
    main()
