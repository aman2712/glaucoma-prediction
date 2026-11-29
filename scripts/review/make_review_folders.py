"""Copy each possible near-duplicate pair into its own folder, so they can be compared in Finder.

    python scripts/review/make_review_folders.py --out runs/prep --dest ~/Desktop/duplicate_review
"""
import argparse
import shutil
from pathlib import Path

from review_rows import read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="the pipeline's output folder")
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()

    photos = {row["image_id"]: row["classification_image"] for row in read_rows(args.out / "prepared_manifest.csv")}
    pairs = read_rows(args.out / "near_duplicate_review.csv")
    args.dest.mkdir(parents=True, exist_ok=True)
    for number, pair in enumerate(pairs, 1):
        a, b = pair["image_id_a"], pair["image_id_b"]
        folder = args.dest / f"pair_{number:02d}_distance_{pair['dhash_distance']}"
        folder.mkdir(exist_ok=True)
        shutil.copy(args.out / photos[a], folder / f"A_{a}.png")
        shutil.copy(args.out / photos[b], folder / f"B_{b}.png")
    print(f"Wrote {len(pairs)} pair folders to {args.dest}")


if __name__ == "__main__":
    main()
