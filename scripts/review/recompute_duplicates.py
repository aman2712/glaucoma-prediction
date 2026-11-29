"""Find possible near-duplicate photos with a stricter hash than the prepare step uses.

The hash ignores the black border every fundus photo has (it only looks at the centre),
uses more bits and only compares photos from the same camera. The pairs it finds go into
near_duplicate_review.csv for a person to decide on.

    python scripts/review/recompute_duplicates.py --out runs/prep --histogram    look at the distances first
    python scripts/review/recompute_duplicates.py --out runs/prep --threshold 8  then write the pairs
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from review_rows import read_rows, write_rows

REVIEW_FIELDS = ["image_id_a", "image_id_b", "dhash_distance", "decision", "reviewer"]


def centre_hash(path, crop_fraction=0.6, hash_size=16):
    """A difference hash of the centre of the photo. Returns the hash and its number of bits."""
    with Image.open(path) as image:
        gray = image.convert("L")
        width, height = gray.size
        crop_width, crop_height = int(width * crop_fraction), int(height * crop_fraction)
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        gray = gray.crop((left, top, left + crop_width, top + crop_height))
        small = np.asarray(gray.resize((hash_size + 1, hash_size)))
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value, len(bits)


def same_camera_pairs(rows):
    by_camera = defaultdict(list)
    for row in rows:
        by_camera[(row["dataset"], row["camera"])].append(row)
    for camera_rows in by_camera.values():
        yield from combinations(camera_rows, 2)


def print_histogram(distances, bits):
    step = max(1, bits // 40)
    counts = Counter(distances)
    cumulative = 0
    print(f"How many bits differ (out of {bits}) between same-camera photos:")
    for start in range(0, bits // 2, step):
        count = sum(counts[d] for d in range(start, start + step))
        cumulative += count
        if count:
            print(f"  {start:3d}-{start + step - 1:3d}: {count:8d} pairs   (so far {cumulative})")
    print("Real duplicates should sit near 0, with a gap before everything else.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="the pipeline's output folder")
    parser.add_argument("--threshold", type=int, default=8, help="most bits a pair may differ by")
    parser.add_argument("--histogram", action="store_true", help="only print how far apart the photos are")
    parser.add_argument("--crop-fraction", type=float, default=0.6, help="share of the photo's centre to keep")
    parser.add_argument("--hash-size", type=int, default=16, help="the hash has hash_size squared bits")
    args = parser.parse_args()

    rows = read_rows(args.out / "prepared_manifest.csv")
    hashes = {}
    for row in rows:
        hashes[row["image_id"]], bits = centre_hash(args.out / row["classification_image"],
                                                    args.crop_fraction, args.hash_size)
    pairs = [(a, b, (hashes[a["image_id"]] ^ hashes[b["image_id"]]).bit_count())
             for a, b in same_camera_pairs(rows)]
    if args.histogram:
        print_histogram([distance for _, _, distance in pairs], bits)
        return

    # identical photos are already grouped by their pixel hash, so they don't need a review
    candidates = [dict(image_id_a=a["image_id"], image_id_b=b["image_id"], dhash_distance=distance,
                       decision="pending", reviewer="")
                  for a, b, distance in pairs
                  if distance <= args.threshold and a["pixel_sha256"] != b["pixel_sha256"]]
    write_rows(args.out / "near_duplicate_review.csv", candidates, REVIEW_FIELDS)
    print(f"Wrote {len(candidates)} pairs that differ by at most {args.threshold} bits")


if __name__ == "__main__":
    main()
