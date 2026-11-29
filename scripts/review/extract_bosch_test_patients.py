"""Write patient_groups.csv for the only CHAKSU photos whose patient is known.

CHAKSU's Bosch test-release photos are named P<patient>_Image<1 or 2>, so two photos with the
same P number are the same patient. No other CHAKSU camera or release has this, so those
photos are left out of the file.

    python scripts/review/extract_bosch_test_patients.py --out runs/prep --write splits/patient_groups.csv
"""
import argparse
import csv
import re
from pathlib import Path

BOSCH_TEST_NAME = re.compile(r"P(\d+)_Image[12]", re.IGNORECASE)


def is_bosch_test(row):
    return row["dataset"] == "chaksu" and row["camera"] == "Bosch" and row["chaksu_release"] == "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="the pipeline's output folder")
    parser.add_argument("--write", type=Path, required=True, help="where to write image_id,patient_id")
    args = parser.parse_args()

    with (args.out / "prepared_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    rows, unmatched = [], 0
    for row in filter(is_bosch_test, manifest):
        stem = Path(row["image_path"]).stem  # for example P16_Image1
        match = BOSCH_TEST_NAME.fullmatch(stem)
        if match:
            rows.append({"image_id": row["image_id"], "patient_id": f"chaksu_bosch_test_P{int(match[1])}"})
        else:
            unmatched += 1
            print(f"  {stem} ({row['image_id']}) is not named P<number>_Image<1 or 2>")

    with args.write.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "patient_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} Bosch test photos to {len({r['patient_id'] for r in rows})} patients "
          f"and wrote {args.write}.")
    if unmatched:
        print(f"{unmatched} Bosch test photos did not match the naming pattern. Check them before using the file.")


if __name__ == "__main__":
    main()
