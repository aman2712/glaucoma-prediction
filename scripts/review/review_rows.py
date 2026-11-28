"""Small helpers the review scripts in this folder share."""
import csv


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def is_flagged(row):
    """A quality-review row whose masks looked wrong: an empty disc or cup, or cup pixels
    outside the disc."""
    return row["empty_disc"] == "1" or row["empty_cup"] == "1" or int(row["cup_outside_disc_pixels"]) > 0


def has_overlay(row):
    return bool(row["overlay"].strip())
