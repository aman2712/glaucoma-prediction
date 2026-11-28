"""Read-only checks for the official CHAKSU training ZIP. Nothing is extracted or changed."""
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops

from check_report import CheckReport, repeated, zip_files

ZIP_PATH = Path(__file__).resolve().parents[1] / "data/raw/chaksu_train.zip"
EXPECTED_IMAGES = {"Bosch": 104, "Forus": 95, "Remidio": 810}
# Bosch's label table also lists 41 photos that are not in the training release
EXPECTED_EXTRA_LABEL_ROWS = {"Bosch": 41}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
LABELS = {"NORMAL", "GLAUCOMA SUSPECT"}
# The source misspells one label. This is only used to check the votes; the data is not changed.
EXPERT_LABELS = {"NORMAL": "NORMAL", "GLAUCOMA SUSPECT": "GLAUCOMA SUSPECT",
                 "GLAUCOMA  SUSUPECT": "GLAUCOMA SUSPECT"}
# Expert 4's Forus table adds a label tag to three photo names
FORUS_EXPERT4_ALIASES = {"22glsusp": "22", "82glsusp": "82", "83glsusp": "83"}
UNREADABLE = (OSError, ValueError, KeyError)


def image_id(value):
    """Image101.jpg-Image101-1.jpg -> image101; also handles .png/.tif."""
    match = re.match(r"^(.+?)\.(?:jpe?g|png|tiff?|bmp)(?:-|$)", value.strip(), re.I)
    if not match:
        raise ValueError(f"Unrecognized image identifier: {value!r}")
    return match[1].casefold()


def read_rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


def stems(paths):
    return [Path(path).stem.casefold() for path in paths]


def check_photos_listed(report, files, camera):
    """The camera's photos and their IDs, after checking the count and repeats."""
    folder = f"Train/1.0_Original_Fundus_Images/{camera}/"
    originals = sorted(n for n in files if n.startswith(folder) and Path(n).suffix.lower() in IMAGE_EXTENSIONS)
    ids = [image_id(Path(n).name) for n in originals]
    print(f"  Original images: {len(originals)} (expected {EXPECTED_IMAGES[camera]})")
    report.check("Unexpected image count", [] if len(originals) == EXPECTED_IMAGES[camera] else [len(originals)])
    report.check("Repeated image IDs", repeated(ids))
    return originals, ids


def check_majority_labels(report, archive, camera, image_ids):
    """The group decision table: every photo has one label, and it agrees with the five experts."""
    rows = read_rows(archive, f"Train/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_{camera}_majority.csv")
    label_ids = [image_id(row["Images"]) for row in rows]
    report.check("Repeated label IDs", repeated(label_ids))
    report.check("Images without a label", sorted(image_ids - set(label_ids)))
    extra = sorted(set(label_ids) - image_ids)
    print(f"  Label rows without a training image (excluded from counts): {len(extra)}")
    if len(extra) != EXPECTED_EXTRA_LABEL_ROWS.get(camera, 0):
        report.warn(f"{camera}: unexpected extra label rows")
    matched = [row for row in rows if image_id(row["Images"]) in image_ids]
    print("  Labels agreed on by most experts:", dict(Counter(row["Majority Decision"] for row in matched)))
    report.check("Unknown or blank majority labels", [row["Images"] for row in rows
                                                       if row["Majority Decision"] not in LABELS])
    report.check("Unknown expert labels or disagreement with the recorded group decision",
                 [row["Images"] for row in rows if not votes_agree(row)])


def votes_agree(row):
    votes = [EXPERT_LABELS.get(row[f"Expert.{expert}"]) for expert in range(1, 6)]
    return None not in votes and Counter(votes).most_common(1)[0][0] == row["Majority Decision"]


def check_expert_records(report, archive, files, camera, image_ids):
    """Each expert's table and disc and cup masks cover every photo. The masks are only
    checked for being there; the majority masks are opened later."""
    for expert in range(1, 6):
        expert_ids = [image_id(row["Images"])
                      for row in read_rows(archive, f"Train/6.0_Glaucoma_Decision/Expert {expert}/{camera}.csv")]
        if camera == "Forus" and expert == 4:
            print("  Expert 4 uses these names: 22GLSUSP for 22, 82GLSUSP for 82, 83GLSUSP for 83")
            expert_ids = [FORUS_EXPERT4_ALIASES.get(key, key) for key in expert_ids]
        problems = sorted(image_ids - set(expert_ids)) + repeated(expert_ids)
        for part in ("Disc", "Cup"):
            prefix = f"Train/3.0_Doctors_Annotations_Binary_OD_OC/Expert {expert}/{camera}/{part}/"
            mask_ids = set(stems(n for n in files if n.startswith(prefix)))
            problems += [f"{key}: missing {part}" for key in sorted(image_ids - mask_ids)]
        report.check(f"Expert {expert} missing/repeated records or missing masks", problems)


def majority_mask_paths(report, files, camera, image_ids):
    """For Disc and Cup, a map from photo ID to its majority mask in the ZIP."""
    mask_paths = {}
    for part in ("Disc", "Cup"):
        prefix = f"Train/5.0_OD_OC_Mean_Median_Majority_STAPLE/{camera}/{part}/Majority/"
        paths = [n for n in files if n.startswith(prefix)]
        keys = stems(paths)
        report.check(f"Repeated majority {part} mask IDs", repeated(keys))
        report.check(f"Missing majority {part} masks", sorted(image_ids - set(keys)))
        mask_paths[part] = dict(zip(keys, paths))
    return mask_paths


def mask_problem(mask, size):
    """Why a majority mask is unusable, or an empty string if it is fine."""
    if mask.mode != "L" or mask.size != size:
        return f"unexpected image format or size ({mask.mode}, {mask.size})"
    histogram = mask.histogram()
    if sum(histogram[1:255]) or not histogram[0] or not histogram[255]:
        return "empty mask or values other than black and white"
    return ""


class PhotoCheck:
    """Opens every photo and majority mask. Counts and file hashes carry over between cameras,
    so identical photos are found across cameras too."""

    def __init__(self, archive):
        self.archive = archive
        self.hashes = {}
        self.decoded_images = 0
        self.decoded_masks = 0

    def run(self, report, camera, originals, ids, mask_paths):
        self.unreadable, self.bad_masks, self.outside_disc, self.duplicates = [], [], [], []
        sizes = Counter()
        for path, key in zip(originals, ids):
            size = self.open_photo(camera, path)
            if size is None:
                continue
            sizes[size] += 1
            masks = {part: mask for part in ("Disc", "Cup")
                     if (mask := self.open_mask(mask_paths[part].get(key), key, part, size)) is not None}
            if len(masks) == 2 and ImageChops.subtract(masks["Cup"], masks["Disc"]).getbbox():
                self.outside_disc.append(key)
        print("  Photo dimensions (width, height):", dict(sorted(sizes.items())))
        report.check("Unreadable photographs/majority masks", self.unreadable)
        report.check("Masks with a wrong size, empty area or unexpected colours", self.bad_masks)
        report.check("Identical photograph files", self.duplicates, warning=True)
        report.check("Majority cups extending outside the disc", self.outside_disc, warning=True)

    def open_photo(self, camera, path):
        """Decode the whole photo (not just its header) and note identical files. Returns its size."""
        try:
            data = self.archive.read(path)
            with Image.open(io.BytesIO(data)) as photo:
                photo.load()
                size = photo.size
        except UNREADABLE as exc:
            self.unreadable.append(f"{path}: {exc}")
            return None
        self.decoded_images += 1
        digest = hashlib.sha256(data).hexdigest()
        short_path = f"{camera}/{Path(path).name}"
        if digest in self.hashes:
            self.duplicates.append(f"{short_path} = {self.hashes[digest]}")
        self.hashes[digest] = short_path
        return size

    def open_mask(self, mask_path, key, part, size):
        """The mask if it is usable. A missing mask was already reported."""
        if mask_path is None:
            return None
        try:
            with Image.open(io.BytesIO(self.archive.read(mask_path))) as mask:
                mask.load()
                self.decoded_masks += 1
                problem = mask_problem(mask, size)
                if problem:
                    self.bad_masks.append(f"{key} {part}: {problem}")
                    return None
                return mask.copy()
        except UNREADABLE as exc:
            self.unreadable.append(f"{mask_path}: {exc}")
            return None


def check_camera(report, archive, files, camera, photos):
    print(f"\n{camera}")
    originals, ids = check_photos_listed(report, files, camera)
    image_ids = set(ids)
    check_majority_labels(report, archive, camera, image_ids)
    check_expert_records(report, archive, files, camera, image_ids)
    mask_paths = majority_mask_paths(report, files, camera, image_ids)
    photos.run(report, camera, originals, ids, mask_paths)


def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Place the training ZIP at {ZIP_PATH}")
    report = CheckReport(examples=6)
    print("CHAKSU TRAINING DATA — checking photographs, labels and disc/cup masks")
    with ZipFile(ZIP_PATH) as archive:
        files = zip_files(archive)
        report.check("Repeated ZIP filenames", repeated(files))
        photos = PhotoCheck(archive)
        for camera in EXPECTED_IMAGES:
            check_camera(report, archive, files, camera, photos)
    print(f"\nOpened {photos.decoded_images} photographs and {photos.decoded_masks} majority masks.")
    report.finish("Labels describe NORMAL / GLAUCOMA SUSPECT, not confirmed clinical diagnoses.",
                  "We do not yet know which Chaksu photographs belong to the same person.",
                  "PAPILA has a separate check script.")


if __name__ == "__main__":
    main()
