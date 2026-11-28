"""Read-only checks for PAPILA, kept as the external test dataset. Nothing is extracted or changed."""
import hashlib
import io
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from openpyxl import load_workbook
from PIL import Image

from check_report import CheckReport, repeated, zip_files

DATA_DIR = Path(__file__).resolve().parents[1] / "data/raw"
ZIP_PATH = DATA_DIR / "PAPILA.zip"
CHAKSU_ZIP_PATH = DATA_DIR / "chaksu_train.zip"
# Official Figshare article 14798004, version 2, file 35013982.
EXPECTED_MD5 = "7d73fc5157d44b221a62ed5a4baf3779"
EXPECTED_PHOTOS, EXPECTED_PATIENTS, EXPECTED_CHAKSU_PHOTOS = 488, 244, 1009
PHOTO_SIZE = (2576, 1934)
LABEL_NAMES = {0: "healthy", 1: "glaucoma", 2: "suspicious"}
CHAKSU_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
UNREADABLE = (OSError, ValueError, BadZipFile)


def read_eye_labels(archive, prefix, eye):
    path = f"{prefix}/ClinicalData/patient_data_{eye.lower()}.xlsx"
    workbook = load_workbook(io.BytesIO(archive.read(path)), read_only=True, data_only=True)
    try:
        sheet = workbook.active
        if sheet["D2"].value != "Diagnosis" or sheet["A3"].value != "ID":
            raise ValueError(f"Unexpected spreadsheet headings: {path}")
        records = []
        # three heading rows; column A is the patient ID and column D the diagnosis
        for row in sheet.iter_rows(min_row=4, values_only=True):
            patient_id, diagnosis = row[0], row[3]
            if not isinstance(patient_id, str) or not re.fullmatch(r"#\d{3}", patient_id):
                raise ValueError(f"Invalid patient ID in {path}: {patient_id!r}")
            records.append({"patient_id": patient_id, "eye": eye,
                            "image_id": f"RET{patient_id[1:]}{eye}", "diagnosis": diagnosis})
        return records
    finally:
        workbook.close()


def read_labels(archive, prefix):
    """Both eye tables, with the original patient IDs and diagnoses."""
    return read_eye_labels(archive, prefix, "OD") + read_eye_labels(archive, prefix, "OS")


def read_contour(archive, path):
    """Read the x and y positions that form an outline."""
    points = [tuple(map(float, line.split()))
              for line in archive.read(path).decode("utf-8-sig").splitlines() if line.strip()]
    if any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points):
        raise ValueError("Each line needs two valid numbers")
    if len(set(points)) < 3:
        raise ValueError("The outline needs at least three different points")
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
    if area == 0:
        raise ValueError("The outline does not enclose any area")
    return points


def check_download(report):
    with ZIP_PATH.open("rb") as source:
        checksum = hashlib.file_digest(source, "md5").hexdigest()
    report.check("Download differs from the original file",
                 [] if checksum == EXPECTED_MD5 else ["Download the original PAPILA ZIP again"])


def dataset_folder(files):
    roots = {name.split("/")[0] for name in files}
    if len(roots) != 1:
        raise ValueError(f"Expected one main dataset folder, found {sorted(roots)}")
    return roots.pop()


def check_photo_names(report, files, prefix):
    photos = sorted(n for n in files if n.startswith(f"{prefix}/FundusImages/"))
    image_ids = [Path(n).stem for n in photos]
    report.check("Unexpected photograph count", [] if len(photos) == EXPECTED_PHOTOS else [len(photos)])
    report.check("Repeated photograph IDs", repeated(image_ids))
    report.check("Unexpected photograph names", [Path(n).name for n in photos
                                                  if not re.fullmatch(r"RET\d{3}(OD|OS)\.jpg", Path(n).name)])
    return photos, image_ids


def check_patients(report, image_ids):
    """Every patient has one photo of each eye."""
    eyes = defaultdict(list)
    for key in image_ids:
        if re.fullmatch(r"RET\d{3}(OD|OS)", key):
            eyes[key[3:6]].append(key[6:])
    print(f"  Photographs: {len(image_ids)}; patients: {len(eyes)}")
    report.check("Unexpected patient count", [] if len(eyes) == EXPECTED_PATIENTS else [len(eyes)])
    report.check("Patients without exactly one photograph per eye",
                 [key for key, found in eyes.items() if sorted(found) != ["OD", "OS"]])


def check_clinical_records(report, archive, prefix, image_ids):
    records = read_labels(archive, prefix)
    label_ids = [row["image_id"] for row in records]
    report.check("Repeated clinical records", repeated(label_ids))
    report.check("Photographs without a clinical record", sorted(set(image_ids) - set(label_ids)))
    report.check("Clinical records without a photograph", sorted(set(label_ids) - set(image_ids)))
    report.check("Unknown or missing diagnosis labels", [row["image_id"] for row in records
                                                          if row["diagnosis"] not in LABEL_NAMES])
    counts = Counter(row["diagnosis"] for row in records)
    print("  Original labels:", {f"{code} ({name})": counts[code] for code, name in LABEL_NAMES.items()})


def check_photos(report, archive, photos):
    """Open every photo. Returns each photo's size and a map from file hash to photo ID."""
    hashes, sizes = {}, {}
    unreadable, duplicates, unusual = [], [], []
    for path in photos:
        key = Path(path).stem
        try:
            data = archive.read(path)
            with Image.open(io.BytesIO(data)) as photo:
                photo.load()
                sizes[key] = photo.size
                if photo.size != PHOTO_SIZE or photo.mode != "RGB":
                    unusual.append(f"{key}: {photo.size}, {photo.mode}")
        except UNREADABLE as exc:
            unreadable.append(f"{key}: {exc}")
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            duplicates.append(f"{key} = {hashes[digest]}")
        hashes[digest] = key
    report.check("Unreadable photographs", unreadable)
    report.check("Photographs with an unexpected size or colour format", unusual)
    report.check("Identical photograph files within PAPILA", duplicates, warning=True)
    return sizes, hashes


def outline_problem(archive, path, size):
    """Why an outline file is unusable, or an empty string if it is fine."""
    try:
        points = read_contour(archive, path)
    except UNREADABLE as exc:
        return str(exc)
    if size is None:
        return "Cannot check the outline's position because its photograph did not open"
    width, height = size
    if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
        return "The outline includes points outside the photograph"
    return ""


def check_outlines(report, archive, files, prefix, image_ids, sizes):
    """Each photo has a disc and a cup outline from each of the two experts, inside the photo."""
    folder = f"{prefix}/ExpertsSegmentations/Contours/"
    expected = {f"{folder}{key}_{part}_exp{expert}.txt": key
                for key in image_ids for part in ("disc", "cup") for expert in (1, 2)}
    available = {n for n in files if n.startswith(folder)}
    report.check("Missing expert outlines", [Path(n).name for n in sorted(set(expected) - available)])
    report.check("Extra outline files (left unchanged)", [Path(n).name for n in sorted(available - set(expected))],
                 warning=True)
    problems = []
    for path in sorted(set(expected) & available):
        problem = outline_problem(archive, path, sizes.get(expected[path]))
        if problem:
            problems.append(f"{Path(path).name}: {problem}")
    report.check("Problems in the required outline files", problems)
    return len(set(expected) & available) - len(problems)


def check_chaksu_overlap(report, papila_hashes, n_papila):
    """No PAPILA photo is byte-for-byte the same file as a CHAKSU training photo. Nothing is removed."""
    if not CHAKSU_ZIP_PATH.is_file():
        print("  Could not compare photographs with Chaksu: its training ZIP is missing.")
        return
    overlap = []
    with ZipFile(CHAKSU_ZIP_PATH) as archive:
        training = [path for path in archive.namelist()
                    if path.startswith("Train/1.0_Original_Fundus_Images/")
                    and Path(path).suffix.lower() in CHAKSU_IMAGE_EXTENSIONS and not Path(path).name.startswith(".")]
        report.check("Unexpected Chaksu training photograph count",
                     [] if len(training) == EXPECTED_CHAKSU_PHOTOS else [len(training)])
        print(f"  Comparing {len(training)} Chaksu photographs with {n_papila} PAPILA photographs")
        for path in training:
            digest = hashlib.sha256(archive.read(path)).hexdigest()
            if digest in papila_hashes:
                overlap.append(f"{path} = {papila_hashes[digest]}")
    report.check("Identical photograph files shared with Chaksu training", overlap, warning=True)


def main():
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Place the official PAPILA ZIP at {ZIP_PATH}")
    report = CheckReport(examples=12)
    print("PAPILA TEST DATA — checking photographs, labels and expert outlines")
    check_download(report)
    with ZipFile(ZIP_PATH) as archive:
        files = zip_files(archive)
        report.check("Repeated ZIP filenames", repeated(files))
        prefix = dataset_folder(files)
        photos, image_ids = check_photo_names(report, files, prefix)
        check_patients(report, image_ids)
        check_clinical_records(report, archive, prefix, image_ids)
        sizes, hashes = check_photos(report, archive, photos)
        checked = check_outlines(report, archive, files, prefix, image_ids, sizes)
        print(f"  Opened {len(sizes)} photographs; checked {checked} required outlines.")
    check_chaksu_overlap(report, hashes, len(sizes))
    print()
    report.finish("Keep PAPILA for final testing. Do not use it to train any part of the model.",
                  "Keep suspicious cases under their original label until we agree how to use them.")


if __name__ == "__main__":
    main()
