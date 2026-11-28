"""Step 1: list every photo with its label and its expert disc and cup outlines."""
import re
from collections import Counter
from pathlib import Path

import openpyxl

from pipeline_files import read_csv, write_csv, write_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
CHAKSU_CAMERAS = ("Bosch", "Forus", "Remidio")
CHAKSU_LABELS = ("NORMAL", "GLAUCOMA SUSPECT")
# Most CHAKSU label tables have a "Majority Decision" column; some test-release ones
# call it "Glaucoma Decision" instead.
DECISION_COLUMNS = ("Majority Decision", "Glaucoma Decision")
PAPILA_SUSPICIOUS = 2
LINKAGE_NOTE = ("Unknown. No patient identity inferred from filenames. Provide "
                "--patient-groups before splitting. Without it, both the CHAKSU "
                "train/validation split and the CHAKSU in-domain test are only "
                "provisional (image-level, not patient-level).")


def images(folder):
    return sorted(path for path in Path(folder).iterdir()
                  if not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS)


def by_stem(paths):
    """Map each lower-case file name (without extension) to its path."""
    result = {}
    for path in paths:
        key = path.stem.lower()
        if key in result:
            raise ValueError(f"Two files are called {path.parent}/{path.stem}")
        result[key] = path
    return result


def chaksu_label(value):
    """1 for GLAUCOMA SUSPECT, 0 for NORMAL. The source sometimes spells it SUSUPECT."""
    value = " ".join(value.upper().split()).replace("SUSUPECT", "SUSPECT")
    if value not in CHAKSU_LABELS:
        raise ValueError(f"Unknown CHAKSU label: {value!r}")
    return int(value == "GLAUCOMA SUSPECT")


def label_stem(value):
    """The label tables name photos like Image101.jpg-Image101-1.jpg; keep the image101 part."""
    return re.split(r"\.(?:jpg|jpeg|png|tif|tiff)(?:-|$)", value.strip(), maxsplit=1, flags=re.I)[0].lower()


def base_row(dataset, stem, camera, image_path, release=""):
    image_id = f"{dataset}_{camera}_{release}_{stem}" if release else f"{dataset}_{camera}_{stem}"
    source_release = f"chaksu_{release}" if dataset == "chaksu" else "papila"
    return dict(image_id=image_id, dataset=dataset,
                patient_id="", patient_id_verified=0, eye="", camera=camera,
                chaksu_release=release, source_release=source_release,
                image_path=str(image_path), original_label="", binary_label="",
                classification_eligible=1, exclusion_reason="", label_source="",
                suspect_votes="", disc_reference="", cup_reference="",
                alternate_disc_reference="", alternate_cup_reference="",
                annotation_reference="")


def decision_column(entry, labels_file):
    for column in DECISION_COLUMNS:
        if column in entry:
            return column
    raise ValueError(f"{labels_file.name} has no majority or glaucoma decision column")


def chaksu_labels(labels_file):
    """Map each photo to (majority label, number of experts who said suspect).
    The table's own decision column must agree with the five expert votes."""
    labels = {}
    for entry in read_csv(labels_file):
        key = label_stem(entry["Images"])
        if key in labels:
            raise ValueError(f"{labels_file.name} lists {key} twice")
        votes = [chaksu_label(entry[f"Expert.{i}"]) for i in range(1, 6)]
        majority = int(sum(votes) >= 3)
        column = decision_column(entry, labels_file)
        if majority != chaksu_label(entry[column]):
            raise ValueError(f"The {column!r} column in {labels_file.name} disagrees with the five expert votes")
        labels[key] = (majority, sum(votes))
    return labels


def chaksu_camera_rows(root, release, camera, mask_reference):
    """Rows for one camera of one CHAKSU release, plus counts for the summary."""
    photos = by_stem(images(root / "1.0_Original_Fundus_Images" / camera))
    labels_file = root / "6.0_Glaucoma_Decision" / f"Glaucoma_Decision_Comparison_{camera}_majority.csv"
    labels = chaksu_labels(labels_file)
    masks = root / "5.0_OD_OC_Mean_Median_Majority_STAPLE" / camera
    discs = by_stem(images(masks / "Disc" / mask_reference))
    cups = by_stem(images(masks / "Cup" / mask_reference))
    rows = []
    for key, path in photos.items():
        if key not in labels or key not in discs or key not in cups:
            raise ValueError(f"CHAKSU {release} {camera} {path.stem} has no label or no mask")
        label, votes = labels[key]
        row = base_row("chaksu", path.stem, camera, path.relative_to(root), release=release)
        row.update(original_label="GLAUCOMA SUSPECT" if label else "NORMAL",
                   binary_label=label, suspect_votes=votes,
                   label_source=str(labels_file.relative_to(root)),
                   disc_reference=str(discs[key].relative_to(root)),
                   cup_reference=str(cups[key].relative_to(root)),
                   annotation_reference=mask_reference)
        rows.append(row)
    counts = dict(images=len(photos), label_rows=len(labels),
                  label_rows_without_release_image=len(set(labels) - set(photos)))
    return rows, counts


def chaksu_rows(root, release, mask_reference):
    rows, counts = [], {}
    for camera in CHAKSU_CAMERAS:
        camera_rows, counts[camera] = chaksu_camera_rows(root, release, camera, mask_reference)
        rows.extend(camera_rows)
    return rows, counts


def papila_diagnoses(root):
    """Map RET001OD-style names to (patient number, eye, diagnosis code, source file).
    Codes: 0 healthy, 1 glaucoma, 2 suspicious."""
    diagnoses = {}
    for eye in ("OD", "OS"):
        source = root / "ClinicalData" / f"patient_data_{eye.lower()}.xlsx"
        book = openpyxl.load_workbook(source, read_only=True, data_only=True)
        for values in book.active.values:
            identifier = str(values[0])
            if not re.fullmatch(r"#\d+", identifier):
                continue  # one of the heading rows
            patient, code = int(identifier[1:]), values[3]
            if code not in (0, 1, 2):
                raise ValueError(f"Unknown PAPILA diagnosis code {code!r}")
            key = f"RET{patient:03d}{eye}"
            if key in diagnoses:
                raise ValueError(f"PAPILA lists {key} twice")
            diagnoses[key] = (patient, eye, int(code), str(source.relative_to(root)))
        book.close()
    return diagnoses


def papila_row(root, path, diagnosis, expert):
    """One PAPILA row. Suspicious eyes stay in the table but are not used for classification."""
    patient, eye, code, source = diagnosis
    row = base_row("papila", path.stem, "Topcon", path.relative_to(root))
    row.update(patient_id=f"papila_{patient:03d}", patient_id_verified=1, eye=eye,
               original_label=code, binary_label=code if code != PAPILA_SUSPICIOUS else "",
               classification_eligible=int(code != PAPILA_SUSPICIOUS),
               exclusion_reason="suspicious_label" if code == PAPILA_SUSPICIOUS else "",
               label_source=source, annotation_reference=f"expert_{expert}")
    for kind in ("disc", "cup"):
        # the chosen expert's outline is the reference; the other expert's is the alternate
        for prefix, who in (("", expert), ("alternate_", 3 - expert)):
            contour = Path("ExpertsSegmentations/Contours") / f"{path.stem}_{kind}_exp{who}.txt"
            if not (root / contour).exists():
                raise ValueError(f"Missing PAPILA outline {contour.name}")
            row[f"{prefix}{kind}_reference"] = str(contour)
    return row


def papila_rows(root, expert):
    diagnoses = papila_diagnoses(root)
    rows = []
    for path in images(root / "FundusImages"):
        if path.stem not in diagnoses:
            raise ValueError(f"PAPILA photo {path.name} has no clinical record")
        rows.append(papila_row(root, path, diagnoses.pop(path.stem), expert))
    if diagnoses:
        raise ValueError(f"{len(diagnoses)} PAPILA clinical records have no photo; check the dataset version")
    return rows


def inventory_summary(rows, chaksu_counts):
    return {
        "counts": dict(Counter(f"{r['source_release']}/{r['camera']}/label={r['original_label']}" for r in rows)),
        "images": len(rows),
        "chaksu_source_join": chaksu_counts,
        "papila_patients": len({r["patient_id"] for r in rows if r["dataset"] == "papila"}),
        "chaksu_patient_linkage": LINKAGE_NOTE,
        "status": "Inventory only; image/mask geometry and duplication not yet audited."}


def inventory(config, out):
    if (out / "inventory.csv").exists():
        raise ValueError(f"{out} already has an inventory. Use a new output folder.")
    rows, chaksu_counts = [], {}
    for release in ("train", "test"):
        release_rows, chaksu_counts[release] = chaksu_rows(
            Path(config[f"chaksu_{release}_root"]), release, config["chaksu_mask_reference"])
        rows.extend(release_rows)
    rows.extend(papila_rows(Path(config["papila_root"]), config["papila_reference_expert"]))
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Two photos have the same image_id")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "inventory.csv", rows)
    write_json(out / "config.resolved.json", config)
    write_json(out / "inventory_summary.json", inventory_summary(rows, chaksu_counts))
    counts = Counter(r["source_release"] for r in rows)
    print(f"Listed {len(rows)} photos: {counts['chaksu_train']} CHAKSU train, {counts['chaksu_test']} CHAKSU test, "
          f"{counts['papila']} PAPILA.", flush=True)

