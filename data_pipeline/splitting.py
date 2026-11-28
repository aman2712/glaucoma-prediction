"""Step 3: split the prepared photos into train, validation, in-domain test and external test.

Photos of the same patient, with identical pixels, or marked as duplicates by a person are
grouped and always land in the same split. CHAKSU's train release gives train and
validation, CHAKSU's test release is the in-domain test and PAPILA is the external test."""
import random
from collections import Counter, defaultdict

from pipeline_files import read_csv, sha_file, write_csv, write_json

SPLITS = ("train", "validation", "in_domain_test", "external_test")
QUARANTINE = ("quarantine_external_overlap", "quarantine_release_overlap")
REVIEW_DECISIONS = ("pending", "duplicate", "not_duplicate")
SHUFFLES = 500
INTERPRETATION = ("Known groups and reviewed duplicates held together. CHAKSU train-release is "
                  "split into train/validation; CHAKSU test-release is held out untouched as an "
                  "in-domain test; PAPILA is fully external. Unknown patient linkage prevents a "
                  "strict patient-disjoint claim until resolved. Human quality review still required.")


class UnionFind:
    """Keeps track of which image IDs belong together. Joining is transitive."""

    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def find(self, key):
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def join(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def camera_label_counts(groups):
    return Counter((row["camera"], str(row["binary_label"])) for group in groups for row in group)


def label_count(counts, label):
    return sum(count for (camera, y), count in counts.items() if y == label)


def has_both_labels_on_both_sides(chosen, total):
    """True if validation has each label and train keeps some of each label too."""
    return all(0 < label_count(chosen, label) < label_count(total, label) for label in ("0", "1"))


def groups_until(order, groups, target):
    """Take groups in the given order until they hold at least target photos."""
    chosen, photos = [], 0
    for i in order:
        if photos >= target:
            break
        chosen.append(i)
        photos += len(groups[i])
    return chosen


def grouped_validation(groups, fraction, seed):
    """Pick which development groups go to validation. Tries SHUFFLES random orders and keeps
    the one whose camera and label mix is closest to fraction of the total. Returns group indexes."""
    if len(groups) < 2:
        raise ValueError("Need at least two development groups to make a validation set")
    total = camera_label_counts(groups)
    target = sum(total.values()) * fraction
    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(SHUFFLES):
        order = list(range(len(groups)))
        rng.shuffle(order)
        chosen = groups_until(order, groups, target)
        counts = camera_label_counts(groups[i] for i in chosen)
        if not has_both_labels_on_both_sides(counts, total):
            continue
        score = sum(abs(counts[key] / count - fraction) for key, count in total.items())
        if score < best_score:
            best, best_score = chosen, score
    if best is None:
        raise ValueError("Could not make train and validation sets that both have both labels")
    return set(best)


def add_patient_groups(rows, patient_file):
    """Fill in CHAKSU patient IDs from a file with image_id,patient_id columns."""
    by_id = {row["image_id"]: row for row in rows}
    seen = set()
    for entry in read_csv(patient_file):
        image_id, patient = entry["image_id"], entry["patient_id"].strip()
        if image_id not in by_id or image_id in seen or not patient:
            raise ValueError(f"{patient_file}: {image_id!r} is unknown, repeated or has no patient_id")
        if by_id[image_id]["dataset"] != "chaksu":
            raise ValueError(f"{patient_file}: {image_id} is a PAPILA photo; its patient is already known")
        seen.add(image_id)
        by_id[image_id].update(patient_id="chaksu_" + patient, patient_id_verified="1")


def read_reviews(out):
    reviews = read_csv(out / "near_duplicate_review.csv")
    if any(review["decision"] not in REVIEW_DECISIONS for review in reviews):
        raise ValueError(f"Every decision in near_duplicate_review.csv must be one of {REVIEW_DECISIONS}")
    return reviews


def check_ready(unknown_patients, pending_reviews, allow_provisional, limitation_note):
    """A split with unknown patients or unreviewed duplicates is only allowed when asked for
    and when the note says what is missing."""
    if not (unknown_patients or pending_reviews):
        return
    if not allow_provisional:
        raise ValueError(f"{unknown_patients} CHAKSU photos have no known patient and {pending_reviews} "
                         "duplicate reviews are pending. Finish them, or pass --allow-provisional "
                         "with a --limitation-note.")
    if not limitation_note.strip():
        raise ValueError("--allow-provisional needs a --limitation-note saying what is not checked and why "
                         "it is acceptable for now.")


def group_photos(rows, reviews):
    """Join photos that share a patient ID or pixels, or that a person marked as duplicates."""
    groups = UnionFind([row["image_id"] for row in rows])
    for field in ("patient_id", "pixel_sha256"):
        first_with = {}
        for row in rows:
            value = row[field]
            if not value:
                continue
            if value in first_with:
                groups.join(first_with[value], row["image_id"])
            else:
                first_with[value] = row["image_id"]
    for review in reviews:
        if review["decision"] == "duplicate":
            groups.join(review["image_id_a"], review["image_id_b"])
    components = defaultdict(list)
    for row in rows:
        components[groups.find(row["image_id"])].append(row)
    return list(components.values())


def set_split(group, name):
    for row in group:
        row["split"] = name


def assign_test_splits(groups):
    """Set the test and quarantine splits. Returns the groups left for train and validation."""
    development = []
    for group in groups:
        datasets = {row["dataset"] for row in group}
        releases = {row["chaksu_release"] for row in group if row["dataset"] == "chaksu"}
        group_id = min(row["image_id"] for row in group)
        for row in group:
            row["group_id"] = group_id
            row["split"] = ""
        if "papila" in datasets:
            # a CHAKSU twin of a PAPILA photo must stay out of training and the in-domain test
            for row in group:
                row["split"] = "external_test" if row["dataset"] == "papila" else "quarantine_external_overlap"
        elif len(releases) > 1:
            # the same photo or patient in both CHAKSU releases is left out of both
            set_split(group, "quarantine_release_overlap")
        elif releases == {"train"}:
            development.append(group)
        elif releases == {"test"}:
            set_split(group, "in_domain_test")
        else:
            raise ValueError(f"Group {group_id} has an unexpected mix of datasets")
    return development


def assign_development_splits(development, config):
    development.sort(key=lambda group: group[0]["group_id"])
    validation = grouped_validation(development, config["validation_fraction"], config["seed"])
    for i, group in enumerate(development):
        set_split(group, "validation" if i in validation else "train")


def expected_split(row):
    if row["dataset"] == "papila":
        return ("external_test",)
    if row["chaksu_release"] == "train":
        return ("train", "validation") + QUARANTINE
    return ("in_domain_test",) + QUARANTINE


def check_splits(rows):
    """Every photo has a split from its own source, and the in-domain test keeps both labels."""
    for row in rows:
        if row["split"] not in expected_split(row):
            raise ValueError(f"{row['image_id']} ended up in {row['split']!r}")
    labels = {str(row["binary_label"]) for row in rows
              if row["split"] == "in_domain_test" and row["classification_eligible"] == "1"}
    if len(labels) == 1:
        raise ValueError("The in-domain test set has only one label")


def write_split_files(rows, dest):
    fields = list(rows[0])
    write_csv(dest / "all.csv", rows)
    for name in SPLITS:
        chosen = [row for row in rows if row["split"] == name]
        write_csv(dest / f"{name}_all_tasks.csv", chosen, fields)
        write_csv(dest / f"{name}_classification.csv",
                  [row for row in chosen if row["classification_eligible"] == "1"], fields)
        write_csv(dest / f"{name}_segmentation.csv",
                  [row for row in chosen if row["segmentation_eligible"] == "1"], fields)


def split_summary(rows, config, out, patient_file, unknown_patients, pending_reviews, limitation_note):
    provisional = bool(unknown_patients or pending_reviews)
    return {
        "status": "PROVISIONAL" if provisional else "GROUPED_IDENTITIES_PROVIDED",
        "limitation_note": limitation_note.strip() if provisional else "",
        "unknown_chaksu_patient_images": unknown_patients, "near_duplicate_reviews_pending": pending_reviews,
        "seed": config["seed"], "validation_fraction_target": config["validation_fraction"],
        "counts": dict(Counter(f"{r['split']}/{r['dataset']}/{r['camera']}/label={r['binary_label']}" for r in rows)),
        "classification_counts": dict(Counter(r["split"] for r in rows if r["classification_eligible"] == "1")),
        "segmentation_counts": dict(Counter(r["split"] for r in rows if r["segmentation_eligible"] == "1")),
        "quarantined_external_overlap": sum(r["split"] == "quarantine_external_overlap" for r in rows),
        "quarantined_release_overlap": sum(r["split"] == "quarantine_release_overlap" for r in rows),
        "manifest_sha256": sha_file(out / "prepared_manifest.csv"),
        "all_splits_sha256": sha_file(out / "splits" / "all.csv"),
        "patient_mapping_sha256": sha_file(patient_file) if patient_file else None,
        "duplicate_review_sha256": sha_file(out / "near_duplicate_review.csv"),
        "interpretation": INTERPRETATION}


def split(config, out, patient_file=None, allow_provisional=False, limitation_note=""):
    dest = out / "splits"
    if dest.exists():
        raise ValueError(f"{dest} already exists. Use a new output folder to change the split.")
    rows = read_csv(out / "prepared_manifest.csv")
    if patient_file:
        add_patient_groups(rows, patient_file)
    reviews = read_reviews(out)
    unknown_patients = sum(r["dataset"] == "chaksu" and r["patient_id_verified"] != "1" for r in rows)
    pending_reviews = sum(review["decision"] == "pending" for review in reviews)
    check_ready(unknown_patients, pending_reviews, allow_provisional, limitation_note)

    development = assign_test_splits(group_photos(rows, reviews))
    assign_development_splits(development, config)
    check_splits(rows)

    dest.mkdir()
    write_split_files(rows, dest)
    write_json(dest / "split_summary.json",
               split_summary(rows, config, out, patient_file, unknown_patients, pending_reviews, limitation_note))
    print("Saved the train, validation, in_domain_test and external_test splits; see splits/split_summary.json.",
          flush=True)
