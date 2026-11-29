"""Step 2: resize every photo and its disc and cup masks, measure the expert outlines and
flag anything a person should look at."""
import hashlib
import platform
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pipeline_files import dataset_root, read_csv, sha_file, write_csv, write_json

EXIF_ORIENTATION = 274
PREVIEWS_PER_CAMERA = 3
NEAR_DUPLICATE_BITS = 4  # photos whose difference hashes differ in at most this many bits
REVIEW_FIELDS = ["image_id_a", "image_id_b", "dhash_distance", "decision", "reviewer"]
OUTLINE_COLOURS = [("disc", (0, 255, 0)), ("cup", (255, 70, 70))]


def binary_mask(path, size, threshold=128):
    """A CHAKSU mask as True/False. Uses brightness only: some masks are RGBA and their
    alpha channel says nothing about the disc or cup."""
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"{path} is not the same size as its photo")
        gray = np.array(image.convert("L"))
    return gray >= threshold


def contour_mask(path, size):
    """A PAPILA outline file (one x y point per line) filled in as a True/False mask."""
    points = np.loadtxt(path)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f"{path} is not a list of at least three x y points")
    width, height = size
    x, y = points[:, 0], points[:, 1]
    if (x < 0).any() or (x >= width).any() or (y < 0).any() or (y >= height).any():
        raise ValueError(f"{path} has points outside the photo")
    # x is the column and y is the row, both counted from 0
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=255)
    return np.array(mask) > 0


def measurements(disc, cup):
    """Cup-to-disc ratios and areas from two True/False masks."""
    if disc.shape != cup.shape or not disc.any() or not cup.any():
        raise ValueError("A mask is empty or the two masks are different sizes")
    if np.any(cup & ~disc):
        raise ValueError("The cup goes outside the disc; review it rather than cut it off")
    disc_rows, disc_columns = np.where(disc)
    cup_rows, cup_columns = np.where(cup)
    disc_area, cup_area = int(disc.sum()), int(cup.sum())
    return dict(vcdr=float(np.ptp(cup_rows) + 1) / float(np.ptp(disc_rows) + 1),
                hcdr=float(np.ptp(cup_columns) + 1) / float(np.ptp(disc_columns) + 1),
                acdr=cup_area / disc_area,
                disc_area_px=disc_area, cup_area_px=cup_area, rim_area_px=disc_area - cup_area,
                rim_to_disc_area=(disc_area - cup_area) / disc_area)


def padded_resize(image, size, is_mask=False):
    """Pad the image to a black square, then resize it. Returns the image and how it was changed."""
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    canvas = Image.new(image.mode, (side, side), 0)
    canvas.paste(image, (left, top))
    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    geometry = dict(original_width=width, original_height=height, pad_left=left, pad_top=top,
                    padded_side=side, output_size=size, scale=size / side)
    return canvas.resize((size, size), resample), geometry


def open_photo(path):
    with Image.open(path) as opened:
        if opened.getexif().get(EXIF_ORIENTATION, 1) != 1:
            raise ValueError(f"{path} is rotated by its EXIF tag, so its masks may not line up")
        return opened.convert("RGB")


def fingerprints(path, photo):
    """File hash, pixel hash and a 64-bit difference hash. The difference hash only suggests
    near-duplicates; a person decides."""
    pixels = np.asarray(photo)
    small = np.asarray(photo.convert("L").resize((9, 8)))
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return dict(width=photo.width, height=photo.height, sha256=sha_file(path),
                pixel_sha256=hashlib.sha256(str(photo.size).encode() + pixels.tobytes()).hexdigest(),
                dhash=f"{sum(int(bit) << i for i, bit in enumerate(bits)):016x}")


def reference_masks(config, row, size):
    root = dataset_root(config, row)
    if row["dataset"] == "papila":
        return {kind: contour_mask(root / row[f"{kind}_reference"], size) for kind in ("disc", "cup")}
    return {kind: binary_mask(root / row[f"{kind}_reference"], size, threshold=config["mask_threshold"])
            for kind in ("disc", "cup")}


def expert_measurement_row(row, disc, cup, valid):
    feature = dict(image_id=row["image_id"], dataset=row["dataset"], feature_source="expert_reference",
                   reference=row["annotation_reference"], valid=int(valid), vcdr="", hcdr="", acdr="",
                   disc_area_px="", cup_area_px="", rim_area_px="", rim_to_disc_area="")
    if valid:
        feature.update(measurements(disc, cup))
    return feature


def save_resized(photo, masks, config, item, out):
    """Save the classification and segmentation photos and the masks into item.
    Returns the saved paths (relative to out), the segmentation photo and the resized masks."""
    classification, classification_geometry = padded_resize(photo, config["classification_size"])
    name = "image_224.png" if config["classification_size"] == 224 else "image_classification.png"
    classification.save(item / name)
    segmentation, segmentation_geometry = padded_resize(photo, config["segmentation_size"])
    segmentation.save(item / "image_segmentation.png")
    paths = dict(classification_image=str((item / name).relative_to(out)),
                 segmentation_image=str((item / "image_segmentation.png").relative_to(out)))
    resized_masks = {}
    for kind, mask in masks.items():
        native = Image.fromarray(mask.astype("uint8") * 255)
        native.save(item / f"{kind}_native.png")
        resized_masks[kind], _ = padded_resize(native, config["segmentation_size"], is_mask=True)
        resized_masks[kind].save(item / f"{kind}_segmentation.png")
        paths[f"{kind}_mask"] = str((item / f"{kind}_segmentation.png").relative_to(out))
        paths[f"{kind}_native_mask"] = str((item / f"{kind}_native.png").relative_to(out))
    write_json(item / "geometry.json", {"classification": classification_geometry,
                                        "segmentation": segmentation_geometry})
    return paths, segmentation, resized_masks


def save_overlay(segmentation, resized_masks, item, out):
    """Draw the disc and cup edges on the photo, for a person to check on this computer."""
    overlay = segmentation.copy()
    for kind, colour in OUTLINE_COLOURS:
        mask = resized_masks[kind]
        edge = np.array(mask.filter(ImageFilter.MaxFilter(3))) != np.array(mask)
        overlay.paste(colour, mask=Image.fromarray(edge.astype("uint8") * 255))
    overlay.save(item / "overlay_review.png")
    return str((item / "overlay_review.png").relative_to(out))


def quality_row(row, disc, cup, outside, overlay):
    return dict(image_id=row["image_id"], dataset=row["dataset"], camera=row["camera"],
                cup_outside_disc_pixels=outside, empty_disc=int(not disc.any()), empty_cup=int(not cup.any()),
                overlay=overlay, reviewer="", status="pending", comment="")


def prepare_photo(config, row, dest, out, previews):
    """Prepare one photo. Fills in row and returns its expert measurements and quality-check row."""
    path = dataset_root(config, row) / row["image_path"]
    photo = open_photo(path)
    row.update(fingerprints(path, photo))
    masks = reference_masks(config, row, photo.size)
    disc, cup = masks["disc"], masks["cup"]
    outside = int((cup & ~disc).sum())
    valid = bool(disc.any() and cup.any() and outside == 0)
    row.update(segmentation_eligible=int(valid), cup_outside_disc_pixels=outside)

    item = dest / row["dataset"] / row["image_id"]
    item.mkdir(parents=True)
    paths, segmentation, resized_masks = save_resized(photo, masks, config, item, out)
    row.update(paths)
    # an overlay for the first few photos of each camera and for every photo with a bad mask
    camera = (row["dataset"], row["camera"])
    overlay = ""
    if previews[camera] < PREVIEWS_PER_CAMERA or not valid:
        overlay = save_overlay(segmentation, resized_masks, item, out)
        previews[camera] += 1
    return expert_measurement_row(row, disc, cup, valid), quality_row(row, disc, cup, outside, overlay)


def smoke_sample(rows, limit):
    """Take photos from each camera in turn, so a small test run sees every camera."""
    by_camera = defaultdict(list)
    for row in rows:
        by_camera[(row["dataset"], row["camera"])].append(row)
    sample = [r for i in range(limit) for camera_rows in by_camera.values() for r in camera_rows[i:i + 1]]
    return sample[:limit]


def exact_duplicate_sets(rows):
    by_pixels = defaultdict(list)
    for row in rows:
        by_pixels[row["pixel_sha256"]].append(row["image_id"])
    return [ids for ids in by_pixels.values() if len(ids) > 1]


def near_duplicate_candidates(rows):
    candidates = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            distance = (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count()
            if distance <= NEAR_DUPLICATE_BITS and a["pixel_sha256"] != b["pixel_sha256"]:
                candidates.append(dict(image_id_a=a["image_id"], image_id_b=b["image_id"],
                                       dhash_distance=distance, decision="pending", reviewer=""))
    return candidates


def preparation_summary(rows, candidates, out, smoke):
    return {"images": len(rows),
            "invalid_reference_geometry": sum(int(r["segmentation_eligible"]) == 0 for r in rows),
            "exact_pixel_duplicate_sets": exact_duplicate_sets(rows),
            "near_duplicate_candidates": len(candidates),
            "smoke_only": smoke, "raw_files_modified": False,
            "expert_features_for_oracle_only": True, "visual_review": "Pending human review",
            "python": platform.python_version(), "numpy": np.__version__,
            "config_sha256": sha_file(out / "config.resolved.json"),
            "script_sha256": sha_file(__file__)}


def prepare(config, out, limit=0):
    """Prepare every photo in the inventory. With limit, prepare a small test sample instead;
    its files start with smoke_ and cannot be split."""
    smoke = bool(limit)
    dest = out / ("smoke" if smoke else "prepared")
    if dest.exists():
        raise ValueError(f"{dest} already exists. Use a new output folder.")
    rows = read_csv(out / "inventory.csv")
    if smoke:
        rows = smoke_sample(rows, limit)
    dest.mkdir(parents=True)

    features, quality, previews = [], [], Counter()
    for number, row in enumerate(rows, 1):
        feature, check = prepare_photo(config, row, dest, out, previews)
        features.append(feature)
        quality.append(check)
        if number % 50 == 0:
            print(f"Prepared {number}/{len(rows)}", flush=True)

    prefix = "smoke_" if smoke else ""
    candidates = near_duplicate_candidates(rows)
    write_csv(out / f"{prefix}prepared_manifest.csv", rows)
    write_csv(out / f"{prefix}expert_measurements.csv", features)
    write_csv(out / f"{prefix}quality_review.csv", quality)
    write_csv(out / f"{prefix}near_duplicate_review.csv", candidates, REVIEW_FIELDS)
    write_json(out / f"{prefix}preparation_summary.json", preparation_summary(rows, candidates, out, smoke))
    print(f"Prepared {len(rows)} photos. Bad masks are flagged, not fixed; they still need a person to check them.",
          flush=True)
