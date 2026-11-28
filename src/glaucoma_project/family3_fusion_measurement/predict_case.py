"""Score one photo with the main model (robust_segmentation), for the live demo.

    make predict CASE=papila_Topcon_RET042OS
    make failure_case

Prints the photo's cup-to-disc ratios, its score, the decision at the frozen threshold and the
true label, and saves the photo with the expert's and the model's outlines to
runs/demo/<case>.png. failure_case picks its photo by a fixed rule (see worst_missed_glaucoma).
As in the frozen evaluation, the network first re-estimates its batch-norm statistics on the
photos of the case's split (no labels or masks are read for that).
"""
import argparse
import math

import joblib
import pandas as pd
import yaml
from matplotlib.figure import Figure

from glaucoma_project import COMMON_SPLIT_DIR, PREPARED_ROOT, REPO_ROOT
from glaucoma_project.baselines.measurements_model.measurements.cdr import measure
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_masks
from glaucoma_project.family1_image_classifier.variant_study import arm_config, load_study, runs_directory
from glaucoma_project.family3_fusion_measurement.adapt import adapt_batchnorm
from glaucoma_project.family3_fusion_measurement.robust_final import manifest_path
from glaucoma_project.shared.data.segmentation import SegmentationDataset, make_loader, segmentation_rows
from glaucoma_project.shared.freeze import read_record
from glaucoma_project.shared.runtime import pick_device
from glaucoma_project.shared.visualization import overlay

STUDY = REPO_ROOT / "configs" / "robust_segmentation.yaml"
DEMO_DIR = REPO_ROOT / "runs" / "demo"
SPLIT_NAMES = {"train": "CHAKSU train (the model learned from it)",
               "validation": "CHAKSU validation (used to pick settings)",
               "in_domain_test": "CHAKSU test", "external_test": "PAPILA test"}


def find_case(image_id, splits_dir=COMMON_SPLIT_DIR):
    """The case's row in the common split. Only photos with usable expert outlines are scored by
    this model, as in its frozen evaluation."""
    table = pd.read_csv(splits_dir / "all.csv")
    match = table[table.image_id == image_id]
    if match.empty:
        examples = ", ".join(table[table.split == "external_test"].image_id.head(3))
        raise ValueError(f"No photo called {image_id!r} in splits/all.csv. IDs look like: {examples}")
    row = match.iloc[0]
    if row.split not in SPLIT_NAMES:
        raise ValueError(f"{image_id} was left out of the split ({row.split}), so it has no result")
    if row.segmentation_eligible != 1:
        raise ValueError(f"{image_id} has no usable expert outline, so this model's evaluation skipped it")
    return row


def frozen_model(study, device):
    """The frozen U-Net and classifier, read from the paths in the frozen record."""
    files = read_record(manifest_path(study))["files"]
    config = arm_config(study, "variant", study["final_seed"])
    weights = REPO_ROOT / files["segmentation_weights"]["path"]
    model = load_model(weights.parent, config["encoder"], device)
    classifier = joblib.load(REPO_ROOT / files["classifier"]["path"])
    return model, classifier, config


def adapt_to_split(model, split, config, root, splits_dir, device):
    loader = make_loader(None, config["batch_size"], root, config["num_workers"], training=False,
                         splits_dir=splits_dir, rows=segmentation_rows(split, splits_dir))
    return adapt_batchnorm(model, loader, device)


def recorded_score(study, image_id):
    """The case's score in the frozen test run, if it is a scored test photo."""
    path = runs_directory(study) / "test" / "scores.csv"
    if not path.is_file():
        return None
    scores = pd.read_csv(path)
    match = scores[scores.image_id == image_id]
    return None if match.empty else float(match.score.iloc[0])


def worst_missed_glaucoma(study):
    """The failure case, chosen by a rule rather than by hand: the PAPILA glaucoma eye that the
    frozen test run scored lowest, which is the model's most confident miss."""
    scores = pd.read_csv(runs_directory(study) / "test" / "scores.csv")
    missed = scores[(scores.split == "external_test") & (scores.binary_label == 1)]
    return missed.sort_values("score").image_id.iloc[0]


def predict_case(image_id, root=PREPARED_ROOT, device=None, splits_dir=COMMON_SPLIT_DIR, study=None):
    """Everything the report and the picture need for one photo."""
    device = device or pick_device()
    study = study or load_study(STUDY)
    row = find_case(image_id, splits_dir)
    model, classifier, config = frozen_model(study, device)
    model = adapt_to_split(model, row.split, config, root, splits_dir, device)

    item = SegmentationDataset(None, root, rows=row.to_frame().T)[0]
    predicted = predict_masks(model, item["image"][None])[0]
    ratios = measure(predicted[0].numpy(), predicted[1].numpy())
    features = yaml.safe_load((REPO_ROOT / study["classifier_config"]).read_text())["features"]
    score = float(classifier["model"].predict_proba(pd.DataFrame([ratios])[features])[:, 1][0])
    return {"row": row, "item": item, "predicted": predicted, "ratios": ratios,
            "expert_ratios": measure(item["mask"][0].numpy(), item["mask"][1].numpy()),
            "score": score, "threshold": classifier["threshold"],
            "recorded_score": recorded_score(study, image_id)}


def label_text(label):
    if pd.isna(label):
        return "suspect (no label; left out of the results)"
    return "glaucoma" if label == 1 else "healthy"


def ratio_text(ratios):
    if math.isnan(ratios["vcdr"]):
        return "no disc found"
    return f"vertical {ratios['vcdr']:.2f}, horizontal {ratios['hcdr']:.2f}, area {ratios['area_cdr']:.2f}"


def report(result):
    """The printed summary of one case."""
    row = result["row"]
    flagged = result["score"] >= result["threshold"]
    lines = [f"Case        {row.image_id}",
             f"Split       {SPLIT_NAMES[row.split]}, camera {row.camera}",
             f"Ratios      {ratio_text(result['ratios'])}",
             f"  experts   {ratio_text(result['expert_ratios'])}",
             f"Score       {result['score']:.3f} (threshold {result['threshold']:.3f})",
             f"Decision    {'glaucoma suspect' if flagged else 'not flagged'}",
             f"True label  {label_text(row.binary_label)}"]
    if not pd.isna(row.binary_label):
        lines.append(f"Result      {'correct' if flagged == (row.binary_label == 1) else 'WRONG'}")
    if result["recorded_score"] is not None:
        lines.append(f"Recorded    {result['recorded_score']:.3f} in the frozen test run")
    return "\n".join(lines)


def save_picture(result, path):
    """The photo twice: the expert's outlines on the left, the model's on the right."""
    item = result["item"]
    fig = Figure(figsize=(10, 5.4))
    expert_ax, model_ax = fig.subplots(1, 2)
    expert_ax.imshow(overlay(item["image"], item["mask"]).numpy())
    model_ax.imshow(overlay(item["image"], result["predicted"].float()).numpy())
    expert_ax.set_title(f"Expert outline: {ratio_text(result['expert_ratios'])}", fontsize=9)
    model_ax.set_title(f"Model outline: {ratio_text(result['ratios'])}", fontsize=9)
    for ax in (expert_ax, model_ax):
        ax.axis("off")
    fig.suptitle(f"{item['image_id']}: score {result['score']:.3f}, label {label_text(result['row'].binary_label)}"
                 "  (disc cyan, cup yellow)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", nargs="?", help="an image_id from splits/all.csv")
    parser.add_argument("--failure-case", action="store_true",
                        help="instead, the PAPILA glaucoma eye the model scored lowest")
    args = parser.parse_args()
    if args.failure_case:
        case = worst_missed_glaucoma(load_study(STUDY))
        print("Failure case: the PAPILA glaucoma eye with the lowest recorded score\n")
    elif args.case:
        case = args.case
    else:
        parser.error("give a case ID, or --failure-case")
    result = predict_case(case)
    print(report(result))
    print(f"Picture     {save_picture(result, DEMO_DIR / f'{case}.png').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
