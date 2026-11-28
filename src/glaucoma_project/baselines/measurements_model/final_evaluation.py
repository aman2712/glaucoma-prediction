"""Score the frozen measurement_baseline on the CHAKSU test set and on PAPILA. `make measurement_baseline` re-runs it
into a new dated folder under runs/reproduce/ and prints the AUCs."""
from datetime import datetime

import joblib
import pandas as pd
import torch
import yaml

from glaucoma_project import REPO_ROOT
from glaucoma_project.baselines.measurements_model.classification.baseline import labelled
from glaucoma_project.baselines.measurements_model.measurements.extract import measure_split
from glaucoma_project.baselines.measurements_model.segmentation.predict import load_model, predict_dataset
from glaucoma_project.shared.data import SegmentationDataset
from glaucoma_project.shared.evaluation.classification import evaluate
from glaucoma_project.shared.evaluation.metrics import agreement, dice
from glaucoma_project.shared.freeze import read_record
from glaucoma_project.shared.runtime import pick_device

TEST_SPLITS = ("in_domain_test", "external_test")
SOURCES = ("predicted", "expert")


def classification_tables(measurements, classifiers, config):
    """Metrics at the frozen cutoff for each test set and mask source. Also: the vertical ratio on
    its own (no model), and on PAPILA a second run that counts 'suspect' eyes as glaucoma."""
    features = config["features"]
    n = config["n_bootstrap"]
    seed = config["seed"]
    tables = []
    scores = []
    for split in TEST_SPLITS:
        for source in SOURCES:
            part = measurements[(measurements.split == split) & (measurements.source == source)]
            frozen = classifiers[source]
            versions = {"main": labelled(part)}
            if split == "external_test":
                versions["suspects counted as glaucoma"] = part.assign(binary_label=part.binary_label.fillna(1))
            for version, data in versions.items():
                score = frozen["model"].predict_proba(data[features])[:, 1]
                table = evaluate(data.binary_label, score, frozen["threshold"], n, seed)
                table = table.assign(split=split, source=source, analysis=version, n=len(data),
                                     positives=int(data.binary_label.sum()))
                tables.append(table.reset_index(names="metric"))
                if version == "main":
                    scores.append(data[["image_id", "split", "source", "binary_label"]].assign(score=score))

        # the vertical ratio alone, as a reference
        predicted = measurements[(measurements.split == split) & (measurements.source == "predicted")]
        data = labelled(predicted).dropna(subset=["vcdr"])
        table = evaluate(data.binary_label, data.vcdr, 0.5, n, seed).loc[["auc"]]
        table = table.assign(split=split, source="vcdr only (no model)", analysis="main", n=len(data),
                             positives=int(data.binary_label.sum()))
        tables.append(table.reset_index(names="metric"))
    return pd.concat(tables, ignore_index=True), pd.concat(scores, ignore_index=True)


def segmentation_table(model, measurements):
    """Dice against the expert masks, and how well the predicted ratios agree with the expert ratios."""
    rows = []
    for split in TEST_SPLITS:
        dataset = SegmentationDataset(split)
        expert_masks = torch.stack([dataset[i]["mask"] for i in range(len(dataset))])
        scores = dice(predict_dataset(model, dataset), expert_masks).mean(dim=0)
        row = {"split": split, "dice_disc": scores[0].item(), "dice_cup": scores[1].item()}

        part = measurements[measurements.split == split]
        predicted = part[part.source == "predicted"].set_index("image_id")
        expert = part[part.source == "expert"].set_index("image_id")
        for ratio in ["vcdr", "hcdr", "area_cdr"]:
            result = agreement(predicted[ratio], expert[ratio])
            row[f"{ratio}_mae"] = result["mae"]
            row[f"{ratio}_pearson"] = result["pearson"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_final_evaluation(config, manifest, out_dir):
    """Load the frozen U-Net and classifiers and score both test sets. Won't run twice."""
    if (out_dir / "classification.csv").exists():
        raise FileExistsError("The final evaluation has already been run")
    files = read_record(manifest)["files"]
    weights = REPO_ROOT / files["segmentation_weights"]["path"]
    model = load_model(weights.parent, device=pick_device())
    classifiers = {source: joblib.load(REPO_ROOT / files[f"classifier_{source}"]["path"]) for source in SOURCES}

    measurements = pd.concat([measure_split(split, source, model) for split in TEST_SPLITS for source in SOURCES])
    classification, scores = classification_tables(measurements, classifiers, config)
    segmentation = segmentation_table(model, measurements)

    out_dir.mkdir(parents=True, exist_ok=True)
    measurements.to_csv(out_dir / "measurements_test.csv", index=False)
    scores.to_csv(out_dir / "scores.csv", index=False)
    segmentation.to_csv(out_dir / "segmentation.csv", index=False)
    classification.to_csv(out_dir / "classification.csv", index=False)
    return {"classification": classification, "segmentation": segmentation}


if __name__ == "__main__":
    settings = yaml.safe_load((REPO_ROOT / "configs" / "measurement_baseline.yaml").read_text())
    record = REPO_ROOT / "docs" / "frozen_measurement_baseline.json"
    out = REPO_ROOT / "runs" / "reproduce" / f"measurement_baseline_{datetime.now():%Y%m%d_%H%M%S}"
    tables = run_final_evaluation(settings, record, out)["classification"]
    auc = tables[(tables.metric == "auc") & (tables.analysis == "main")]
    print(auc[["split", "source", "value", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print("Saved to", out)
