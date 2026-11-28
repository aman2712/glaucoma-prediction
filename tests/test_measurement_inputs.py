import numpy as np
import pandas as pd
import pytest
import torch

from glaucoma_project.baselines.image_model.develop import develop
from glaucoma_project.baselines.image_model.model import build_model, head_parameters, restore_model
from glaucoma_project.shared.data.classification import FundusDataset
from glaucoma_project.shared.data.measurement_inputs import apply_scaler, attach_measurements, fit_scaler

COLUMNS = ["vcdr", "hcdr", "area_cdr"]
CONFIG = {"run_name": "combined", "model_name": "resnet18", "pretrained": False, "seed": 2440, "batch_size": 8,
          "epochs": 3, "warmup_epochs": 1, "patience": 2, "head_lr": 1e-3, "backbone_lr": 1e-4,
          "weight_decay": 1e-4, "augment": False, "target_sensitivity": 0.9, "n_bootstrap": 20,
          "measurement_columns": COLUMNS}


def make_table(n=6):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"image_id": [f"i{k}" for k in range(n)], "binary_label": [k % 2 for k in range(n)],
                         **{c: rng.uniform(0.2, 0.8, n) for c in COLUMNS}})


def test_empty_text_cells_become_missing_values():
    rows = make_table()
    measured = make_table().astype({c: object for c in COLUMNS})
    measured.loc[1, "vcdr"] = ""
    joined = attach_measurements(rows[["image_id", "binary_label"]], measured, COLUMNS)
    assert joined.vcdr.dtype == float
    assert joined.vcdr.isna().tolist() == [False, True, False, False, False, False]


def test_the_scaler_uses_training_numbers_and_fills_gaps_with_the_median():
    train = make_table()
    train.loc[0, "vcdr"] = np.nan
    scaler = fit_scaler(train, COLUMNS)
    scaled = apply_scaler(train, scaler)
    assert scaled.vcdr.isna().sum() == 0
    assert np.allclose(scaled[COLUMNS].mean(), 0, atol=1e-9)
    assert np.allclose(scaled[COLUMNS].std(ddof=0), 1)

    # new rows are scaled with the training numbers, not refitted
    new = make_table(3).assign(vcdr=[np.nan, 0.5, 0.5])
    expected = (np.array([scaler["median"][0], 0.5]) - scaler["mean"][0]) / scaler["std"][0]
    assert np.allclose(apply_scaler(new, scaler).vcdr[:2], expected)


def test_attach_checks_coverage_labels_and_duplicates():
    rows = make_table()
    measured = make_table()
    assert len(attach_measurements(rows[["image_id", "binary_label"]], measured, COLUMNS)) == 6
    with pytest.raises(ValueError, match="have no measurements"):
        attach_measurements(rows, measured.iloc[1:], COLUMNS)
    with pytest.raises(ValueError, match="labels don.t match"):
        attach_measurements(rows, measured.assign(binary_label=1 - measured.binary_label), COLUMNS)
    with pytest.raises(ValueError, match="Duplicate"):
        attach_measurements(rows, pd.concat([measured, measured]), COLUMNS)


def test_a_model_with_measurements_uses_them():
    model, _ = build_model("resnet18", pretrained=False, n_measurements=3)
    images = torch.zeros(2, 3, 224, 224)
    model.eval()
    with torch.inference_mode():
        assert model(images, torch.zeros(2, 3)).shape == (2, 1)
        assert not torch.allclose(model(images, torch.zeros(2, 3)), model(images, torch.ones(2, 3)))
    assert model.head.in_features == 515  # 512 image features + 3 ratios
    assert len(head_parameters(model)) == 2
    with pytest.raises(ValueError, match="only be added to a ResNet"):
        build_model("efficientnet_b0", pretrained=False, n_measurements=3)


def test_the_dataset_gives_the_image_and_the_measurements_together(export):
    root, rows = export
    rows = rows[rows.split == "train"]
    rows = rows.assign(binary_label=rows.binary_label.astype(int), **{c: 0.5 for c in COLUMNS})
    (image, measures), label, image_id = FundusDataset(rows, root, measurement_columns=COLUMNS)[0]
    assert image.shape == (3, 224, 224)
    assert measures.tolist() == [0.5, 0.5, 0.5]


@pytest.mark.filterwarnings("ignore:Software test only")
def test_developing_with_measurements_saves_the_scaler(export, common_split, tmp_path):
    root, rows = export
    path = tmp_path / "measurements.csv"
    rows[["image_id", "binary_label"]].assign(**{c: np.linspace(0.2, 0.8, len(rows)) for c in COLUMNS}).to_csv(
        path, index=False)
    run = develop(CONFIG, root=root, runs_dir=tmp_path / "runs", splits_dir=common_split, measurements=path)
    model, checkpoint = restore_model(run / "best.pt", torch.device("cpu"))
    assert checkpoint["measurement_scaler"]["columns"] == COLUMNS
    assert model.head.in_features == 515
    assert "logit" in pd.read_csv(run / "validation_predictions.csv").columns
    with pytest.raises(ValueError, match="go together"):
        develop({**CONFIG, "run_name": "other"}, root=root, runs_dir=tmp_path / "runs", splits_dir=common_split)
