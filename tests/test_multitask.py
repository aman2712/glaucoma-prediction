import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from glaucoma_project.baselines.measurements_model.segmentation.model import DiscCupUNet
from glaucoma_project.family2_anatomy_guided import multitask as mt
from glaucoma_project.family2_anatomy_guided import multitask_study as ms
from glaucoma_project.shared.data.segmentation import PhotographDataset, SegmentationDataset

from test_robust_segmentation import SIZE, write_rows

CPU = torch.device("cpu")
torch.set_num_threads(2)
CONFIG = {"encoder": "resnet18", "pretrained": False, "epochs": 2, "batch_size": 4, "learning_rate": 1e-3,
          "weight_decay": 1e-4, "num_workers": 0, "augment_profile": "standard", "seed": 0}
SPLITS = ("train", "validation", "in_domain_test", "external_test")


def labelled_rows(root, names):
    """A tiny dataset whose photos are bright for label 1 and dark for label 0."""
    splits = write_rows(root, names)
    table = pd.read_csv(splits / "all.csv")
    table["binary_label"] = [i % 2 for i in range(len(table))]
    table["analysis_group"] = table.image_id
    table["classification_eligible"] = 1
    table["patient_id"] = ""
    table["classification_image"] = table.segmentation_image
    for row in table.itertuples():
        value = 220 if row.binary_label else 60
        Image.fromarray(np.full((SIZE, SIZE, 3), value, np.uint8)).save(root / row.segmentation_image)
    table.to_csv(splits / "all.csv", index=False)
    return splits, table


def train_and_validation(n_train, n_validation):
    names = [(f"t{i}", "Remidio", "train") for i in range(n_train)]
    names += [(f"v{i}", "Remidio", "validation") for i in range(n_validation)]
    return names


def test_the_classifying_network_gives_masks_and_one_logit_per_image():
    model = DiscCupUNet("resnet18", pretrained=False, classify=True).eval()
    masks, logits = model(torch.rand(2, 3, SIZE, SIZE))
    assert masks.shape == (2, 2, SIZE, SIZE)
    assert logits.shape == (2, 1)


def test_the_plain_network_is_unchanged():
    model = DiscCupUNet("resnet18", pretrained=False).eval()
    assert model(torch.rand(1, 3, SIZE, SIZE)).shape == (1, 2, SIZE, SIZE)


def test_the_joint_loss_is_segmentation_loss_plus_glaucoma_loss():
    masks = torch.randn(3, 2, 8, 8)
    target = (torch.rand(3, 2, 8, 8) > 0.5).float()
    logit = torch.randn(3, 1)
    label = torch.tensor([1.0, 0.0, 1.0])
    glaucoma_loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.reshape(-1), label)
    expected = mt.DiceBCELoss()(masks, target) + glaucoma_loss
    torch.testing.assert_close(mt.joint_loss(masks, logit, target, label), expected)


def test_items_carry_the_label_and_photos_need_no_masks(tmp_path):
    splits, table = labelled_rows(tmp_path, [("a", "Remidio", "train"), ("b", "Remidio", "train")])
    items = SegmentationDataset("train", tmp_path, splits_dir=splits)
    assert [items[i]["label"] for i in range(2)] == [0.0, 1.0]

    table["disc_mask"] = "missing.png"
    table["cup_mask"] = "missing.png"
    photo = PhotographDataset(table, tmp_path)[1]
    assert photo["image"].shape == (3, SIZE, SIZE)
    assert photo["label"] == 1.0
    assert photo["image_id"] == "b"


def test_training_keeps_the_best_epoch_and_writes_the_history(tmp_path):
    _, table = labelled_rows(tmp_path, train_and_validation(8, 6))
    train_rows = table[table.split == "train"]
    validation_rows = table[table.split == "validation"]
    run = tmp_path / "run"
    run.mkdir()
    torch.manual_seed(0)
    model = DiscCupUNet("resnet18", pretrained=False, classify=True).to(CPU)
    train_loader = DataLoader(SegmentationDataset(None, tmp_path, augment=True, rows=train_rows), batch_size=4, shuffle=True)
    validation_loader = DataLoader(PhotographDataset(validation_rows, tmp_path), batch_size=4)

    history = mt.fit_multitask(model, train_loader, validation_loader, run, CONFIG, CPU)
    assert list(history.epoch) == [1, 2]
    assert history.validation_auroc.between(0, 1).all()
    assert (run / "best.pt").exists()
    assert (run / "history.csv").exists()
    scores = mt.predict_logits(model, validation_loader, CPU)
    assert list(scores.columns) == ["image_id", "label", "logit"]
    assert len(scores) == 6


def make_study(tmp_path):
    (tmp_path / "variant.yaml").write_text(yaml.safe_dump({**CONFIG, "run_name": "x9_multitask"}))
    (tmp_path / "baseline.yaml").write_text(yaml.safe_dump({"run_name": "p01_image_only"}))
    return {"name": "x9", "variant_config": str(tmp_path / "variant.yaml"),
            "baseline_config": str(tmp_path / "baseline.yaml"), "seeds": [1, 2], "gate_seeds": [1, 2],
            "source_camera": "Remidio", "runs_dir": str(tmp_path / "runs")}


def by_split(table):
    return {name: table[table.split == name] for name in SPLITS}


def test_training_needs_masks_but_scoring_does_not(tmp_path):
    names = [("a", "Remidio", "train"), ("b", "Remidio", "train"), ("c", "Bosch", "train"), ("v", "Remidio", "validation")]
    _, table = labelled_rows(tmp_path, names)
    table.loc[table.image_id == "b", "segmentation_eligible"] = 0
    gate = ms.gate_rows(by_split(table), "Remidio")
    assert list(ms.with_masks(gate.train).image_id) == ["a"]
    assert list(gate.shifted.image_id) == ["c"]


def test_a_gate_run_scores_the_other_cameras_and_never_reuses_a_folder(tmp_path):
    names = train_and_validation(8, 6) + [(f"b{i}", "Bosch", "train") for i in range(4)]
    _, table = labelled_rows(tmp_path, names)
    study = make_study(tmp_path)
    gate = ms.gate_rows(by_split(table), "Remidio")
    folder = ms.run_gate(study, 1, gate, tmp_path, CPU)
    scores = pd.read_csv(folder / "scores.csv")
    assert list(scores.columns) == ["image_id", "label", "logit"]
    assert sorted(scores.image_id) == ["b0", "b1", "b2", "b3"]
    with pytest.raises(FileExistsError):
        ms.run_gate(study, 1, gate, tmp_path, CPU)
