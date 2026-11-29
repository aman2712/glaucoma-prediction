import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from glaucoma_project.family3_fusion_measurement import robust_study as rs
from glaucoma_project.family3_fusion_measurement.adapt import adapt_batchnorm
from glaucoma_project.shared.data import SegmentationDataset
from glaucoma_project.shared.data.segmentation import rescale, segmentation_rows

SIZE = 64
CPU = torch.device("cpu")
torch.set_num_threads(2)


def image_and_mask(size=SIZE):
    image = torch.rand(3, size, size)
    mask = torch.zeros(2, size, size)
    mask[:, 16:48, 16:48] = 1
    return image, mask


def test_a_zoom_of_one_changes_nothing():
    image, mask = image_and_mask()
    new_image, new_mask = rescale(image, mask, 1.0, (0.3, 0.7))
    torch.testing.assert_close(new_image, image)
    assert torch.equal(new_mask, mask)


@pytest.mark.parametrize("factor", [0.6, 1.0, 1.6])
def test_zooming_keeps_the_size_and_a_0_or_1_mask(factor):
    image, mask = image_and_mask()
    new_image, new_mask = rescale(image, mask, factor, (0.5, 0.5))
    assert new_image.shape == image.shape
    assert new_mask.shape == mask.shape
    assert set(new_mask.unique().tolist()) <= {0.0, 1.0}


def test_zooming_out_pads_with_black_and_shrinks_the_mask():
    image, mask = image_and_mask()
    new_image, new_mask = rescale(torch.ones_like(image), mask, 0.5, (0.0, 0.0))
    assert new_image[:, SIZE // 2:, SIZE // 2:].sum() == 0  # the picture sits in the top-left corner
    assert 0 < new_mask.sum() < mask.sum()


def test_zooming_in_grows_the_mask():
    image, mask = image_and_mask()
    _, new_mask = rescale(image, mask, 1.5, (0.5, 0.5))
    assert new_mask.sum() > mask.sum()


def write_rows(root, rows):
    """A tiny dataset with photos, masks and a split table. rows are (image_id, camera, split).
    Other test files use this too."""
    (root / "splits").mkdir(exist_ok=True)
    records = []
    for index, (image_id, camera, split) in enumerate(rows):
        photo = np.full((SIZE, SIZE, 3), 100 + 5 * index, np.uint8)  # each photo a slightly different grey
        disc = np.zeros((SIZE, SIZE), np.uint8)
        disc[16:48, 8:40] = 255
        disc[24:40, 16:32] = 255
        cup = np.zeros((SIZE, SIZE), np.uint8)
        cup[24:40, 16:32] = 255
        Image.fromarray(photo).save(root / f"image_{image_id}.png")
        Image.fromarray(disc).save(root / f"disc_{image_id}.png")
        Image.fromarray(cup).save(root / f"cup_{image_id}.png")
        records.append({"image_id": image_id, "dataset": "chaksu", "camera": camera, "split": split,
                        "segmentation_eligible": 1, "segmentation_image": f"image_{image_id}.png",
                        "disc_mask": f"disc_{image_id}.png", "cup_mask": f"cup_{image_id}.png"})
    pd.DataFrame(records).to_csv(root / "splits" / "all.csv", index=False)
    return root / "splits"


ROWS = [("r1", "Remidio", "train"), ("r2", "Remidio", "train"), ("b1", "Bosch", "train"),
        ("rv", "Remidio", "validation"), ("fv", "Forus", "validation"), ("t1", "Remidio", "in_domain_test")]


def test_the_robust_profile_gives_valid_items_and_an_unknown_profile_is_refused(tmp_path):
    splits = write_rows(tmp_path, ROWS)
    dataset = SegmentationDataset("train", tmp_path, augment=True, splits_dir=splits, profile="robust")
    for _ in range(20):
        item = dataset[0]
        assert 0 <= item["image"].min()
        assert item["image"].max() <= 1
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
    with pytest.raises(ValueError, match="profile"):
        SegmentationDataset("train", tmp_path, splits_dir=splits, profile="wild")


def test_a_dataset_can_be_made_from_chosen_rows(tmp_path):
    splits = write_rows(tmp_path, ROWS)
    rows = segmentation_rows("train", splits)
    dataset = SegmentationDataset(None, tmp_path, rows=rows[rows.camera == "Bosch"])
    assert [dataset[i]["image_id"] for i in range(len(dataset))] == ["b1"]


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)

    def forward(self, image):
        return self.norm(self.conv(image))


def loader_of(images):
    return DataLoader([{"image": image} for image in images], batch_size=2)


def test_adaptation_changes_only_the_statistics_and_only_in_the_copy():
    torch.manual_seed(0)
    model = TinyNet().eval()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    target = loader_of([torch.rand(3, 8, 8) * 0.2 + 0.7 for _ in range(6)])  # brighter than the training data
    adapted = adapt_batchnorm(model, target, CPU)
    after = adapted.state_dict()
    original = model.state_dict()

    assert not adapted.training
    assert not torch.allclose(after["norm.running_mean"], before["norm.running_mean"])
    for name in ["conv.weight", "conv.bias", "norm.weight", "norm.bias"]:
        assert torch.equal(after[name], before[name])  # the weights don't change
    for name in before:
        assert torch.equal(original[name], before[name])  # the original model doesn't change
    expected = torch.cat([model.conv(batch["image"]) for batch in target]).mean(dim=(0, 2, 3))
    torch.testing.assert_close(after["norm.running_mean"], expected, atol=1e-5, rtol=1e-4)


def test_adaptation_refuses_an_empty_loader():
    with pytest.raises(ValueError, match="no images"):
        adapt_batchnorm(TinyNet(), loader_of([]), CPU)


def test_the_gate_trains_on_one_camera_and_scores_the_others(tmp_path):
    gate = rs.gate_rows("Remidio", write_rows(tmp_path, ROWS))
    assert set(gate.train.camera) == {"Remidio"}
    assert set(gate.validation.camera) == {"Remidio"}
    assert sorted(gate.shifted.image_id) == ["b1", "fv"]
    used = set(gate.train.image_id) | set(gate.validation.image_id) | set(gate.shifted.image_id)
    assert "t1" not in used  # the test photo is never used


def make_study(tmp_path):
    base = {"encoder": "resnet18", "pretrained": False, "epochs": 1, "batch_size": 2, "learning_rate": 1e-3,
            "weight_decay": 1e-4, "num_workers": 0, "seed": 0}
    variant = {**base, "run_name": "robust_unet", "augment_profile": "robust", "adapt": True}
    baseline = {**base, "run_name": "baseline", "augment_profile": "standard", "adapt": False}
    (tmp_path / "variant.yaml").write_text(yaml.safe_dump(variant))
    (tmp_path / "baseline.yaml").write_text(yaml.safe_dump(baseline))
    return {"name": "robust_segmentation", "variant_config": str(tmp_path / "variant.yaml"),
            "baseline_config": str(tmp_path / "baseline.yaml"), "gate_seeds": [1, 2], "source_camera": "Remidio",
            "runs_dir": str(tmp_path / "runs"), "max_remidio_loss": 0.01}


def test_gate_jobs_list_the_variant_then_the_baseline_for_each_seed(tmp_path):
    assert rs.gate_jobs(make_study(tmp_path)) == [("variant", 1), ("variant", 2), ("baseline", 1), ("baseline", 2)]


def test_a_gate_run_writes_scores_and_never_reuses_a_folder(tmp_path):
    study = make_study(tmp_path)
    gate = rs.gate_rows("Remidio", write_rows(tmp_path, ROWS))
    folder = rs.run_gate(study, "variant", 1, gate, tmp_path, CPU)
    scores = json.loads((folder / "scores.json").read_text())
    assert set(scores) == {"remidio_validation", "shifted", "shifted_without_adabn"}
    assert set(scores["shifted"]) == {"disc", "cup"}
    baseline = rs.run_gate(study, "baseline", 1, gate, tmp_path, CPU)
    assert set(json.loads((baseline / "scores.json").read_text())) == {"remidio_validation", "shifted"}
    with pytest.raises(FileExistsError):
        rs.run_gate(study, "variant", 1, gate, tmp_path, CPU)


def write_gate_scores(study, arm, seed, validation, shifted):
    folder = rs.runs_directory(study) / "gate" / f"{arm}_seed{seed}"
    folder.mkdir(parents=True)
    scores = {"remidio_validation": {"disc": validation, "cup": validation}, "shifted": {"disc": shifted, "cup": shifted}}
    (folder / "scores.json").write_text(json.dumps(scores))


def test_passing_needs_higher_dice_on_new_cameras_and_a_small_loss_on_the_source(tmp_path):
    study = make_study(tmp_path)
    for seed in study["gate_seeds"]:
        write_gate_scores(study, "baseline", seed, 0.90, 0.70)
        write_gate_scores(study, "variant", seed, 0.895, 0.75)
    verdict = rs.gate_verdict(study)
    assert verdict["variant"]["shifted_dice"] == pytest.approx(0.75)
    assert verdict["passes"]


def test_losing_too_much_on_the_source_camera_fails_the_gate(tmp_path):
    study = make_study(tmp_path)
    for seed in study["gate_seeds"]:
        write_gate_scores(study, "baseline", seed, 0.90, 0.70)
        write_gate_scores(study, "variant", seed, 0.88, 0.75)
    assert not rs.gate_verdict(study)["passes"]


def test_no_gain_on_the_new_cameras_fails_the_gate(tmp_path):
    study = make_study(tmp_path)
    for seed in study["gate_seeds"]:
        write_gate_scores(study, "baseline", seed, 0.90, 0.70)
        write_gate_scores(study, "variant", seed, 0.90, 0.70)
    assert not rs.gate_verdict(study)["passes"]
