import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from glaucoma_project.family2_anatomy_guided import anatomy_summary
from glaucoma_project.family2_anatomy_guided.anatomy_cnn import (AnatomyModel, anatomy_targets, combined_loss,
                                                                 mask_path, ratios_from_masks)
from glaucoma_project.family2_anatomy_guided.anatomy_study import (load_experiment, make_loader, run_epoch,
                                                                   train_experiment)

torch.set_num_threads(1)
CPU = torch.device("cpu")
EXPERIMENTS = ["resnet_reference", "last_block", "efficientnet", "ratio_head", "ratio_fusion", "strong_colour"]


def make_parts(root):
    """8 train and 8 validation photos of random noise, each with a disc and a cup mask.
    The first photo of each split has no usable masks."""
    rng = np.random.default_rng(9)
    parts = {}
    for split in ["train", "validation"]:
        records = []
        for i in range(8):
            image_id = f"{split}_{i}"
            folder = root / image_id
            folder.mkdir()
            Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)).save(folder / "image_224.png")
            disc = np.zeros((64, 64), dtype=np.uint8)
            disc[8:56, 8:56] = 255
            cup = np.zeros_like(disc)
            cup[20:44, 20:44] = 255
            Image.fromarray(disc).save(folder / "disc.png")
            Image.fromarray(cup).save(folder / "cup.png")
            records.append({"image_id": image_id, "split": split, "binary_label": i % 2,
                            "classification_image": f"{image_id}/image_224.png",
                            "segmentation_eligible": "0" if i == 0 else "1",
                            "disc_mask": f"{image_id}/disc.png", "cup_mask": f"{image_id}/cup.png",
                            "dataset": "chaksu", "camera": "Synthetic", "patient_id": "", "analysis_group": image_id})
        parts[split] = pd.DataFrame(records)
    return parts


def test_ratios_of_known_masks_and_invalid_masks():
    disc = np.ones((8, 10))
    cup = np.zeros((8, 10))
    cup[2:6, 2:7] = 1
    np.testing.assert_allclose(ratios_from_masks(disc, cup), [0.5, 0.5, 0.25])
    with pytest.raises(ValueError):
        ratios_from_masks(disc, np.zeros_like(disc))  # no cup
    with pytest.raises(ValueError):
        ratios_from_masks(cup, disc)  # cup bigger than the disc


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_every_experiment_gives_one_logit_and_ratios_only_with_the_ratio_head(experiment):
    config = load_experiment(experiment, 2440)
    model = AnatomyModel(config, pretrained=False).eval()
    with torch.no_grad():
        logits, ratios = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2,)
    assert (ratios is not None) == config["auxiliary"]
    if ratios is not None:
        assert ((ratios >= 0) & (ratios <= 1)).all()


def test_partial_fine_tuning_trains_only_layer4_and_batch_norm_stays_fixed():
    model = AnatomyModel(load_experiment("last_block", 2440), pretrained=False)
    model.set_phase(head_only=True)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model.set_phase(head_only=False)
    for name, parameter in model.backbone.named_parameters():
        assert parameter.requires_grad == name.startswith("layer4.")
    batch_norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert all(not m.training for m in batch_norms)


def test_paired_experiments_start_from_the_same_heads():
    models = {e: AnatomyModel(load_experiment(e, 2440), pretrained=False) for e in ["resnet_reference", "ratio_head", "ratio_fusion"]}
    torch.testing.assert_close(models["resnet_reference"].classifier.weight, models["ratio_head"].classifier.weight)
    torch.testing.assert_close(models["ratio_head"].anatomy.weight, models["ratio_fusion"].anatomy.weight)


def test_a_photo_without_masks_gets_no_ratio_loss():
    labels = torch.tensor([0.0, 1.0])
    logits = torch.tensor([0.1, 0.2], requires_grad=True)
    ratios = torch.tensor([[0.2, 0.3, 0.4], [0.6, 0.7, 0.8]], requires_grad=True)
    total, _, _ = combined_loss(logits, ratios, labels, torch.zeros(2, 3), torch.tensor([True, False]), 0.5)
    total.backward()
    assert float(ratios.grad[1].abs().sum()) == 0.0
    assert float(ratios.grad[0].abs().sum()) > 0.0


def test_test_photos_are_refused(tmp_path):
    rows = pd.DataFrame([{"split": "external_test"}])
    with pytest.raises(ValueError):
        make_loader(rows, tmp_path, load_experiment("resnet_reference", 2440), False, {})
    with pytest.raises(ValueError):
        anatomy_targets(rows, tmp_path)


def test_a_mask_path_outside_the_data_folder_is_refused(tmp_path):
    with pytest.raises(ValueError):
        mask_path(tmp_path, "../../private.png")


@pytest.mark.parametrize("experiment", ["resnet_reference", "ratio_fusion"])
def test_a_short_run_trains_reloads_and_never_reuses_its_folder(tmp_path, experiment):
    parts = make_parts(tmp_path)
    config = load_experiment(experiment, 2440)
    config.update(epochs=2, warmup_epochs=1, batch_size=4)
    out = tmp_path / experiment
    summary = train_experiment(config, parts, tmp_path, out, CPU, pretrained=False)
    assert summary["pretrained"] is False
    assert summary["best_epoch"] == 2
    saved = pd.read_csv(out / "validation_predictions.csv")
    assert len(saved) == 8

    checkpoint = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    reloaded = AnatomyModel(config, pretrained=False)
    reloaded.load_state_dict(checkpoint["model_state"])
    _, predictions = run_epoch(reloaded, make_loader(parts["validation"], tmp_path, config, False, {}), CPU)
    np.testing.assert_allclose(predictions.probability, saved.probability, rtol=0, atol=1e-7)
    if experiment == "ratio_fusion":
        assert json.loads((out / "validation_anatomy_mae.json").read_text())["n"] == 7  # one photo has no masks
    with pytest.raises(FileExistsError):
        train_experiment(config, parts, tmp_path, out, CPU, pretrained=False)


def write_summary(folder, experiment, seed, pretrained):
    folder.mkdir()
    metrics = {m: 0.5 for m in anatomy_summary.METRICS}
    summary = {"config": load_experiment(experiment, seed), "pretrained": pretrained, "metrics": metrics,
               "best_epoch": 8, "threshold": 0.1}
    (folder / "summary.json").write_text(json.dumps(summary))


def test_the_summary_skips_test_runs_and_refuses_duplicate_seeds(tmp_path):
    for i, (experiment, seed, pretrained) in enumerate([("resnet_reference", 2440, True), ("resnet_reference", 2441, True),
                                                         ("resnet_reference", 2442, True), ("ratio_fusion", 2440, False)]):
        write_summary(tmp_path / str(i), experiment, seed, pretrained)
    runs, experiments, _ = anatomy_summary.summarize(tmp_path)
    assert len(runs) == 3
    assert experiments.iloc[0].complete_three_seed_comparison
    assert experiments.iloc[0].auroc_sd == 0

    write_summary(tmp_path / "duplicate", "resnet_reference", 2440, True)
    with pytest.raises(ValueError):
        anatomy_summary.summarize(tmp_path)
    selected, _, _ = anatomy_summary.summarize(tmp_path, ["0", "1", "2"])
    assert len(selected) == 3
    with pytest.raises(ValueError):
        anatomy_summary.summarize(tmp_path, ["missing"])
    with pytest.raises(ValueError):
        anatomy_summary.summarize(tmp_path, ["0", "0"])
