import torch

from glaucoma_project.baselines.measurements_model.segmentation import DiscCupUNet
from glaucoma_project.baselines.measurements_model.segmentation.losses import DiceBCELoss
from glaucoma_project.shared.evaluation.metrics import dice, iou


def test_model_output_shape():
    model = DiscCupUNet("resnet18", pretrained=False).eval()
    assert model(torch.rand(2, 3, 64, 64)).shape == (2, 2, 64, 64)


def test_dice_and_iou_on_known_masks():
    target = torch.zeros(1, 2, 4, 4)
    target[:, :, :2] = 1  # 8 pixels per channel
    half = torch.zeros(1, 2, 4, 4)
    half[:, :, :1] = 1  # 4 pixels, all inside the target
    empty = torch.zeros(1, 2, 4, 4)
    assert torch.allclose(dice(target, target), torch.ones(1, 2))
    assert torch.allclose(dice(half, target), torch.full((1, 2), 2 * 4 / (4 + 8)), atol=1e-4)
    assert torch.allclose(iou(half, target), torch.full((1, 2), 0.5), atol=1e-4)
    assert torch.allclose(dice(empty, empty), torch.ones(1, 2))  # two empty masks count as a match


def test_loss_is_low_for_right_logits_and_high_for_wrong_ones():
    target = (torch.rand(2, 2, 8, 8) > 0.5).float()
    right = (target * 2 - 1) * 20  # very confident and correct
    assert DiceBCELoss()(right, target) < 0.01
    assert DiceBCELoss()(-right, target) > 1
