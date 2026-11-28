import segmentation_models_pytorch as smp
import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DiscCupUNet(nn.Module):
    """U-Net with a ResNet encoder. Input: RGB photos with values 0 to 1. Output: (N, 2, H, W)
    logits, channel 0 for the disc and channel 1 for the cup.

    With classify=True there is also a glaucoma output from the encoder (used by multitask), and the
    model returns (mask logits, glaucoma logit).
    """

    def __init__(self, encoder="resnet34", pretrained=True, classify=False):
        super().__init__()
        weights = "imagenet" if pretrained else None
        glaucoma_head = {"pooling": "avg", "dropout": 0.0, "classes": 1} if classify else None
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=3, classes=2, aux_params=glaucoma_head)
        # stored with the model so the photos can go in with values 0 to 1
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        return self.net((image - self.mean) / self.std)
