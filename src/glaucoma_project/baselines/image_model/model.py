"""CNNs with one output (the glaucoma logit), and loading a saved checkpoint."""
import timm
import torch
from torch import nn
from torchvision import models

ARCHITECTURES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}
DINOV2 = "dinov2_vitb14"
DINOV2_WEIGHTS = "vit_base_patch14_dinov2.lvd142m"  # public DINOv2 weights, trained on natural images only
ARCHITECTURES[DINOV2] = (None, DINOV2_WEIGHTS)
INPUT_SIZE = 224
UNTRAINED = "NONE_TEST_ONLY"  # marks a model without pretrained weights; only used in tests


class ResNetWithMeasurements(nn.Module):
    """A ResNet whose image features are joined to a few (already scaled) measurements before the
    last layer. This is the combined arm of ratio_inputs. Call it as model(images, measurements)."""

    def __init__(self, backbone, n_measurements):
        super().__init__()
        self.head = nn.Linear(backbone.fc.in_features + n_measurements, 1)
        backbone.fc = nn.Identity()
        self.backbone = backbone

    def forward(self, images, measurements):
        features = self.backbone(images)
        return self.head(torch.cat([features, measurements], dim=1))


def build_model(name, pretrained=True, n_measurements=0):
    """The network with its last layer replaced by a single output. With n_measurements > 0 (ResNets
    only) the last layer also gets the measurements. Returns (model, name of the weights used).
    If the pretrained weights can't be downloaded this fails; it never quietly uses random weights."""
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}; choose from {sorted(ARCHITECTURES)}")
    builder, weights = ARCHITECTURES[name]
    weights_name = str(weights) if pretrained else UNTRAINED

    if name == DINOV2:
        if n_measurements:
            raise ValueError("Measurements can only be added to a ResNet")
        model = timm.create_model(DINOV2_WEIGHTS, pretrained=pretrained, num_classes=1, img_size=INPUT_SIZE)
        return model, weights_name

    model = builder(weights=weights if pretrained else None)
    if n_measurements:
        if not isinstance(model, models.ResNet):
            raise ValueError("Measurements can only be added to a ResNet")
        model = ResNetWithMeasurements(model, n_measurements)
    elif isinstance(model, models.ResNet):
        model.fc = nn.Linear(model.fc.in_features, 1)
    else:  # EfficientNet
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model, weights_name


def head_parameters(model):
    """The weights of the last layer. Everything else is the pretrained backbone."""
    if isinstance(model, (ResNetWithMeasurements, timm.models.VisionTransformer)):
        head = model.head
    elif isinstance(model, models.ResNet):
        head = model.fc
    else:
        head = model.classifier
    return list(head.parameters())


def restore_model(path, device):
    """Load a checkpoint saved by train.fit. Returns (model ready to predict, checkpoint dict)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model, _ = build_model(config["model_name"], pretrained=False,
                           n_measurements=len(config.get("measurement_columns", [])))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint
