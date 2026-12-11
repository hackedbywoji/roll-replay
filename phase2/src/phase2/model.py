"""Model factory and checkpoint loading."""

import torch
from torch import nn
from torchvision import models

from .data import NUM_CLASSES

_WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
}


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """Build an image classifier with an 18-way head.

    Supported: resnet18, efficientnet_b0, mobilenet_v3_large.
    """
    if name not in _WEIGHTS:
        raise ValueError(f"unknown model {name!r}")
    weights = _WEIGHTS[name] if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 1280),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(1280, num_classes),
        )
    else:
        raise ValueError(f"unknown model {name!r}")
    return model


def load_checkpoint(path: str, device: torch.device):
    """Load a checkpoint saved by train.py / pose_baseline.py.

    Returns (model, config dict). The config records the model name, so the
    right architecture is rebuilt before loading the weights.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model_name = config.get("model", {}).get("name", "resnet18")
    if model_name == "pose_mlp":
        from .pose_baseline import PoseMLP

        model = PoseMLP()
    else:
        model = build_model(
            model_name,
            num_classes=config.get("model", {}).get(
                "num_classes", NUM_CLASSES
            ),
            pretrained=False,
        )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config
