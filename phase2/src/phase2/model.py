"""Model factory and checkpoint loading."""

import torch
from torch import nn
from torchvision import models

from .data import NUM_CLASSES, POSE_DIM

_WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
}


class HybridEfficientNetB0(nn.Module):
    """Image + pose fusion classifier (hybrid experiment).

    Image branch: EfficientNet-B0 features + avgpool -> 1280-dim vector.
    Pose branch: MLP 102 -> pose_hidden (ReLU, dropout 0.3) on the
    z-scored pose features. Fusion: concat [1280 image, pose_hidden] ->
    single Linear head to 18 classes. Forward: ``forward(image, pose)``.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                 pose_hidden: int = 128):
        super().__init__()
        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = models.efficientnet_b0(weights=weights)
        self.image_features = backbone.features
        self.image_pool = backbone.avgpool
        self.pose_branch = nn.Sequential(
            nn.Linear(POSE_DIM, pose_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(1280 + pose_hidden, num_classes)

    def forward(self, image, pose):
        img = self.image_features(image)
        img = self.image_pool(img)
        img = torch.flatten(img, 1)
        pose_vec = self.pose_branch(pose)
        fused = torch.cat([img, pose_vec], dim=1)
        return self.classifier(fused)


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                pose_hidden: int = 128):
    """Build an image classifier with an 18-way head.

    Supported: resnet18, efficientnet_b0, mobilenet_v3_large,
    hybrid_efficientnet_b0 (image + pose fusion).
    """
    if name == "hybrid_efficientnet_b0":
        return HybridEfficientNetB0(
            num_classes=num_classes, pretrained=pretrained,
            pose_hidden=pose_hidden,
        )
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
            pose_hidden=config.get("model", {}).get("pose_hidden", 128),
        )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config
