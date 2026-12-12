"""Model factory and checkpoint loading."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .data import NUM_CLASSES, POSE_DIM, REL_POSE_DIM, pose_v2_dim

_WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
}


class HybridEfficientNetB0(nn.Module):
    """Image + pose fusion classifier (hybrid experiment).

    Image branch: EfficientNet-B0 features + avgpool -> 1280-dim vector.
    Pose branch: MLP pose_dim -> pose_hidden (ReLU, dropout) on the
    z-scored pose features. Fusion: concat [1280 image, pose_hidden] ->
    dropout -> single Linear head to 18 classes.
    Forward: ``forward(image, pose)``.

    ``pose_dim`` is 102 by default and 153 when the dataset is built with
    relative pose features (``data.relative_pose_features``). ``head_dropout``
    is applied functionally (``F.dropout``), not as a module, so the
    checkpoint state dict keeps the v1 keys (``classifier.weight`` /
    ``classifier.bias``) and v1 checkpoints still load.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                 pose_hidden: int = 128, pose_dim: int = POSE_DIM,
                 pose_dropout: float = 0.3, head_dropout: float = 0.0):
        super().__init__()
        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = models.efficientnet_b0(weights=weights)
        self.image_features = backbone.features
        self.image_pool = backbone.avgpool
        self.pose_dim = pose_dim
        self.head_dropout = head_dropout
        self.pose_branch = nn.Sequential(
            nn.Linear(pose_dim, pose_hidden),
            nn.ReLU(),
            nn.Dropout(pose_dropout),
        )
        self.classifier = nn.Linear(1280 + pose_hidden, num_classes)

    def forward(self, image, pose):
        img = self.image_features(image)
        img = self.image_pool(img)
        img = torch.flatten(img, 1)
        pose_vec = self.pose_branch(pose)
        fused = torch.cat([img, pose_vec], dim=1)
        fused = F.dropout(fused, p=self.head_dropout, training=self.training)
        return self.classifier(fused)


class PoseMLPv2(nn.Module):
    """Pose v2 classifier on ``normalized_pose_features`` (v4 plan, step 1).

    input (102 pose + 51 relative + 2 presence flags + 20 angles = 175,
    or 155 without angles) -> 512 -> 512 -> 256 -> 18. Each hidden layer
    is Linear -> LayerNorm -> GELU -> Dropout. The features are already
    view-normalised (torso units), so no z-score scaler is needed.
    """

    def __init__(self, input_dim: int | None = None,
                 num_classes: int = NUM_CLASSES,
                 hidden=(512, 512, 256), dropout: float = 0.3):
        super().__init__()
        input_dim = pose_v2_dim(True) if input_dim is None else input_dim
        self.input_dim = input_dim
        layers, prev = [], input_dim
        for width in hidden:
            layers += [
                nn.Linear(prev, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)

    def forward(self, x):
        return self.head(self.body(x))


def build_pose_mlp_v2(config: dict) -> PoseMLPv2:
    """Build a PoseMLPv2 from a pose v2 config dict (model + data sections)."""
    model_cfg = config.get("model", {})
    angles = config.get("data", {}).get("angles", True)
    return PoseMLPv2(
        input_dim=pose_v2_dim(angles),
        num_classes=model_cfg.get("num_classes", NUM_CLASSES),
        hidden=tuple(model_cfg.get("hidden", (512, 512, 256))),
        dropout=model_cfg.get("dropout", 0.3),
    )


class _TemporalInput(nn.Module):
    """Per-frame projection shared by the temporal pose models:
    Linear -> LayerNorm -> GELU -> Dropout, applied to (batch, T, D)."""

    def __init__(self, input_dim: int, channels: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, channels),
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _TCNBlock(nn.Module):
    """Residual dilated Conv1d block (same length), LayerNorm over channels."""

    def __init__(self, channels: int, kernel: int, dilation: int,
                 dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels, kernel, dilation=dilation,
            padding=dilation * (kernel - 1) // 2,
        )
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, C, T)
        y = self.conv(x)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(y))


class PoseTCN(nn.Module):
    """Temporal pose classifier (v4 plan, step 2): 1D TCN over a window of
    pose v2 frame features, predicting the label of the centre frame.

    (B, T, D) -> per-frame projection to ``channels`` -> residual dilated
    Conv1d blocks (kernel 3, dilations 1/2/4: receptive field 15 frames)
    -> features of frame ``T // 2`` -> Linear -> 18. With T = 16 the centre
    is index 8 and sees offsets -7..+7: frame 0 is outside the field (by
    design of the plan's 3-block TCN; use dilations 1/2/4/8 to cover it).
    """

    def __init__(self, input_dim: int | None = None,
                 num_classes: int = NUM_CLASSES, channels: int = 128,
                 kernel: int = 3, dilations=(1, 2, 4), dropout: float = 0.3):
        super().__init__()
        input_dim = pose_v2_dim(True) if input_dim is None else input_dim
        if kernel % 2 != 1:
            raise ValueError("kernel must be odd to keep the window length")
        self.input_dim = input_dim
        self.inp = _TemporalInput(input_dim, channels, dropout)
        self.blocks = nn.Sequential(
            *[_TCNBlock(channels, kernel, d, dropout) for d in dilations]
        )
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x):  # (B, T, D)
        h = self.inp(x).transpose(1, 2)
        h = self.blocks(h)
        return self.head(h[:, :, x.shape[1] // 2])


class PoseBiGRU(nn.Module):
    """Temporal pose classifier (v4 plan, step 2), recurrent variant:
    per-frame projection -> bidirectional GRU -> output at frame
    ``T // 2`` (both directions) -> Linear -> 18."""

    def __init__(self, input_dim: int | None = None,
                 num_classes: int = NUM_CLASSES, channels: int = 128,
                 hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        input_dim = pose_v2_dim(True) if input_dim is None else input_dim
        self.input_dim = input_dim
        self.inp = _TemporalInput(input_dim, channels, dropout)
        self.gru = nn.GRU(channels, hidden, batch_first=True,
                          bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):  # (B, T, D)
        out, _ = self.gru(self.inp(x))
        return self.head(self.drop(out[:, x.shape[1] // 2]))


POSE_TEMPORAL_MODELS = ("pose_tcn", "pose_bigru")


def build_pose_temporal(config: dict) -> nn.Module:
    """Build a PoseTCN / PoseBiGRU from a temporal config dict."""
    model_cfg = config.get("model", {})
    name = model_cfg.get("name", "pose_tcn")
    input_dim = pose_v2_dim(config.get("data", {}).get("angles", True))
    common = {
        "input_dim": input_dim,
        "num_classes": model_cfg.get("num_classes", NUM_CLASSES),
        "channels": model_cfg.get("channels", 128),
        "dropout": model_cfg.get("dropout", 0.3),
    }
    if name == "pose_tcn":
        return PoseTCN(
            kernel=model_cfg.get("kernel", 3),
            dilations=tuple(model_cfg.get("dilations", (1, 2, 4))),
            **common,
        )
    if name == "pose_bigru":
        return PoseBiGRU(hidden=model_cfg.get("hidden", 128), **common)
    raise ValueError(f"unknown temporal pose model {name!r}")


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True,
                pose_hidden: int = 128, pose_dim: int = POSE_DIM,
                pose_dropout: float = 0.3, head_dropout: float = 0.0):
    """Build an image classifier with an 18-way head.

    Supported: resnet18, efficientnet_b0, mobilenet_v3_large,
    hybrid_efficientnet_b0 (image + pose fusion). The extra kwargs only
    apply to the hybrid; the defaults reproduce the v1 hybrid exactly.
    """
    if name == "hybrid_efficientnet_b0":
        return HybridEfficientNetB0(
            num_classes=num_classes, pretrained=pretrained,
            pose_hidden=pose_hidden, pose_dim=pose_dim,
            pose_dropout=pose_dropout, head_dropout=head_dropout,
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
    elif model_name == "pose_mlp_v2":
        model = build_pose_mlp_v2(config)
    elif model_name in POSE_TEMPORAL_MODELS:
        model = build_pose_temporal(config)
    else:
        model_cfg = config.get("model", {})
        # v3 checkpoints record the pose width (102 base, 153 with relative
        # features) and the dropout rates; v1/v2 configs have neither, so
        # the defaults rebuild the v1 architecture exactly.
        rel = config.get("data", {}).get("relative_pose_features", False)
        model = build_model(
            model_name,
            num_classes=model_cfg.get("num_classes", NUM_CLASSES),
            pretrained=False,
            pose_hidden=model_cfg.get("pose_hidden", 128),
            pose_dim=POSE_DIM + (REL_POSE_DIM if rel else 0),
            pose_dropout=model_cfg.get("pose_dropout", 0.3),
            head_dropout=model_cfg.get("head_dropout", 0.0),
        )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config
