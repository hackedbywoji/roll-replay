"""Tests for the model factory: every model builds and a forward pass
returns (batch, 18). Weights are NOT downloaded (pretrained=False)."""

import pytest
import torch
from phase2.data import NUM_CLASSES
from phase2.model import build_model
from phase2.pose_baseline import PoseMLP


def test_pose_mlp_forward():
    model = PoseMLP()
    out = model(torch.randn(8, 102))
    assert out.shape == (8, NUM_CLASSES)


@pytest.mark.parametrize(
    "name", ["resnet18", "efficientnet_b0", "mobilenet_v3_large"]
)
def test_image_model_forward(name):
    model = build_model(name, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, NUM_CLASSES)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("not_a_model")
