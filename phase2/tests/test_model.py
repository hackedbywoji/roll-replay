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


def test_hybrid_forward():
    model = build_model("hybrid_efficientnet_b0", pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224), torch.randn(2, 102))
    assert out.shape == (2, NUM_CLASSES)


def test_hybrid_forward_all_zero_poses():
    """A missing pose (zero-filled) must not break the forward pass."""
    model = build_model("hybrid_efficientnet_b0", pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224), torch.zeros(2, 102))
    assert out.shape == (2, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_hybrid_param_split():
    """Backbone/head split covers every parameter exactly once, and the
    head contains the pose branch and the classifier."""
    from phase2.train import _head_params

    model = build_model("hybrid_efficientnet_b0", pretrained=False)
    backbone, head = _head_params(model, "hybrid_efficientnet_b0")
    all_ids = [id(p) for p in model.parameters()]
    assert len(backbone) + len(head) == len(all_ids)
    assert len(set(map(id, backbone)) & set(map(id, head))) == 0
    head_ids = {id(p) for p in head}
    assert all(id(p) in head_ids for p in model.pose_branch.parameters())
    assert all(id(p) in head_ids for p in model.classifier.parameters())
    backbone_ids = {id(p) for p in backbone}
    assert all(id(p) in backbone_ids for p in model.image_features.parameters())


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("not_a_model")
