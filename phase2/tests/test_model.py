"""Tests for the model factory: every model builds and a forward pass
returns (batch, 18). Weights are NOT downloaded (pretrained=False)."""

import pytest
import torch
import torch.nn.functional as F

from phase2.data import NUM_CLASSES
from phase2.model import build_model
from phase2.pose_baseline import PoseMLP
from phase2.train import FocalLoss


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


def test_hybrid_dropout_configurable():
    model = build_model(
        "hybrid_efficientnet_b0", pretrained=False,
        pose_dropout=0.5, head_dropout=0.5,
    )
    assert model.pose_branch[2].p == 0.5
    assert model.head_dropout == 0.5
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224), torch.randn(2, 102))
    assert out.shape == (2, NUM_CLASSES)
    # defaults reproduce the v1 hybrid
    default = build_model("hybrid_efficientnet_b0", pretrained=False)
    assert default.pose_branch[2].p == 0.3
    assert default.head_dropout == 0.0


def test_hybrid_pose_dim_153():
    model = build_model(
        "hybrid_efficientnet_b0", pretrained=False, pose_dim=153
    )
    assert model.pose_branch[0].in_features == 153
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224), torch.randn(2, 153))
    assert out.shape == (2, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_hybrid_gradient_flow_both_branches():
    """A training step must send gradients through the image branch AND
    the pose branch (a disconnected fusion would silently train one)."""
    torch.manual_seed(0)
    model = build_model("hybrid_efficientnet_b0", pretrained=False)
    model.train()
    out = model(torch.randn(2, 3, 224, 224), torch.randn(2, 102))
    out.sum().backward()
    img_grads = [
        p.grad for n, p in model.named_parameters()
        if n.startswith("image_features") and p.grad is not None
    ]
    pose_grads = [
        p.grad for n, p in model.named_parameters()
        if n.startswith("pose_branch") and p.grad is not None
    ]
    assert img_grads and any(g.abs().sum() > 0 for g in img_grads)
    assert pose_grads and any(g.abs().sum() > 0 for g in pose_grads)


def test_focal_loss_gamma_zero_is_weighted_nll():
    """gamma=0 reduces to the (mean) weighted negative log-likelihood."""
    torch.manual_seed(0)
    logits = torch.randn(8, NUM_CLASSES)
    target = torch.randint(0, NUM_CLASSES, (8,))
    alpha = torch.rand(NUM_CLASSES) + 0.5
    loss = FocalLoss(alpha=alpha, gamma=0.0)(logits, target)
    logp = F.log_softmax(logits, dim=1)
    expected = (-logp.gather(1, target.unsqueeze(1)).squeeze(1)
                * alpha[target]).mean()
    assert torch.allclose(loss, expected)
    assert torch.isfinite(loss) and loss.item() > 0


def test_focal_loss_downweights_easy_examples():
    """With gamma > 0 the loss is dominated by the hard example: the easy
    sample's contribution collapses, the hard sample's barely moves."""
    # sample 0: confidently right; sample 1: confidently wrong
    logits = torch.tensor(
        [[10.0] + [0.0] * (NUM_CLASSES - 1),
         [0.0] * (NUM_CLASSES - 1) + [10.0]]
    )
    target = torch.tensor([0, 0])
    easy_plain = FocalLoss(gamma=0.0)(logits[:1], target[:1])
    easy_focal = FocalLoss(gamma=2.0)(logits[:1], target[:1])
    hard_plain = FocalLoss(gamma=0.0)(logits[1:], target[1:])
    hard_focal = FocalLoss(gamma=2.0)(logits[1:], target[1:])
    assert easy_focal.item() < 1e-3
    assert easy_focal.item() < 0.01 * easy_plain.item()
    # the hard example keeps ~all of its loss under focal loss
    assert hard_focal.item() > 0.99 * hard_plain.item()
    assert torch.isfinite(easy_focal) and torch.isfinite(hard_focal)


def test_focal_loss_alpha_weights_hard_class():
    """A larger alpha on the target class scales its loss up."""
    torch.manual_seed(0)
    logits = torch.randn(4, NUM_CLASSES)
    target = torch.zeros(4, dtype=torch.long)
    alpha = torch.ones(NUM_CLASSES)
    alpha[0] = 10.0
    loss_plain = FocalLoss(gamma=0.0)(logits, target)
    loss_alpha = FocalLoss(alpha=alpha, gamma=0.0)(logits, target)
    assert torch.allclose(loss_alpha, 10.0 * loss_plain)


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
