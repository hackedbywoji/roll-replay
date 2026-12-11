"""Tests for the probability-averaging ensemble.

Checkpoints are tiny (pretrained=False) so the suite stays CPU-only and
fast; the point is the routing (image-only vs hybrid 102 vs hybrid 153)
and the averaging, not the accuracy of random weights.
"""

import os

import pytest
import torch
import torch.nn.functional as F
import yaml
from phase2.data import NUM_CLASSES, load_annotations, load_split, split_entries
from phase2.ensemble import (
    average_probabilities,
    evaluate_ensemble,
    load_ensemble,
)
from phase2.model import build_model
from PIL import Image

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
SAMPLE = os.path.join(FIXTURES, "annotations_sample.json")
SPLIT = os.path.join(os.path.dirname(__file__), "..", "configs", "split.yaml")
ENSEMBLE_CONFIG = os.path.join(
    os.path.dirname(__file__), "..", "configs", "ensemble_v1_v2_v3.yaml"
)
DEVICE = torch.device("cpu")


def _save_tiny_checkpoint(path, name, pose_dim=102, relative_pose=False,
                          pose_dropout=0.3, head_dropout=0.0):
    """A random-weight checkpoint shaped like the ones train.py saves."""
    if name == "hybrid_efficientnet_b0":
        model = build_model(
            name, pretrained=False, pose_dim=pose_dim,
            pose_dropout=pose_dropout, head_dropout=head_dropout,
        )
    else:
        model = build_model(name, pretrained=False)
    config = {
        "model": {
            "name": name,
            "pose_hidden": 128,
            "num_classes": NUM_CLASSES,
            "pose_dropout": pose_dropout,
            "head_dropout": head_dropout,
        },
        "data": {
            "image_size": 224,
            "relative_pose_features": relative_pose,
        },
    }
    torch.save({"model_state": model.state_dict(), "config": config}, path)
    return path


def test_average_probabilities_equal_weights():
    torch.manual_seed(0)
    a = torch.randn(4, NUM_CLASSES)
    b = torch.randn(4, NUM_CLASSES)
    got = average_probabilities([a, b], [1.0, 1.0])
    expected = 0.5 * (F.softmax(a, dim=1) + F.softmax(b, dim=1))
    assert torch.allclose(got, expected)
    assert torch.allclose(got.sum(dim=1), torch.ones(4))


def test_average_probabilities_weighted():
    torch.manual_seed(0)
    a = torch.randn(4, NUM_CLASSES)
    b = torch.randn(4, NUM_CLASSES)
    # weight [1, 0] is just the first member's softmax
    got = average_probabilities([a, b], [1.0, 0.0001])
    assert torch.allclose(got, F.softmax(a, dim=1), atol=1e-3)
    # weights are normalised: [2, 2] == [1, 1]
    assert torch.allclose(
        average_probabilities([a, b], [2.0, 2.0]),
        average_probabilities([a, b], [1.0, 1.0]),
    )


def test_average_probabilities_rejects_bad_input():
    torch.manual_seed(0)
    a = torch.randn(2, NUM_CLASSES)
    with pytest.raises(ValueError):
        average_probabilities([], [1.0])
    with pytest.raises(ValueError):
        average_probabilities([a], [1.0, 1.0])
    with pytest.raises(ValueError):
        average_probabilities([a], [0.0])


def test_ensemble_config_lists_three_members():
    with open(ENSEMBLE_CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    members = config["members"]
    assert len(members) == 3
    assert all(m["weight"] == 1.0 for m in members)
    assert all(m["checkpoint"].endswith("checkpoints/best.pt") for m in members)
    names = [m["checkpoint"] for m in members]
    assert any("efficientnet_b0_v2" in n for n in names)
    assert any("hybrid_efficientnet_b0/" in n for n in names)
    assert any("hybrid_efficientnet_b0_v3" in n for n in names)


def test_load_ensemble_routes_members(tmp_path):
    v2 = _save_tiny_checkpoint(tmp_path / "v2.pt", "efficientnet_b0")
    v1 = _save_tiny_checkpoint(tmp_path / "v1.pt", "hybrid_efficientnet_b0")
    v3 = _save_tiny_checkpoint(
        tmp_path / "v3.pt", "hybrid_efficientnet_b0",
        pose_dim=153, relative_pose=True, pose_dropout=0.5, head_dropout=0.5,
    )
    cfg_path = tmp_path / "ensemble.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(
            {"members": [
                {"checkpoint": str(v2), "weight": 1.0},
                {"checkpoint": str(v1), "weight": 2.0},
                {"checkpoint": str(v3), "weight": 1.0},
            ]},
            f,
        )
    members = load_ensemble(str(cfg_path), DEVICE)
    assert len(members) == 3
    assert [m["weight"] for m in members] == [1.0, 2.0, 1.0]
    # image-only member: no poses, no relative flag
    assert members[0]["is_hybrid"] is False
    assert members[0]["relative_pose"] is False
    # v1 hybrid: poses, 102-dim
    assert members[1]["is_hybrid"] is True
    assert members[1]["relative_pose"] is False
    # v3 hybrid: poses, 153-dim with relative features
    assert members[2]["is_hybrid"] is True
    assert members[2]["relative_pose"] is True
    assert all(m["image_size"] == 224 for m in members)


def test_ensemble_eval_tiny_cpu(tmp_path):
    """End-to-end on 16 validation + 16 train fixture entries with dummy
    images: exercises the shared 153-dim dataset, the 102/153 slicing
    and the image-only member in one pass."""
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    subset = splits["validation"][:16] + splits["train"][:16]
    ann_path = tmp_path / "annotations.json"
    import json

    with open(ann_path, "w") as f:
        json.dump(subset, f)
    images_root = tmp_path / "images"
    images_root.mkdir()
    for e in subset:
        Image.new("RGB", (320, 240), color=(10, 20, 30)).save(
            images_root / f"{e['image']}.jpg"
        )
    v2 = _save_tiny_checkpoint(tmp_path / "v2.pt", "efficientnet_b0")
    v1 = _save_tiny_checkpoint(tmp_path / "v1.pt", "hybrid_efficientnet_b0")
    v3 = _save_tiny_checkpoint(
        tmp_path / "v3.pt", "hybrid_efficientnet_b0",
        pose_dim=153, relative_pose=True, pose_dropout=0.5, head_dropout=0.5,
    )
    cfg_path = tmp_path / "ensemble.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(
            {"members": [
                {"checkpoint": str(v2), "weight": 1.0},
                {"checkpoint": str(v1), "weight": 1.0},
                {"checkpoint": str(v3), "weight": 1.0},
            ]},
            f,
        )
    members = load_ensemble(str(cfg_path), DEVICE)
    out_dir = tmp_path / "out"
    metrics = evaluate_ensemble(
        members, str(ann_path), str(images_root), "validation", SPLIT,
        ".jpg", DEVICE, str(out_dir), batch_size=16,
    )
    assert metrics["split"] == "validation"
    assert metrics["n"] == 16
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert len(metrics["members"]) == 3
    for m in metrics["members"]:
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["macro_f1"] <= 1.0
    assert metrics["majority_vote_6frame"]["windows"] >= 0
    assert os.path.exists(metrics["report"])
    assert os.path.exists(metrics["confusion_matrix"])
    assert os.path.exists(out_dir / "validation_metrics.json")
