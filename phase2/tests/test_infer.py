"""Tests for inference: predict() returns top-k labels from the 18-class
list and probabilities that sum to 1 (within tolerance)."""

import torch
from PIL import Image

from phase2.data import CLASSES
from phase2.infer import predict
from phase2.model import build_model


def test_predict_returns_topk_and_probs_sum_to_one(tmp_path):
    model = build_model("resnet18", pretrained=False)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {"model": {"name": "resnet18", "num_classes": 18}},
        },
        ckpt_path,
    )
    image = Image.new("RGB", (320, 240), color=(200, 100, 50))
    top, probs = predict(image, str(ckpt_path), torch.device("cpu"), top_k=3)
    assert len(top) == 3
    assert all(label in CLASSES for label, _ in top)
    assert all(0.0 <= p <= 1.0 for _, p in top)
    assert abs(sum(probs) - 1.0) < 1e-4
    assert len(probs) == len(CLASSES)
