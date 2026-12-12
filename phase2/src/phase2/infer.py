"""Inference: predict(image) -> top-k BJJ positions.

Used by the Hugging Face demo (app/app.py) and by the Roll Replay
integration (classify the union bbox of the two tracked athletes).

Image-only checkpoints need just the image. Hybrid checkpoints also read
the two poses (17 COCO keypoints as [x, y, c] in the image's pixels);
without them the poses are treated as missing, the same zero-fill + train
z-score convention used in training. Cropped-image checkpoints (v4 step
3) crop around the given poses (whole frame padded to a square without
them). Pose-only checkpoints are not image classifiers: use their
training/evaluation modules instead.

Run from phase2/:
    PYTHONPATH=src python -m phase2.infer --checkpoint runs/.../best.pt \\
        --image /path/to/frame.jpg --top-k 3
"""

import argparse
import functools
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import (
    CLASSES,
    build_crop_transforms,
    build_transforms,
    crop_box,
    pose_features,
)
from .evaluate import POSE_ONLY_MODELS
from .model import load_checkpoint
from .utils import get_device


@functools.lru_cache(maxsize=4)
def _load_cached(checkpoint_path, mtime, device_str):
    """Model, config and pose scaler, loaded once per file version."""
    device = torch.device(device_str)
    model, config = load_checkpoint(checkpoint_path, device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    scaler = ckpt.get("scaler")
    if scaler is not None:
        scaler = (np.asarray(scaler["mean"], dtype=np.float32),
                  np.asarray(scaler["std"], dtype=np.float32))
    return model, config, scaler


def load_for_inference(checkpoint_path, device):
    """(model, config, scaler) for ``checkpoint_path``, cached: the demo
    app calls ``predict`` per request and must not reload the weights each
    time. The cache key includes the file's mtime, so a replaced
    checkpoint is picked up."""
    device = torch.device(device) if isinstance(device, str) else device
    path = os.path.abspath(checkpoint_path)
    return _load_cached(path, os.path.getmtime(path), str(device))


def predict(image, checkpoint_path, device, top_k: int = 3, pose1=None,
            pose2=None):
    """Predict the top-k positions for a PIL image or an image path.

    ``pose1`` / ``pose2`` (optional) are 17 [x, y, c] keypoints in the
    image's pixels, used by hybrid and cropped-image checkpoints. Returns
    a list of (label, probability) sorted by probability, plus the full
    18-class probability vector.
    """
    model, config, scaler = load_for_inference(checkpoint_path, device)
    name = config.get("model", {}).get("name", "")
    if name in POSE_ONLY_MODELS:
        raise ValueError(
            f"{name!r} is a pose-only checkpoint, not an image classifier"
        )
    if isinstance(image, str):
        with Image.open(image) as img:
            image = img.convert("RGB")
    else:
        image = image.convert("RGB")  # RGBA / L uploads -> 3 channels
    data_cfg = config.get("data", {})
    image_size = data_cfg.get("image_size", 224)
    entry = {}
    if pose1 is not None:
        entry["pose1"] = pose1
    if pose2 is not None:
        entry["pose2"] = pose2
    if data_cfg.get("crop", False):
        image = image.crop(crop_box(entry, image.size,
                                    margin=data_cfg.get("crop_margin", 0.2)))
        transform = build_crop_transforms(image_size, train=False)
    else:
        transform = build_transforms(image_size, train=False)
    model_device = next(model.parameters()).device
    tensor = transform(image).unsqueeze(0).to(model_device)
    with torch.no_grad():
        if name.startswith("hybrid_"):
            relative = bool(data_cfg.get("relative_pose_features", False))
            feats = pose_features(entry, relative_pose=relative)
            if scaler is None:
                raise ValueError("hybrid checkpoint has no pose scaler")
            feats = (feats - scaler[0]) / scaler[1]
            pose = torch.from_numpy(feats.astype(np.float32)).unsqueeze(0)
            logits = model(tensor, pose.to(model_device))
        else:
            logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu()
    top = torch.topk(probs, k=max(1, min(top_k, len(CLASSES))))
    return (
        [(CLASSES[i], float(probs[i])) for i in top.indices.tolist()],
        probs.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description="Predict BJJ positions")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    top, _ = predict(
        args.image, args.checkpoint, get_device(args.device), top_k=args.top_k
    )
    for label, prob in top:
        print(f"{label:16s} {prob:.4f}")


if __name__ == "__main__":
    main()
