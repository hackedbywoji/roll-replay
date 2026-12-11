"""Inference: predict(image) -> top-k BJJ positions.

Used by the Hugging Face demo (app/app.py) and by the Roll Replay
integration (classify the union bbox of the two tracked athletes).

Run from phase2/:
    PYTHONPATH=src python -m phase2.infer --checkpoint runs/.../best.pt \\
        --image /path/to/frame.jpg --top-k 3
"""

import argparse

import torch
import torch.nn.functional as F
from PIL import Image

from .data import CLASSES, build_transforms
from .model import load_checkpoint
from .utils import get_device


def predict(image, checkpoint_path, device, top_k: int = 3):
    """Predict the top-k positions for a PIL image or an image path.

    Returns a list of (label, probability) sorted by probability, plus the
    full 18-class probability vector.
    """
    model, config = load_checkpoint(checkpoint_path, device)
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    image_size = config.get("data", {}).get("image_size", 224)
    transform = build_transforms(image_size, train=False)
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu()
    top = torch.topk(probs, k=min(top_k, len(CLASSES)))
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
