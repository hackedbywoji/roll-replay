"""Ensemble evaluation (towards macro-F1 0.70).

Averages the softmax probabilities of N checkpoints and reports accuracy
+ macro-F1 (+ per-class report, confusion matrix, per-stream accuracy and
the 6-frame majority vote) on one split. Members may be image-only or
hybrid; each checkpoint's own config decides which model class and pose
format it needs (``load_checkpoint`` rebuilds the right architecture).

Why an ensemble: the v1 hybrid and the v3 hybrid have complementary
per-class strengths — v3's focal loss fixed 5050_guard (0.7033 vs v1
0.5304) and side control (0.177/0.146 vs 0.080/0.071) but destroyed
takedowns (0.081/0.025 vs v1 0.303/0.144) — and V2 (image-only) is still
the best model on test (macro-F1 0.4034). Averaging their probabilities
lets the models cover each other's blind spots without retraining.

One shared pass: a single HybridDataset with 153-dim (relative) pose
features feeds every member. The pose scaler is column-wise, so the first
102 columns of the 153-dim scaler are exactly the 102-dim scaler — a v1
hybrid (102-dim, no relative features) just reads the first 102 numbers,
a v3 hybrid reads all 153, an image-only member ignores the poses.
Image size must be the same for all members (all training configs use
224); anything else is rejected rather than silently rescaled.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import (
    POSE_DIM,
    HybridDataset,
    build_transforms,
    fit_pose_scaler,
    load_annotations,
    load_split,
    split_entries,
)
from .evaluate import (
    classification_report_text,
    confusion_matrix_png,
    majority_vote_6frame,
    per_stream_accuracy,
)
from .model import load_checkpoint
from .utils import get_device


def average_probabilities(logits_list, weights) -> torch.Tensor:
    """Weighted mean of per-member softmax probabilities.

    ``logits_list`` is a list of (batch, 18) tensors, ``weights`` a list
    of positive numbers (normalised inside). Returns (batch, 18) with
    rows summing to 1.
    """
    if not logits_list:
        raise ValueError("need at least one member")
    if len(logits_list) != len(weights):
        raise ValueError("logits and weights must have the same length")
    w = torch.tensor(weights, dtype=torch.float32)
    if (w <= 0).any():
        raise ValueError("ensemble weights must be positive")
    w = w / w.sum()
    probs = torch.zeros_like(logits_list[0], dtype=torch.float32)
    for logits, wi in zip(logits_list, w):
        probs += wi * F.softmax(logits.float(), dim=1)
    return probs


def load_ensemble(config_path: str, device: torch.device) -> list:
    """Load the members of an ensemble config.

    Returns a list of dicts with the checkpoint path, weight, model,
    checkpoint config, and the routing flags (``is_hybrid``,
    ``relative_pose``, ``image_size``). All members must share one
    image size.
    """
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    members = config.get("members") or []
    if not members:
        raise ValueError(f"no members in ensemble config {config_path!r}")
    loaded = []
    for member in members:
        path = member["checkpoint"]
        weight = float(member.get("weight", 1.0))
        model, ckpt_config = load_checkpoint(path, device)
        model_cfg = ckpt_config.get("model", {})
        is_hybrid = model_cfg.get("name", "").startswith("hybrid_")
        loaded.append(
            {
                "checkpoint": path,
                "weight": weight,
                "model": model,
                "config": ckpt_config,
                "is_hybrid": is_hybrid,
                "relative_pose": bool(
                    ckpt_config.get("data", {}).get(
                        "relative_pose_features", False
                    )
                ),
                "image_size": ckpt_config.get("data", {}).get(
                    "image_size", 224
                ),
            }
        )
    sizes = {m["image_size"] for m in loaded}
    if len(sizes) != 1:
        raise ValueError(f"ensemble members disagree on image size: {sizes}")
    return loaded


def evaluate_ensemble(members, annotations, images_root, split_name,
                      split_config, image_ext, device, out_dir,
                      batch_size=64) -> dict:
    """Evaluate an averaged-probability ensemble on one split.

    ``members`` is the list returned by ``load_ensemble``. Returns the
    metrics dict and writes the classification report, confusion matrix
    and metrics JSON to ``out_dir``. Per-member single-model metrics are
    included too, so the ensemble can be compared with its parts.
    """
    entries = load_annotations(annotations)
    stream_to_split = load_split(split_config)
    splits = split_entries(entries, stream_to_split)
    split_entries_list = splits[split_name]

    image_size = members[0]["image_size"]
    # One dataset for all members: 153-dim poses, scaler fit on train.
    # The first 102 columns are exactly the 102-dim scaler (column-wise),
    # so v1 hybrids read poses[:, :102] and v3 hybrids read all 153.
    mean, std = fit_pose_scaler(splits["train"], relative_pose=True)
    ds = HybridDataset(
        split_entries_list,
        images_root,
        transform=build_transforms(image_size, train=False),
        image_ext=image_ext,
        mean=mean,
        std=std,
        relative_pose=True,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    weights = [m["weight"] for m in members]

    preds, labels, names = [], [], []
    member_preds = [[] for _ in members]
    with torch.no_grad():
        for imgs, poses, target, image_names in loader:
            imgs = imgs.to(device)
            poses = poses.to(device)
            batch_logits = []
            for i, member in enumerate(members):
                if member["is_hybrid"]:
                    pose_in = (
                        poses
                        if member["relative_pose"]
                        else poses[:, :POSE_DIM]
                    )
                    logits = member["model"](imgs, pose_in)
                else:
                    logits = member["model"](imgs)
                batch_logits.append(logits)
                member_preds[i].extend(logits.argmax(dim=1).cpu().tolist())
            probs = average_probabilities(batch_logits, weights)
            preds.extend(probs.argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
            names.extend(image_names)

    from sklearn.metrics import accuracy_score, f1_score

    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"{split_name}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(classification_report_text(labels, preds))
    cm_path = os.path.join(out_dir, f"{split_name}_confusion_matrix.png")
    confusion_matrix_png(labels, preds, cm_path)

    member_metrics = []
    for member, mpreds in zip(members, member_preds):
        member_metrics.append(
            {
                "checkpoint": member["checkpoint"],
                "weight": member["weight"],
                "accuracy": round(accuracy_score(labels, mpreds), 4),
                "macro_f1": round(
                    f1_score(labels, mpreds, average="macro", zero_division=0),
                    4,
                ),
            }
        )

    metrics = {
        "split": split_name,
        "n": len(labels),
        "members": member_metrics,
        "accuracy": round(accuracy_score(labels, preds), 4),
        "macro_f1": round(
            f1_score(labels, preds, average="macro", zero_division=0), 4
        ),
        "per_stream_accuracy": per_stream_accuracy(labels, preds, names),
        "majority_vote_6frame": majority_vote_6frame(
            labels, preds, names, split_entries_list
        ),
        "report": report_path,
        "confusion_matrix": cm_path,
    }
    with open(os.path.join(out_dir, f"{split_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an averaged-probability ensemble"
    )
    parser.add_argument("--config", required=True,
                        help="ensemble YAML (members: checkpoint + weight)")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--image-ext", default=".jpg")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/ensemble")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = get_device(args.device)
    members = load_ensemble(args.config, device)
    metrics = evaluate_ensemble(
        members,
        args.annotations,
        args.images_root,
        args.split,
        args.split_config,
        args.image_ext,
        device,
        args.out_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
