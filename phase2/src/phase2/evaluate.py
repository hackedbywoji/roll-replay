"""Evaluation (phase2-plan.md §5).

Primary metric: macro-F1 on the test split. Also: overall top-1 accuracy,
per-class precision/recall/F1, confusion matrix PNG, per-stream accuracy,
and top-1 with 6-frame majority vote (temporal smoothing, the paper's trick).

The 6-frame vote groups consecutive frames of the same stream (in frame
order) into windows of 6; the window prediction is the mode of the model
predictions, the window truth the mode of the true labels.
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from .data import (
    CLASSES,
    BJJDataset,
    HybridDataset,
    build_transforms,
    fit_pose_scaler,
    load_annotations,
    load_split,
    split_entries,
    stream_of,
)
from .model import load_checkpoint
from .utils import get_device


def classification_report_text(labels, preds) -> str:
    """sklearn classification report over the 18 classes.

    ``labels`` is passed explicitly: without it sklearn infers the label
    set from the union of true/predicted labels, and a run whose
    predictions never cover some class (e.g. turtle/back in val) would
    crash instead of reporting 0.0 for that class.
    """
    return classification_report(
        labels, preds, labels=list(range(len(CLASSES))),
        target_names=CLASSES, digits=4, zero_division=0
    )


def confusion_matrix_png(labels, preds, path: str) -> None:
    """Save the confusion matrix (row-normalised) as a PNG."""
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def per_stream_accuracy(labels, preds, image_names) -> dict:
    """Accuracy per camera stream (which angle is hardest)."""
    by_stream = defaultdict(lambda: [0, 0])  # stream -> [correct, total]
    for label, pred, name in zip(labels, preds, image_names):
        stream = stream_of(name)
        by_stream[stream][1] += 1
        if label == pred:
            by_stream[stream][0] += 1
    return {
        stream: round(correct / total, 4)
        for stream, (correct, total) in sorted(by_stream.items())
    }


def majority_vote_6frame(labels, preds, image_names, entries) -> dict:
    """6-frame majority vote: windowed accuracy and macro-F1.

    Entries are grouped by stream in frame order; consecutive windows of 6
    frames vote. Windows never cross a stream boundary.
    """
    frame_of = {e["image"]: e["frame"] for e in entries}
    by_stream = defaultdict(list)
    for label, pred, name in zip(labels, preds, image_names):
        by_stream[stream_of(name)].append((frame_of[name], label, pred))
    win_labels, win_preds = [], []
    for stream in sorted(by_stream):
        ordered = sorted(by_stream[stream])
        for i in range(0, len(ordered) - 5, 6):
            window = ordered[i : i + 6]
            win_labels.append(Counter(l for _, l, _ in window).most_common(1)[0][0])
            win_preds.append(Counter(p for _, _, p in window).most_common(1)[0][0])
    if not win_labels:
        return {"windows": 0, "accuracy": None, "macro_f1": None}
    return {
        "windows": len(win_labels),
        "accuracy": round(accuracy_score(win_labels, win_preds), 4),
        "macro_f1": round(
            f1_score(win_labels, win_preds, average="macro", zero_division=0), 4
        ),
    }


def evaluate_checkpoint(checkpoint_path, annotations, images_root, split_name,
                        split_config, image_ext, device, out_dir,
                        batch_size=64) -> dict:
    """Full evaluation of a checkpoint on one split. Returns the metrics dict
    and writes the classification report + confusion matrix to out_dir."""
    model, config = load_checkpoint(checkpoint_path, device)
    entries = load_annotations(annotations)
    stream_to_split = load_split(split_config)
    splits = split_entries(entries, stream_to_split)
    split_entries_list = splits[split_name]

    image_size = config.get("data", {}).get("image_size", 224)
    is_hybrid = config.get("model", {}).get("name", "").startswith("hybrid_")
    if is_hybrid:
        # Recompute the pose scaler from the train split: deterministic, so
        # it is exactly the scaler used in training. The relative-pose flag
        # must match the training config (recorded in the checkpoint).
        relative_pose = bool(
            config.get("data", {}).get("relative_pose_features", False)
        )
        mean, std = fit_pose_scaler(splits["train"], relative_pose=relative_pose)
        ds = HybridDataset(
            split_entries_list,
            images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=image_ext,
            mean=mean,
            std=std,
            relative_pose=relative_pose,
        )
    else:
        ds = BJJDataset(
            split_entries_list,
            images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=image_ext,
        )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    model.eval()
    preds, labels, names = [], [], []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                imgs, poses, target, image_names = batch
                logits = model(imgs.to(device), poses.to(device))
            else:
                imgs, target, image_names = batch
                logits = model(imgs.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(target.tolist())
            names.extend(image_names)

    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"{split_name}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(classification_report_text(labels, preds))
    cm_path = os.path.join(out_dir, f"{split_name}_confusion_matrix.png")
    confusion_matrix_png(labels, preds, cm_path)

    metrics = {
        "split": split_name,
        "n": len(labels),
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
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--image-ext", default=".jpg")
    parser.add_argument("--split", default="test")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/eval")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    metrics = evaluate_checkpoint(
        args.checkpoint,
        args.annotations,
        args.images_root,
        args.split,
        args.split_config,
        args.image_ext,
        get_device(args.device),
        args.out_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
