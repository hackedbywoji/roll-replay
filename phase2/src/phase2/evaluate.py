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
    NUM_CLASSES,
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


def macro_f1_metrics(labels, preds) -> dict:
    """Macro-F1 variants that do not depend on what the model predicts.

    ``f1_score(average="macro")`` without ``labels=`` averages over the
    union of true and predicted labels, so a model that predicts a class
    absent from the split (turtle/back in validation) adds a 0 to the
    average and the denominator changes from model to model. Returns:

    - ``macro_f1_present``: mean F1 over the classes present in ``labels``
      (the official selection metric: 14 classes on validation, 18 on
      test). Predictions into absent classes still count as errors (they
      lower the recall of the true class); they just add no extra zeros.
    - ``macro_f1_all18``: mean F1 over all 18 classes (absent classes
      score 0), a fixed denominator across models and splits.
    - ``sink_rate``: share of predictions that fall into classes absent
      from ``labels`` (0.42-0.64 for the v1-v3 image/hybrid models on
      validation).

    Absent-class logits are never masked: this is a metric, not a fix.
    """
    labels = [int(x) for x in labels]
    preds = [int(x) for x in preds]
    if not labels:
        return {"macro_f1_present": 0.0, "macro_f1_all18": 0.0,
                "sink_rate": 0.0}
    present = sorted(set(labels))
    present_set = set(present)
    return {
        "macro_f1_present": float(
            f1_score(labels, preds, labels=present, average="macro",
                     zero_division=0)
        ),
        "macro_f1_all18": float(
            f1_score(labels, preds, labels=list(range(NUM_CLASSES)),
                     average="macro", zero_division=0)
        ),
        "sink_rate": float(np.mean([p not in present_set for p in preds])),
    }


def rounded_metrics(labels, preds, digits: int = 4) -> dict:
    """``macro_f1_metrics`` rounded for JSON reports."""
    return {
        k: round(v, digits)
        for k, v in macro_f1_metrics(labels, preds).items()
    }


def legacy_macro_f1(labels, preds) -> float:
    """The v1-v3 number: macro-F1 over the union of true and predicted
    labels. Kept only so new reports stay comparable with old ones; do
    not select models on it."""
    return float(f1_score(labels, preds, average="macro", zero_division=0))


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
        return {"windows": 0, "accuracy": None, "macro_f1": None,
                "macro_f1_present": None, "macro_f1_all18": None,
                "sink_rate": None}
    return {
        "windows": len(win_labels),
        "accuracy": round(accuracy_score(win_labels, win_preds), 4),
        **rounded_metrics(win_labels, win_preds),
        # legacy union-of-labels macro-F1 (comparable with v1-v3 reports)
        "macro_f1": round(legacy_macro_f1(win_labels, win_preds), 4),
    }


POSE_ONLY_MODELS = ("pose_mlp", "pose_mlp_v2", "pose_tcn", "pose_bigru")


def needs_images(config: dict) -> bool:
    """Whether a checkpoint's model reads images (pose-only models do not)."""
    return config.get("model", {}).get("name", "") not in POSE_ONLY_MODELS


def split_probabilities(model, config, entries, train_entries, images_root,
                        image_ext, device, batch_size=64, num_workers=2):
    """Softmax probabilities of one model on ``entries``, in their order.

    Routes on the checkpoint config: temporal pose models (windows per
    stream), pose_mlp_v2 (normalised pose v2 features), pose_mlp (102 z-
    scored numbers; scaler refit on ``train_entries``, deterministic),
    hybrid (image + pose; scaler refit the same way), cropped image
    (``data.crop``) or full-frame image. Returns (probs float32 (N, 18),
    labels list, image names list).
    """
    from .data import (
        CLASS_TO_IDX,
        CropDataset,
        PoseDataset,
        PoseV2Dataset,
        build_crop_transforms,
    )

    name = config.get("model", {}).get("name", "")
    data_cfg = config.get("data", {})
    labels = [CLASS_TO_IDX[e["position"]] for e in entries]
    names = [e["image"] for e in entries]
    model.eval()
    if name in ("pose_tcn", "pose_bigru"):
        from .pose_temporal import PoseSequences, predict_probabilities

        seqs = PoseSequences(entries, max_gap=data_cfg.get("max_gap", 5))
        probs = predict_probabilities(
            model, seqs, data_cfg.get("window", 16), device,
            angles=data_cfg.get("angles", True),
        )
        pos = {n: i for i, n in enumerate(seqs.names)}
        return probs[[pos[n] for n in names]], labels, names

    if needs_images(config) and images_root is None:
        raise ValueError(f"model {name!r} needs --images-root")
    image_size = data_cfg.get("image_size", 224)
    workers = num_workers
    if name == "pose_mlp_v2":
        ds = PoseV2Dataset(entries, augment=False,
                           angles=data_cfg.get("angles", True))
        workers = 0
    elif name == "pose_mlp":
        mean, std = fit_pose_scaler(train_entries)
        ds = PoseDataset(entries, mean, std)
        workers = 0
    elif name.startswith("hybrid_"):
        # The scaler is deterministic (train split), so recomputing it gives
        # exactly the training scaler; the relative-pose flag comes from the
        # checkpoint config.
        relative_pose = bool(data_cfg.get("relative_pose_features", False))
        mean, std = fit_pose_scaler(train_entries, relative_pose=relative_pose)
        ds = HybridDataset(
            entries, images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=image_ext, mean=mean, std=std,
            relative_pose=relative_pose,
        )
    elif data_cfg.get("crop", False):
        ds = CropDataset(
            entries, images_root,
            transform=build_crop_transforms(image_size, train=False),
            image_ext=image_ext,
            margin=data_cfg.get("crop_margin", 0.2),
        )
    else:
        ds = BJJDataset(
            entries, images_root,
            transform=build_transforms(image_size, train=False),
            image_ext=image_ext,
        )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers)
    out = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                imgs, poses, _target, _names = batch
                logits = model(imgs.to(device), poses.to(device))
            else:
                inputs, _target, _names = batch
                logits = model(inputs.to(device))
            out.append(torch.softmax(logits.float(), dim=1).cpu())
    probs = (torch.cat(out).numpy() if out
             else np.zeros((0, NUM_CLASSES), dtype=np.float32))
    return probs, labels, names


def split_metrics(labels, preds, names, entries) -> dict:
    """The metrics block shared by evaluate.py and ensemble.py."""
    return {
        "n": len(labels),
        "accuracy": round(accuracy_score(labels, preds), 4) if labels else None,
        # official metric: macro_f1_present (see macro_f1_metrics)
        **rounded_metrics(labels, preds),
        # legacy union-of-labels macro-F1 (comparable with v1-v3 reports)
        "macro_f1": round(legacy_macro_f1(labels, preds), 4) if labels else None,
        "per_stream_accuracy": per_stream_accuracy(labels, preds, names),
        "majority_vote_6frame": majority_vote_6frame(
            labels, preds, names, entries
        ),
    }


def write_split_reports(labels, preds, split_name, out_dir) -> tuple:
    """Classification report + confusion matrix; returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"{split_name}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(classification_report_text(labels, preds))
    cm_path = os.path.join(out_dir, f"{split_name}_confusion_matrix.png")
    confusion_matrix_png(labels, preds, cm_path)
    return report_path, cm_path


def evaluate_checkpoint(checkpoint_path, annotations, images_root, split_name,
                        split_config, image_ext, device, out_dir,
                        batch_size=64) -> dict:
    """Full evaluation of a checkpoint on one split. Returns the metrics dict
    and writes the classification report + confusion matrix to out_dir.
    Pose-only checkpoints (pose_mlp, pose_mlp_v2, pose_tcn, pose_bigru)
    need no images (``images_root`` may be None)."""
    model, config = load_checkpoint(checkpoint_path, device)
    entries = load_annotations(annotations)
    stream_to_split = load_split(split_config)
    splits = split_entries(entries, stream_to_split)
    split_entries_list = splits[split_name]

    probs, labels, names = split_probabilities(
        model, config, split_entries_list, splits["train"], images_root,
        image_ext, device, batch_size=batch_size,
    )
    preds = probs.argmax(axis=1).tolist()
    report_path, cm_path = write_split_reports(labels, preds, split_name, out_dir)
    metrics = {
        "split": split_name,
        **split_metrics(labels, preds, names, split_entries_list),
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
    parser.add_argument("--images-root", default=None,
                        help="image folder (not needed for pose-only models)")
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
