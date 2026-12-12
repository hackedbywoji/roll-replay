"""Ensemble / late-fusion evaluation (v1-v3 ensemble and v4 step 4).

Combines the softmax probabilities of N checkpoints and reports accuracy,
``macro_f1_present`` / ``macro_f1_all18`` / ``sink_rate`` (plus the legacy
union macro-F1, the per-class report, confusion matrix, per-stream
accuracy and the 6-frame majority vote) on one split. Each checkpoint's
own config decides how it is fed (``load_checkpoint`` rebuilds the right
architecture):

- full-frame image-only and hybrid members share ONE image pass: a single
  HybridDataset with 153-dim (relative) pose features. The pose scaler is
  column-wise, so the first 102 columns of the 153-dim scaler are exactly
  the 102-dim scaler: a v1 hybrid reads the first 102 numbers, a v3 hybrid
  all 153, an image-only member ignores the poses;
- cropped-image members (``data.crop``, step 3) and pose-only members
  (pose_mlp, pose_mlp_v2, pose_tcn, pose_bigru; no images) are run on
  their own with ``evaluate.split_probabilities``.

Fusion (config key ``fusion``):
- ``mean_prob`` (default, the v1-v3 ensemble): weighted mean of the
  probabilities;
- ``log_linear`` (step 4): ``log p = sum_i w_i log p_i`` (weights
  normalised), then renormalised. With two members this is
  ``w log p_pose + (1 - w) log p_img``.

``--search-weight`` (two members, validation only) evaluates the fusion
weight of the first member on a grid and reports the best by
``macro_f1_present``: one parameter, chosen on val, then frozen for the
single test evaluation. Per-member probabilities are saved
(``<split>_member_probs.npz``) so the search does not re-run the models.

Image size must be the same for all image members (all configs use 224);
anything else is rejected rather than silently rescaled.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score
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
    POSE_ONLY_MODELS,
    legacy_macro_f1,
    rounded_metrics,
    split_metrics,
    split_probabilities,
    write_split_reports,
)
from .model import load_checkpoint
from .utils import get_device

FUSIONS = ("mean_prob", "log_linear")


def average_probabilities(logits_list, weights) -> torch.Tensor:
    """Weighted mean of per-member softmax probabilities.

    ``logits_list`` is a list of (batch, 18) tensors, ``weights`` a list
    of positive numbers (normalised inside). Returns (batch, 18) with
    rows summing to 1.
    """
    w = _check_weights(logits_list, weights)
    probs = torch.zeros_like(logits_list[0], dtype=torch.float32)
    for logits, wi in zip(logits_list, w):
        probs += wi * F.softmax(logits.float(), dim=1)
    return probs


def log_linear_fusion(logits_list, weights) -> torch.Tensor:
    """Weighted geometric mean of per-member probabilities (step 4).

    ``softmax(sum_i w_i log_softmax(logits_i))`` with normalised weights:
    for two members, ``log p = w log p_1 + (1 - w) log p_2`` renormalised.
    Returns (batch, 18) with rows summing to 1.
    """
    w = _check_weights(logits_list, weights)
    total = torch.zeros_like(logits_list[0], dtype=torch.float32)
    for logits, wi in zip(logits_list, w):
        total += wi * F.log_softmax(logits.float(), dim=1)
    return F.softmax(total, dim=1)


def _check_weights(logits_list, weights) -> torch.Tensor:
    if not logits_list:
        raise ValueError("need at least one member")
    if len(logits_list) != len(weights):
        raise ValueError("logits and weights must have the same length")
    w = torch.tensor(weights, dtype=torch.float32)
    if (w <= 0).any():
        raise ValueError("ensemble weights must be positive")
    return w / w.sum()


def fuse(member_probs, weights, fusion: str = "mean_prob") -> np.ndarray:
    """Fuse per-member probability arrays (each (N, 18)) -> (N, 18)."""
    if fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}; use one of {FUSIONS}")
    logits = [torch.from_numpy(np.log(np.clip(p, 1e-12, None)))
              for p in member_probs]
    fn = average_probabilities if fusion == "mean_prob" else log_linear_fusion
    return fn(logits, weights).numpy()


def search_fusion_weight(member_probs, labels, fusion: str = "log_linear",
                         grid=None) -> dict:
    """Grid search of the first member's weight ``w`` for a 2-member fusion
    (the second gets ``1 - w``). ``w`` = 0 or 1 means a single member.
    Returns {"grid": [{w, macro_f1_present, macro_f1_all18, sink_rate}],
    "best_w": ..., "best": ...}; the best is chosen by macro_f1_present
    (ties: the w closest to 0.5). Use on validation only."""
    if len(member_probs) != 2:
        raise ValueError("weight search needs exactly two members")
    grid = np.round(np.linspace(0.0, 1.0, 21), 2) if grid is None else grid
    rows = []
    for w in grid:
        w = float(w)
        if w <= 0.0:
            preds = member_probs[1].argmax(axis=1)
        elif w >= 1.0:
            preds = member_probs[0].argmax(axis=1)
        else:
            preds = fuse(member_probs, [w, 1.0 - w], fusion).argmax(axis=1)
        rows.append({"w": w, **rounded_metrics(labels, preds.tolist())})
    best = max(rows, key=lambda r: (r["macro_f1_present"], -abs(r["w"] - 0.5)))
    return {"fusion": fusion, "grid": rows, "best_w": best["w"], "best": best}


def load_ensemble(config_path: str, device: torch.device) -> list:
    """Load the members of an ensemble config.

    Returns a list of dicts with the checkpoint path, weight, model,
    checkpoint config, and the routing flags (``kind``: "shared" for
    full-frame image/hybrid members, "crop" or "pose"; ``is_hybrid``,
    ``relative_pose``, ``image_size``). All image members must share one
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
        data_cfg = ckpt_config.get("data", {})
        name = model_cfg.get("name", "")
        is_hybrid = name.startswith("hybrid_")
        if name in POSE_ONLY_MODELS:
            kind = "pose"
        elif data_cfg.get("crop", False):
            kind = "crop"
        else:
            kind = "shared"
        loaded.append(
            {
                "checkpoint": path,
                "weight": weight,
                "model": model,
                "config": ckpt_config,
                "kind": kind,
                "is_hybrid": is_hybrid,
                "relative_pose": bool(
                    data_cfg.get("relative_pose_features", False)
                ),
                "image_size": data_cfg.get("image_size", 224),
            }
        )
    sizes = {m["image_size"] for m in loaded if m["kind"] != "pose"}
    if len(sizes) > 1:
        raise ValueError(f"ensemble members disagree on image size: {sizes}")
    return loaded


def load_fusion(config_path: str) -> str:
    """The ``fusion`` key of an ensemble config (default ``mean_prob``)."""
    with open(config_path, encoding="utf-8") as f:
        fusion = (yaml.safe_load(f) or {}).get("fusion", "mean_prob")
    if fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}; use one of {FUSIONS}")
    return fusion


def _shared_pass(members, split_entries_list, train_entries, images_root,
                 image_ext, device, batch_size):
    """One image pass for all full-frame image/hybrid members; returns
    {member index: probs (N, 18)}."""
    idx = [i for i, m in enumerate(members) if m["kind"] == "shared"]
    if not idx:
        return {}
    if images_root is None:
        raise ValueError("image members need --images-root")
    image_size = members[idx[0]]["image_size"]
    mean, std = fit_pose_scaler(train_entries, relative_pose=True)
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
    out = {i: [] for i in idx}
    with torch.no_grad():
        for imgs, poses, _target, _names in loader:
            imgs = imgs.to(device)
            poses = poses.to(device)
            for i in idx:
                member = members[i]
                member["model"].eval()
                if member["is_hybrid"]:
                    pose_in = (
                        poses if member["relative_pose"] else poses[:, :POSE_DIM]
                    )
                    logits = member["model"](imgs, pose_in)
                else:
                    logits = member["model"](imgs)
                out[i].append(F.softmax(logits.float(), dim=1).cpu())
    return {i: torch.cat(v).numpy() for i, v in out.items()}


def member_probabilities(members, split_entries_list, train_entries,
                         images_root, image_ext, device, batch_size=64):
    """Per-member probabilities (list of (N, 18) arrays), labels and names,
    all in ``split_entries_list`` order."""
    probs = _shared_pass(members, split_entries_list, train_entries,
                         images_root, image_ext, device, batch_size)
    labels = names = None
    for i, member in enumerate(members):
        if member["kind"] == "shared":
            continue
        p, labels, names = split_probabilities(
            member["model"], member["config"], split_entries_list,
            train_entries, images_root, image_ext, device,
            batch_size=batch_size,
        )
        probs[i] = p
    if labels is None:
        from .data import CLASS_TO_IDX

        labels = [CLASS_TO_IDX[e["position"]] for e in split_entries_list]
        names = [e["image"] for e in split_entries_list]
    return [probs[i] for i in range(len(members))], labels, names


def evaluate_ensemble(members, annotations, images_root, split_name,
                      split_config, image_ext, device, out_dir,
                      batch_size=64, fusion: str = "mean_prob",
                      search_weight: bool = False) -> dict:
    """Evaluate a fused ensemble on one split.

    ``members`` is the list returned by ``load_ensemble``. Returns the
    metrics dict and writes the classification report, confusion matrix,
    metrics JSON and per-member probabilities to ``out_dir``. Per-member
    single-model metrics are included, so the fusion can be compared
    with its parts. With ``search_weight`` (two members, validation only)
    the fusion weight is searched and the best one is used and reported.
    """
    if search_weight and split_name != "validation":
        raise ValueError("fusion weights are tuned on validation only, never test")
    entries = load_annotations(annotations)
    splits = split_entries(entries, load_split(split_config))
    split_entries_list = splits[split_name]

    mprobs, labels, names = member_probabilities(
        members, split_entries_list, splits["train"], images_root, image_ext,
        device, batch_size=batch_size,
    )
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, f"{split_name}_member_probs.npz"),
        names=np.array(names), labels=np.array(labels),
        **{f"member{i}": p for i, p in enumerate(mprobs)},
    )

    weights = [m["weight"] for m in members]
    search = None
    if search_weight:
        search = search_fusion_weight(mprobs, labels, fusion)
        w = search["best_w"]
        weights = [max(w, 1e-6), max(1.0 - w, 1e-6)]
        with open(os.path.join(out_dir, f"{split_name}_weight_search.json"),
                  "w") as f:
            json.dump(search, f, indent=2)
    preds = fuse(mprobs, weights, fusion).argmax(axis=1).tolist()

    report_path, cm_path = write_split_reports(labels, preds, split_name, out_dir)
    member_metrics = []
    for member, p, wi in zip(members, mprobs, weights):
        mpreds = p.argmax(axis=1).tolist()
        member_metrics.append(
            {
                "checkpoint": member["checkpoint"],
                "kind": member["kind"],
                "weight": wi,
                "accuracy": round(accuracy_score(labels, mpreds), 4)
                if labels else None,
                **rounded_metrics(labels, mpreds),
                # legacy union-of-labels macro-F1 (v1-v3 comparable)
                "macro_f1": round(legacy_macro_f1(labels, mpreds), 4)
                if labels else None,
            }
        )
    metrics = {
        "split": split_name,
        "fusion": fusion,
        "weights": weights,
        "members": member_metrics,
        **split_metrics(labels, preds, names, split_entries_list),
        "report": report_path,
        "confusion_matrix": cm_path,
    }
    if search is not None:
        metrics["weight_search"] = {"best_w": search["best_w"],
                                    "best": search["best"]}
    with open(os.path.join(out_dir, f"{split_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an ensemble / late fusion of checkpoints"
    )
    parser.add_argument("--config", required=True,
                        help="ensemble YAML (members: checkpoint + weight; "
                             "optional fusion: mean_prob | log_linear)")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", default=None,
                        help="image folder (not needed if all members are pose-only)")
    parser.add_argument("--image-ext", default=".jpg")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/ensemble")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--search-weight", action="store_true",
                        help="grid-search the 2-member fusion weight (val only)")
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
        fusion=load_fusion(args.config),
        search_weight=args.search_weight,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

