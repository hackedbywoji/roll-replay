"""Temporal pose model (v4 plan, step 2). Pose-only, CPU-friendly.

Windows of T consecutive frames of one camera stream (sorted by
``frame``; a gap of more than ``max_gap`` frames starts a new segment)
feed a TCN or a BiGRU that predicts the label of the centre frame. Every
frame of a split gets exactly one window centred on it; at segment edges
the window repeats the edge frame, so per-frame metrics are directly
comparable with step 1. Windows never cross streams or segments, and
other camera views are never used: views are frame-synchronised, so that
would leak labels from train.

Features are the step-1 pose v2 features (``data.normalized_pose_features``),
computed here in batched torch (``pose_v2_features_torch``) so the
augmentation can run on whole windows: athlete swap, flip and the view
affine are drawn once per window (one camera, one pair of athletes);
jitter, keypoint dropout and athlete dropout are drawn per frame
(detector noise flickers). The torch features match ``pose_v2_vector``
(tested).

Optional post-processing of the per-frame probabilities (within a
segment): a centred moving average, or HMM Viterbi decoding with a
transition matrix estimated on the train split only.

Run from phase2/:
    PYTHONPATH=src python -m phase2.pose_temporal \\
        --config configs/train_pose_temporal.yaml \\
        --annotations /path/to/annotations.json --out-dir runs/pose_temporal
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from .data import (
    _L_HIP,
    _L_SHOULDER,
    _R_HIP,
    _R_SHOULDER,
    CLASS_TO_IDX,
    CLASSES,
    COCO_FLIP_INDEX,
    DEFAULT_POSE_AUGMENT,
    JOINT_ANGLE_TRIPLETS,
    MIN_SCALE_DIAG_RATIO,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    _raw_pose,
    class_weights,
    load_annotations,
    load_split,
    normalize_pose_pair,
    split_entries,
    stream_of,
    swap_label,
    symmetric_class_weights,
)
from .evaluate import (
    classification_report_text,
    confusion_matrix_png,
    legacy_macro_f1,
    macro_f1_metrics,
    rounded_metrics,
)
from .model import build_pose_temporal
from .utils import get_device, seed_all

SELECTION_METRIC = "macro_f1_present"
SWAP_INDEX = torch.tensor(
    [CLASS_TO_IDX[swap_label(c)] for c in CLASSES], dtype=torch.long
)
_FLIP = torch.tensor(COCO_FLIP_INDEX, dtype=torch.long)


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------

def sequence_order(names, frames) -> np.ndarray:
    """Positions that sort entries by (stream, frame), the order every
    temporal step (windows, smoothing, Viterbi) works in."""
    return np.array(
        sorted(range(len(names)), key=lambda i: (stream_of(names[i]), frames[i])),
        dtype=np.int64,
    )


def segment_ids(names, frames, max_gap: int = 5) -> np.ndarray:
    """Segment id per entry of an already (stream, frame)-ordered sequence:
    a new stream or a frame gap > ``max_gap`` starts a new segment."""
    n = len(names)
    segment = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        new = (stream_of(names[i]) != stream_of(names[i - 1])
               or frames[i] - frames[i - 1] > max_gap)
        segment[i] = segment[i - 1] + int(new)
    return segment


class PoseSequences:
    """Normalised poses of one split, ordered by (stream, frame).

    Attributes (N = number of entries):
    - ``poses``: float32 (N, 2, 17, 3), normalised as in step 1, zeros for
      a missing athlete or keypoint; ``present``: bool (N, 2);
    - ``labels``: int64 (N,); ``names``: image names; ``frames``: int64
      (N,); ``segment``: int (N,) segment id (new stream, or a frame gap
      > ``max_gap``);
    - ``seg_start`` / ``seg_end``: first/last position of each frame's
      segment (inclusive).

    Only compact arrays are kept, never the annotation dicts: the parsed
    annotations.json is ~0.4-0.7 GB of Python objects, and holding it for
    a whole training run is what exhausted the machine's memory in the
    first step-2 run.
    """

    def __init__(self, entries, max_gap: int = 5):
        order = sorted(
            range(len(entries)),
            key=lambda i: (stream_of(entries[i]["image"]), entries[i]["frame"]),
        )
        ordered = [entries[i] for i in order]
        n = len(ordered)
        self.poses = np.zeros((n, 2, NUM_KEYPOINTS, 3), dtype=np.float32)
        self.present = np.zeros((n, 2), dtype=bool)
        for i, e in enumerate(ordered):
            pair = normalize_pose_pair(_raw_pose(e, "pose1"), _raw_pose(e, "pose2"))
            for k, p in enumerate(pair):
                if p is not None:
                    self.poses[i, k] = p
                    self.present[i, k] = True
        self.labels = np.array(
            [CLASS_TO_IDX[e["position"]] for e in ordered], dtype=np.int64
        )
        self.names = [e["image"] for e in ordered]
        self.frames = np.array([e["frame"] for e in ordered], dtype=np.int64)
        self.segment = segment_ids(self.names, self.frames, max_gap)
        self.seg_start = np.zeros(n, dtype=np.int64)
        self.seg_end = np.zeros(n, dtype=np.int64)
        if n:
            bounds = np.flatnonzero(np.diff(self.segment)) + 1
            starts = np.concatenate([[0], bounds])
            ends = np.concatenate([bounds - 1, [n - 1]])
            for s, e in zip(starts, ends):
                self.seg_start[s:e + 1] = s
                self.seg_end[s:e + 1] = e

    def __len__(self):
        return len(self.labels)

    def window_index(self, centres, window: int) -> np.ndarray:
        """(len(centres), window) positions, centre at ``window // 2``,
        clipped to the centre's segment (edge frames repeated)."""
        centres = np.asarray(centres, dtype=np.int64)
        offsets = np.arange(window) - window // 2
        idx = centres[:, None] + offsets[None, :]
        return np.clip(idx, self.seg_start[centres, None],
                       self.seg_end[centres, None])

    def batch(self, centres, window: int):
        """Tensors for windows centred at ``centres``: poses (B, T, 2, 17, 3),
        present (B, T, 2), centre labels (B,)."""
        idx = self.window_index(centres, window)
        return (
            torch.from_numpy(self.poses[idx]),
            torch.from_numpy(self.present[idx]),
            torch.from_numpy(self.labels[np.asarray(centres)]),
        )


# ---------------------------------------------------------------------------
# Batched pose v2 features and augmentation (torch)
# ---------------------------------------------------------------------------

def _torso_vec(xy, valid):
    """Shoulder-midpoint minus hip-midpoint over usable keypoints, and
    whether both midpoints exist. xy (..., 17, 2), valid (..., 17)."""
    v = valid.float()
    sh, hp = [_L_SHOULDER, _R_SHOULDER], [_L_HIP, _R_HIP]
    ns = v[..., sh].sum(-1, keepdim=True)
    nh = v[..., hp].sum(-1, keepdim=True)
    s = (xy[..., sh, :] * v[..., sh, None]).sum(-2) / ns.clamp(min=1)
    h = (xy[..., hp, :] * v[..., hp, None]).sum(-2) / nh.clamp(min=1)
    ok = (ns > 0).squeeze(-1) & (nh > 0).squeeze(-1)
    return s - h, ok


def pose_v2_features_torch(poses, present, angles: bool = True):
    """Batched ``data.pose_v2_vector``: poses (..., 2, 17, 3) normalised
    (zeros where missing), present (..., 2) -> (..., 175 or 155)."""
    poses = poses * present[..., None, None].to(poses.dtype)
    valid = (poses[..., 2] > 0) & present[..., None]
    lead = poses.shape[:-3]
    base = poses.reshape(*lead, -1)
    both = valid[..., 0, :] & valid[..., 1, :]
    d = (poses[..., 0, :, :2] - poses[..., 1, :, :2]) * both[..., None]
    dist = torch.sqrt((d**2).sum(-1, keepdim=True))
    rel = torch.cat([d, dist], dim=-1).reshape(*lead, -1)
    parts = [base, rel, present.to(poses.dtype)]
    if angles:
        xy = poses[..., :2]
        per_athlete = []
        for k in range(2):
            pxy, ok = xy[..., k, :, :], valid[..., k, :]
            feats = []
            for a, b, c in JOINT_ANGLE_TRIPLETS:
                v1 = pxy[..., a, :] - pxy[..., b, :]
                v2 = pxy[..., c, :] - pxy[..., b, :]
                n = v1.norm(dim=-1) * v2.norm(dim=-1)
                use = ok[..., a] & ok[..., b] & ok[..., c] & (n > 1e-9)
                cos = ((v1 * v2).sum(-1) / n.clamp(min=1e-12)).clamp(-1.0, 1.0)
                feats.append(torch.where(use, torch.arccos(cos) / math.pi,
                                         torch.zeros_like(cos)))
            tv, tok = _torso_vec(pxy, ok)
            n = tv.norm(dim=-1)
            use = tok & (n > 1e-9)
            unit = tv / n.clamp(min=1e-12)[..., None]
            feats += [torch.where(use, unit[..., 0], torch.zeros_like(n)),
                      torch.where(use, unit[..., 1], torch.zeros_like(n))]
            per_athlete.append(torch.stack(feats, dim=-1))
        parts += per_athlete
    return torch.cat(parts, dim=-1)


def _renormalize_single(pose):
    """Re-centre / re-scale one athlete (..., 17, 3) alone, as
    ``normalize_pose_pair`` does for a single present pose."""
    valid = pose[..., 2] > 0
    v = valid.float()
    xy = pose[..., :2]
    cnt = v.sum(-1, keepdim=True).clamp(min=1)
    centre = (xy * v[..., None]).sum(-2) / cnt
    big = torch.finfo(xy.dtype).max
    lo = torch.where(valid[..., None], xy, torch.full_like(xy, big)).amin(-2)
    hi = torch.where(valid[..., None], xy, torch.full_like(xy, -big)).amax(-2)
    diag = (hi - lo).norm(dim=-1)
    diag = torch.where(valid.any(-1), diag, torch.zeros_like(diag))
    tv, tok = _torso_vec(xy, valid)
    torso = tv.norm(dim=-1)
    has_torso = tok & (torso > 1e-6)
    scale = torch.where(has_torso,
                        torch.maximum(torso, MIN_SCALE_DIAG_RATIO * diag), diag)
    scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    out = pose.clone()
    out[..., :2] = (xy - centre[..., None, :]) / scale[..., None, None]
    out[..., :2] = out[..., :2] * v[..., None]
    return out


def augment_windows(poses, present, labels, generator=None, params=None):
    """Pose-space augmentation of whole windows (train only).

    poses (B, T, 2, 17, 3), present (B, T, 2), labels (B,). Swap
    (label X1 <-> X2), flip and the view affine are drawn per window;
    jitter, keypoint dropout and athlete dropout per frame. Same
    parameters and semantics as ``data.augment_pose``. Returns new
    tensors (inputs untouched).
    """
    cfg = dict(DEFAULT_POSE_AUGMENT)
    if params:
        cfg.update(params)
    g = generator
    B, T = poses.shape[:2]

    def rand(*shape):
        return torch.rand(*shape, generator=g)

    def unif(lo, hi, n):
        return lo + (hi - lo) * rand(n)

    poses = poses.clone()
    present = present.clone()
    labels = labels.clone()

    swap = rand(B) < cfg["swap_p"]
    if swap.any():
        poses[swap] = poses[swap][:, :, [1, 0]]
        present[swap] = present[swap][:, :, [1, 0]]
        labels[swap] = SWAP_INDEX[labels[swap]]
    flip = rand(B) < cfg["flip_p"]
    if flip.any():
        f = poses[flip][:, :, :, _FLIP]
        f[..., 0] = -f[..., 0]
        poses[flip] = f

    theta = torch.deg2rad(unif(-cfg["rotation_deg"], cfg["rotation_deg"], B))
    scale = unif(*cfg["scale_range"], B)
    sx = unif(*cfg["x_scale_range"], B)
    shear = unif(-cfg["shear"], cfg["shear"], B)
    cos, sin = torch.cos(theta), torch.sin(theta)
    rot = torch.stack([torch.stack([cos, -sin], -1),
                       torch.stack([sin, cos], -1)], -2)
    skew = torch.zeros(B, 2, 2)
    skew[:, 0, 0], skew[:, 0, 1], skew[:, 1, 1] = sx, shear, 1.0
    aff = rot @ skew * scale[:, None, None]  # (B, 2, 2)
    xy = torch.einsum("btakj,bij->btaki", poses[..., :2], aff)

    valid = (poses[..., 2] > 0) & present[..., None]
    if cfg["jitter_sigma"] > 0:
        noise = torch.randn(xy.shape, generator=g) * cfg["jitter_sigma"]
        xy = xy + noise
    poses[..., :2] = xy
    if cfg["keypoint_dropout"] > 0:
        valid = valid & ~(rand(*valid.shape) < cfg["keypoint_dropout"])
    poses = poses * valid[..., None].float()
    present = present & valid.any(-1)

    if cfg["athlete_drop_p"] > 0:
        drop = present.all(-1) & (rand(B, T) < cfg["athlete_drop_p"])
        if drop.any():
            which = (rand(B, T) < 0.5).long()  # 0: drop pose1, 1: drop pose2
            keep = 1 - which
            kept = torch.gather(
                poses, 2, keep[..., None, None, None].expand(B, T, 1, *poses.shape[3:])
            ).squeeze(2)
            kept = _renormalize_single(kept)
            new = torch.zeros_like(poses)
            new.scatter_(2, keep[..., None, None, None].expand(B, T, 1, *poses.shape[3:]),
                         kept[:, :, None])
            new_present = torch.zeros_like(present)
            new_present.scatter_(2, keep[..., None], True)
            poses = torch.where(drop[..., None, None, None], new, poses)
            present = torch.where(drop[..., None], new_present, present)
    return poses, present, labels


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

def smooth_probabilities(probs, segment, k: int):
    """Centred moving average of per-frame probabilities over ``k`` frames,
    never crossing a segment boundary (edges average what exists)."""
    if k <= 1:
        return probs.copy()
    out = np.empty_like(probs)
    half = k // 2
    bounds = np.flatnonzero(np.diff(segment)) + 1
    for s, e in zip(np.concatenate([[0], bounds]),
                    np.concatenate([bounds, [len(segment)]])):
        seg = probs[s:e]
        csum = np.vstack([np.zeros((1, seg.shape[1])), np.cumsum(seg, axis=0)])
        idx = np.arange(e - s)
        lo = np.clip(idx - half, 0, e - s)
        hi = np.clip(idx + half + 1, 0, e - s)
        out[s:e] = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    return out


def transition_matrix(labels, segment, alpha: float = 1.0) -> np.ndarray:
    """Row-stochastic (18, 18) label transitions between consecutive frames
    of the same segment, with add-``alpha`` smoothing. Fit on train only."""
    counts = np.full((NUM_CLASSES, NUM_CLASSES), alpha, dtype=np.float64)
    same = segment[1:] == segment[:-1]
    np.add.at(counts, (labels[:-1][same], labels[1:][same]), 1.0)
    return counts / counts.sum(axis=1, keepdims=True)


def viterbi_decode(probs, segment, trans, eps: float = 1e-8) -> np.ndarray:
    """Most likely label sequence per segment given per-frame posteriors
    (used as emission scores) and a transition matrix."""
    log_t = np.log(trans + eps)
    log_p = np.log(probs + eps)
    out = np.empty(len(probs), dtype=np.int64)
    bounds = np.flatnonzero(np.diff(segment)) + 1
    for s, e in zip(np.concatenate([[0], bounds]),
                    np.concatenate([bounds, [len(segment)]])):
        n = e - s
        score = log_p[s].copy()
        back = np.zeros((n, NUM_CLASSES), dtype=np.int64)
        for t in range(1, n):
            cand = score[:, None] + log_t  # (from, to)
            back[t] = cand.argmax(axis=0)
            score = cand.max(axis=0) + log_p[s + t]
        path = np.empty(n, dtype=np.int64)
        path[-1] = int(score.argmax())
        for t in range(n - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        out[s:e] = path
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def predict_probabilities(model, seqs: PoseSequences, window: int, device,
                          angles: bool = True, batch_size: int = 1024):
    """Softmax probabilities (N, 18) for every frame of ``seqs`` (in its
    (stream, frame) order), one window centred on each frame."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            centres = np.arange(start, min(start + batch_size, len(seqs)))
            poses, present, _ = seqs.batch(centres, window)
            feats = pose_v2_features_torch(poses, present, angles=angles)
            out.append(torch.softmax(model(feats.to(device)), dim=1).cpu())
    if not out:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return torch.cat(out).numpy()


def memory_mb() -> str:
    """Current and peak RSS of this process (Linux /proc), for the logs."""
    try:
        with open("/proc/self/status") as f:
            status = dict(
                line.split(":", 1) for line in f if ":" in line
            )
        rss = int(status["VmRSS"].split()[0]) // 1024
        peak = int(status["VmHWM"].split()[0]) // 1024
        return f"rss {rss} MB peak {peak} MB"
    except (OSError, KeyError, ValueError):
        return "rss n/a"


def release_memory() -> None:
    """Collect garbage and ask glibc to hand freed heap back to the OS."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _metrics_row(labels, preds) -> dict:
    m = macro_f1_metrics(labels, preds)
    return {
        "accuracy": accuracy_score(labels, preds),
        **m,
        "macro_f1": legacy_macro_f1(labels, preds),
    }


def _flat_params(cfg) -> dict:
    flat = {}
    for section, values in cfg.items():
        if isinstance(values, dict):
            for k, v in values.items():
                flat[f"{section}.{k}"] = (
                    json.dumps(v, sort_keys=True)
                    if isinstance(v, (dict, list)) else v
                )
        else:
            flat[section] = values
    return flat


def train_pose_temporal(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if (cfg["training"].get("focal_loss") or {}).get("enabled", False):
        raise ValueError("temporal pose model uses weighted CE only")
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    tr, dc = cfg["training"], cfg["data"]
    seed = tr.get("seed", 42)
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    window = dc.get("window", 16)
    max_gap = dc.get("max_gap", 5)
    angles = dc.get("angles", True)
    augment = dc.get("augment")
    entries = load_annotations(args.annotations)
    splits = split_entries(entries, load_split(args.split_config))
    train_entries, val_entries = splits["train"], splits["validation"]
    print(
        f"train={len(train_entries)} val={len(val_entries)} "
        f"test={len(splits.get('test', []))} (test untouched) "
        f"[{memory_mb()}]", flush=True
    )
    t0 = time.time()
    train_seqs = PoseSequences(train_entries, max_gap=max_gap)
    val_seqs = PoseSequences(val_entries, max_gap=max_gap)
    if not tr.get("class_weighted_loss", True):
        weights = None
    elif augment and augment.get("swap_p", 0.0) > 0:
        weights = symmetric_class_weights(train_entries)
    else:
        weights = class_weights(train_entries)
    # From here on only compact arrays are needed: drop the parsed JSON.
    del entries, splits, train_entries, val_entries
    release_memory()
    print(
        f"sequences built in {time.time() - t0:.0f}s: train segments "
        f"{int(train_seqs.segment[-1]) + 1}, val segments "
        f"{int(val_seqs.segment[-1]) + 1} [{memory_mb()}]", flush=True
    )

    model = build_pose_temporal(cfg).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(device),
        label_smoothing=tr.get("label_smoothing", 0.1),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
    )
    epochs = tr["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    patience = tr.get("patience", epochs)
    batch_size = dc.get("batch_size", 256)
    stride = max(1, int(dc.get("train_stride", 1)))

    mlflow = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(
            cfg["logging"].get("mlflow_experiment", "bjj-position-pose-temporal")
        )
        mlflow.start_run(run_name=cfg["model"].get("name", "pose_tcn"))
        mlflow.log_params({**_flat_params(cfg), "train_size": len(train_seqs),
                           "val_size": len(val_seqs)})

    best_f1, best_epoch, patience_left = -1.0, -1, patience
    best_path = os.path.join(args.out_dir, "best.pt")
    history = []
    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            # every ``stride``-th frame as a window centre, random offset
            centres = np.arange(int(rng.integers(stride)), len(train_seqs), stride)
            rng.shuffle(centres)
            total_loss, n_batches = 0.0, 0
            for start in range(0, len(centres), batch_size):
                poses, present, target = train_seqs.batch(
                    centres[start:start + batch_size], window
                )
                if augment:
                    poses, present, target = augment_windows(
                        poses, present, target, generator=gen, params=augment
                    )
                feats = pose_v2_features_torch(poses, present, angles=angles)
                optimizer.zero_grad()
                loss = criterion(model(feats.to(device)), target.to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            scheduler.step()

            probs = predict_probabilities(model, val_seqs, window, device, angles)
            preds = probs.argmax(axis=1)
            row = {"epoch": epoch, "train_loss": total_loss / max(n_batches, 1)}
            row.update({f"val_{k}": v
                        for k, v in _metrics_row(val_seqs.labels, preds).items()})
            history.append(row)
            print(
                f"epoch {epoch:2d} loss {row['train_loss']:.4f} "
                f"val acc {row['val_accuracy']:.4f} "
                f"macro-F1 present {row['val_macro_f1_present']:.4f} "
                f"all18 {row['val_macro_f1_all18']:.4f} "
                f"sink {row['val_sink_rate']:.3f} ({time.time() - t0:.0f}s) "
                f"[{memory_mb()}]",
                flush=True,
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {k: v for k, v in row.items() if k != "epoch"}, step=epoch
                )
            ckpt = {"model_state": model.state_dict(), "config": cfg,
                    "epoch": epoch, "selection_metric": SELECTION_METRIC}
            if row[f"val_{SELECTION_METRIC}"] > best_f1:
                best_f1, best_epoch = row[f"val_{SELECTION_METRIC}"], epoch
                patience_left = patience
                torch.save({**ckpt, "best_macro_f1": best_f1,
                            "best_epoch": epoch}, best_path)
            else:
                patience_left -= 1
            torch.save({**ckpt, "best_macro_f1": best_f1,
                        "best_epoch": best_epoch},
                       os.path.join(args.out_dir, "last.pt"))
            if patience_left <= 0:
                print(f"early stopping at epoch {epoch}")
                break
    finally:
        if mlflow is not None:
            mlflow.end_run()

    model.load_state_dict(
        torch.load(best_path, map_location=device, weights_only=False)["model_state"]
    )
    probs = predict_probabilities(model, val_seqs, window, device, angles)
    labels = val_seqs.labels
    raw_preds = probs.argmax(axis=1)

    # Post-processing on val: one hyperparameter each, reported next to raw.
    post = {"raw": rounded_metrics(labels, raw_preds)}
    for k in dc.get("smooth_windows", [9, 15]):
        p = smooth_probabilities(probs, val_seqs.segment, k).argmax(axis=1)
        post[f"moving_average_{k}"] = rounded_metrics(labels, p)
    trans = transition_matrix(train_seqs.labels, train_seqs.segment)
    hmm_preds = viterbi_decode(probs, val_seqs.segment, trans)
    post["hmm_viterbi"] = rounded_metrics(labels, hmm_preds)

    per_class = f1_score(labels, raw_preds, labels=list(range(NUM_CLASSES)),
                         average=None, zero_division=0)
    present = sorted(set(labels.tolist()))
    with open(os.path.join(args.out_dir, "val_classification_report.txt"), "w") as f:
        f.write(classification_report_text(labels.tolist(), raw_preds.tolist()))
    confusion_matrix_png(labels.tolist(), raw_preds.tolist(),
                         os.path.join(args.out_dir, "val_confusion_matrix.png"))
    np.save(os.path.join(args.out_dir, "val_probs.npy"), probs)
    summary = {
        "model": cfg["model"].get("name", "pose_tcn"),
        "config": args.config,
        "selection_metric": SELECTION_METRIC,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "window": window,
        "val_metrics_best": post["raw"],
        "val_accuracy": round(accuracy_score(labels, raw_preds), 4),
        "val_postprocessing": post,
        "val_f1_per_class_present": {
            CLASSES[i]: round(float(per_class[i]), 4) for i in present
        },
        "history": history,
        "train_size": len(train_seqs),
        "val_size": len(val_seqs),
        "best_checkpoint": best_path,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"BEST epoch {best_epoch}: " + json.dumps(post))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Temporal pose model (v4 step 2)")
    parser.add_argument("--config", default="configs/train_pose_temporal.yaml")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--out-dir", default="runs/pose_temporal")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override training.epochs (smoke tests)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--mlflow-uri", default="sqlite:///./mlruns/mlflow.db")
    args = parser.parse_args()
    train_pose_temporal(args)


if __name__ == "__main__":
    main()
