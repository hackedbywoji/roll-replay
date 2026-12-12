"""Temporal post-processing of fused member probabilities (v4 step 5).

Takes the per-member probabilities that ``phase2.ensemble`` saves
(``<split>_member_probs.npz``: names, labels, member0, member1, ... in
split order), fuses them with fixed weights (no tuning here), and applies
the same post-processing as step 2 (``pose_temporal``), on the same
segments: entries sorted by (stream, frame), a new stream or a frame gap
> ``max_gap`` starts a segment, nothing crosses a segment boundary.

- ``raw``: argmax of the fused probabilities;
- ``moving_average_<k>``: centred moving average over ``k`` frames;
- ``hmm_viterbi``: Viterbi decoding with an add-1 transition matrix
  estimated on the TRAIN split labels only.

On validation all variants are reported (that is where the choice is
made). On test only the frozen ``--final`` variant is computed, so the
single test run cannot be used to pick between them.

Run from phase2/:
    PYTHONPATH=src python -m phase2.fused_smoothing \\
        --member-probs runs/fusion_pose_crop/validation_member_probs.npz \\
        --annotations /path/to/annotations.json --split validation \\
        --weights 0.75 0.25 --out-dir runs/fusion_pose_crop_smoothed
"""

import argparse
import json
import os

import numpy as np

from .data import CLASS_TO_IDX, CLASSES, load_split, stream_of
from .ensemble import FUSIONS, fuse
from .evaluate import rounded_metrics
from .pose_temporal import (
    segment_ids,
    sequence_order,
    smooth_probabilities,
    transition_matrix,
    viterbi_decode,
)

_META_KEYS = ("image", "frame", "position")


def load_annotation_meta(path: str) -> list:
    """annotations.json reduced to image/frame/position per entry.

    Pose arrays are dropped as each object is parsed, so peak memory is
    the file text plus a compact list (the full parse is ~0.5 GB of
    Python objects; only the metadata is needed here)."""
    with open(path, encoding="utf-8") as f:
        entries = json.load(
            f,
            object_hook=lambda o: (
                {k: o[k] for k in _META_KEYS} if "image" in o else o
            ),
        )
    if not isinstance(entries, list):
        raise TypeError(f"expected a JSON array in {path}")
    return entries


def train_transitions(entries, stream_to_split, max_gap: int = 5,
                      alpha: float = 1.0) -> np.ndarray:
    """Transition matrix from the train split only, on step-2 segments."""
    train = [e for e in entries
             if stream_to_split.get(stream_of(e["image"])) == "train"]
    if not train:
        raise ValueError("no train entries: cannot estimate transitions")
    names = [e["image"] for e in train]
    frames = [e["frame"] for e in train]
    order = sequence_order(names, frames)
    names = [names[i] for i in order]
    frames = np.asarray(frames, dtype=np.int64)[order]
    labels = np.array([CLASS_TO_IDX[train[i]["position"]] for i in order],
                      dtype=np.int64)
    return transition_matrix(labels, segment_ids(names, frames, max_gap), alpha)


def postprocess(fused, names, frames, trans=None, smooth_windows=(),
                variants=None, max_gap: int = 5) -> dict:
    """Predictions of each post-processing variant, in INPUT order.

    ``fused`` (N, 18) probabilities, ``names``/``frames`` per row (any
    order; sorted internally by (stream, frame)). ``variants`` limits the
    output (default: raw, every moving average, and hmm_viterbi if
    ``trans`` is given). Returns {variant: int64 (N,)}.
    """
    frames = np.asarray(frames, dtype=np.int64)
    order = sequence_order(names, frames)
    seg = segment_ids([names[i] for i in order], frames[order], max_gap)
    probs = np.asarray(fused, dtype=np.float64)[order]
    wanted = ["raw", *[f"moving_average_{k}" for k in smooth_windows]]
    if trans is not None:
        wanted.append("hmm_viterbi")
    if variants is not None:
        unknown = set(variants) - set(wanted)
        if unknown:
            raise ValueError(f"unknown/unavailable variants: {sorted(unknown)}")
        wanted = [v for v in wanted if v in variants]
    out = {}
    for v in wanted:
        if v == "raw":
            p = probs.argmax(axis=1)
        elif v == "hmm_viterbi":
            p = viterbi_decode(probs, seg, trans)
        else:
            k = int(v.rsplit("_", 1)[1])
            p = smooth_probabilities(probs, seg, k).argmax(axis=1)
        back = np.empty(len(p), dtype=np.int64)
        back[order] = p
        out[v] = back
    return out


def load_member_probs(path: str):
    """(names list, labels int64 array, [member probs]) from an ensemble npz."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        labels = z["labels"].astype(np.int64)
        keys = sorted((k for k in z.files if k.startswith("member")),
                      key=lambda k: int(k[len("member"):]))
        members = [z[k] for k in keys]
    if not members:
        raise ValueError(f"no member arrays in {path}")
    return names, labels, members


def run(member_probs_path, annotations, split_config, split, weights,
        fusion="log_linear", smooth_windows=(9, 15), final="hmm_viterbi",
        max_gap: int = 5, out_dir=None) -> dict:
    """Fuse, post-process and score one split. See module docstring."""
    if fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}")
    names, labels, members = load_member_probs(member_probs_path)
    if len(weights) != len(members):
        raise ValueError(f"{len(members)} members but {len(weights)} weights")
    stream_to_split = load_split(split_config)
    bad = {stream_of(n) for n in names
           if stream_to_split.get(stream_of(n)) != split}
    if bad:
        raise ValueError(f"member probs contain streams not in {split!r}: {bad}")
    entries = load_annotation_meta(annotations)
    meta = {e["image"]: e for e in entries}
    missing = [n for n in names if n not in meta]
    if missing:
        raise ValueError(f"{len(missing)} names not in annotations, e.g. {missing[0]}")
    ann_labels = np.array([CLASS_TO_IDX[meta[n]["position"]] for n in names])
    if not np.array_equal(ann_labels, labels):
        raise ValueError("npz labels disagree with annotations")
    frames = [meta[n]["frame"] for n in names]

    trans = None
    if final == "hmm_viterbi" or split != "test":
        trans = train_transitions(entries, stream_to_split, max_gap)
    del entries, meta

    fused = fuse(members, list(weights), fusion)
    variants = [final] if split == "test" else None
    preds = postprocess(fused, names, frames, trans, smooth_windows,
                        variants=variants, max_gap=max_gap)
    if final not in preds:
        raise ValueError(f"final variant {final!r} not computed; options: "
                         f"{sorted(preds)}")
    results = {
        v: {"accuracy": round(float((p == labels).mean()), 4),
            **rounded_metrics(labels.tolist(), p.tolist())}
        for v, p in preds.items()
    }
    summary = {
        "split": split,
        "member_probs": member_probs_path,
        "fusion": fusion,
        "weights": list(weights),
        "max_gap": max_gap,
        "final": final,
        "n": len(names),
        "variants": results,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{split}_smoothed_metrics.json"),
                  "w") as f:
            json.dump(summary, f, indent=2)
        np.savez_compressed(
            os.path.join(out_dir, f"{split}_final_predictions.npz"),
            names=np.array(names), labels=labels, preds=preds[final],
            pred_classes=np.array([CLASSES[i] for i in preds[final]]),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Fuse saved member probabilities and apply temporal smoothing"
    )
    parser.add_argument("--member-probs", required=True,
                        help="<split>_member_probs.npz written by phase2.ensemble")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--weights", type=float, nargs="+", required=True,
                        help="member weights in npz order (e.g. 0.75 0.25)")
    parser.add_argument("--fusion", default="log_linear", choices=FUSIONS)
    parser.add_argument("--smooth-windows", type=int, nargs="*", default=[9, 15])
    parser.add_argument("--final", default="hmm_viterbi",
                        help="variant whose predictions are saved (frozen "
                             "on validation; the only one computed on test)")
    parser.add_argument("--max-gap", type=int, default=5)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    summary = run(args.member_probs, args.annotations, args.split_config,
                  args.split, args.weights, args.fusion, args.smooth_windows,
                  args.final, args.max_gap, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
