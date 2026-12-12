"""Release artifacts of the FROZEN pipeline (no retraining, no new numbers).

Writes into ``release/``:
- ``pose_tcn_weights.pt`` / ``crop_efficientnet_b0_weights.pt``: weights-only
  copies of the two members (``model_state`` + ``config``; the optimizer and
  scheduler state of the training checkpoints are dropped, so the crop
  model shrinks from ~49 MB to ~16 MB). ``model.load_checkpoint`` loads
  them unchanged;
- ``hmm_transitions_train.npy``: must already exist
  (``clip_inference.export_transitions``, train split only);
- ``release.yaml``: what the frozen pipeline is, file hashes, licences,
  the validation figure labelled as validation and the single test run's
  figure labelled as test.

Run from phase2/:
    PYTHONPATH=src python -m phase2.release
"""

import argparse
import hashlib
import os

import torch
import yaml

from .clip_inference import (
    MAX_GAP,
    PHASE2_DIR,
    TRAINING_FPS,
    load_frozen_config,
)

RELEASE_DIR = os.path.join(PHASE2_DIR, "release")
TEST_METRICS = {"macro_f1_present": 0.7691, "accuracy": 0.8244, "sink_rate": 0.0,
                "n": 43901, "fused_raw_macro_f1": 0.7485,
                "pose_member_macro_f1": 0.7296, "crop_member_macro_f1": 0.6425,
                "note": "TEST (streams 02, 05, 08, 10, 13, 15; all 18 classes); "
                        "single run with the frozen settings, 2026-12-12"}


def weights_only(src: str, dst: str) -> str:
    """Copy ``model_state`` + ``config`` (+ best epoch) of a checkpoint."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    slim = {"model_state": ckpt["model_state"], "config": ckpt["config"]}
    for key in ("best_epoch", "selection_metric"):
        if key in ckpt:
            slim[key] = ckpt[key]
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(slim, dst)
    return dst


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def release_manifest(files: dict, weights) -> dict:
    """The ``release.yaml`` content. ``files``: {role: path}."""
    return {
        "name": "Roll Replay BJJ position pipeline (frozen 2026-12-12)",
        "spec": "phase2/final-pipeline.md",
        "members": [
            {"role": "pose", "model": "pose_tcn", "file": os.path.basename(files["pose"]),
             "input": "16-frame windows of pose v2 features (2 x COCO-17), "
                      "centre-frame label"},
            {"role": "crop", "model": "efficientnet_b0", "file": os.path.basename(files["crop"]),
             "input": "224 px square crop around both athletes' keypoints "
                      "(c >= 0.3, +20% margin)"},
        ],
        "fusion": {"type": "log_linear", "weights": list(weights),
                   "formula": "log p = w log p_pose + (1 - w) log p_crop, renormalised"},
        "smoothing": {"type": "hmm_viterbi",
                      "transitions": os.path.basename(files["transitions"]),
                      "transitions_source": "train split only (streams 00, 03, 06, "
                                            "09, 11, 14), add-1 smoothed",
                      "max_gap_frames": MAX_GAP},
        "frame_rate_assumed_fps": TRAINING_FPS,
        "classes": "18 (phase2.data.CLASSES order)",
        "metrics": {
            "validation": {"macro_f1_present": 0.8151, "macro_f1_all18": 0.6339,
                           "sink_rate": 0.0200, "accuracy": 0.8445,
                           "note": "VALIDATION (streams 01, 04, 07, 12; 14 of 18 "
                                   "classes); w and the smoothing were chosen "
                                   "on it"},
            "test": TEST_METRICS,
            "scope": "viewpoint generalisation on the Ljubljana dataset, not "
                     "new-match generalisation; dataset poses, not estimator poses",
        },
        "licences": {
            "weights": "CC BY-NC-SA 4.0 (inherited from the dataset; non-commercial)",
            "dataset": "Ljubljana BJJ Positions Dataset, ViCoS Lab, CC BY-NC-SA 4.0; "
                       "cite Hudovernik & Skocaj, ACM MMSports'22, "
                       "doi:10.1145/3552437.3555707",
            "clip_inference_pose_estimator": "Ultralytics YOLO11 / YOLO11-pose, AGPL-3.0",
        },
        "out_of_domain": "Predictions on footage other than the Ljubljana dataset "
                         "are out-of-domain and unvalidated.",
        "sha256": {os.path.basename(p): sha256(p) for p in files.values()},
    }


def export_release(out_dir: str = RELEASE_DIR) -> dict:
    frozen = load_frozen_config()
    files = {
        "pose": weights_only(frozen["pose_checkpoint"],
                             os.path.join(out_dir, "pose_tcn_weights.pt")),
        "crop": weights_only(frozen["crop_checkpoint"],
                             os.path.join(out_dir, "crop_efficientnet_b0_weights.pt")),
        "transitions": os.path.join(out_dir, "hmm_transitions_train.npy"),
    }
    if not os.path.exists(files["transitions"]):
        raise FileNotFoundError(
            f"{files['transitions']} missing: run clip_inference.export_transitions")
    manifest = release_manifest(files, frozen["weights"])
    with open(os.path.join(out_dir, "release.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, width=100)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Export frozen release artifacts")
    parser.add_argument("--out-dir", default=RELEASE_DIR)
    args = parser.parse_args()
    manifest = export_release(args.out_dir)
    print(yaml.safe_dump(manifest["sha256"]))


if __name__ == "__main__":
    main()
