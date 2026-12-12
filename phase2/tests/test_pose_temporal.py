"""Tests for the temporal pose model (v4 plan, step 2)."""

import os
import types

import numpy as np
import pytest
import torch
import yaml
from phase2.data import (
    CLASS_TO_IDX,
    COCO_FLIP_INDEX,
    NUM_CLASSES,
    load_annotations,
    normalize_pose_pair,
    normalized_pose_features,
    swap_label,
)
from phase2.model import PoseBiGRU, PoseTCN, build_pose_temporal, load_checkpoint
from phase2.pose_temporal import (
    PoseSequences,
    _renormalize_single,
    augment_windows,
    pose_v2_features_torch,
    smooth_probabilities,
    train_pose_temporal,
    transition_matrix,
    viterbi_decode,
)

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "fixtures", "annotations_sample.json")
SPLIT = os.path.join(HERE, "..", "configs", "split.yaml")
CONFIG = os.path.join(HERE, "..", "configs", "train_pose_temporal.yaml")
NO_AUG = {
    "swap_p": 0.0, "flip_p": 0.0, "rotation_deg": 0.0,
    "scale_range": [1.0, 1.0], "x_scale_range": [1.0, 1.0], "shear": 0.0,
    "jitter_sigma": 0.0, "keypoint_dropout": 0.0, "athlete_drop_p": 0.0,
}


def _pose(seed, size=100.0):
    """A (17, 3) pixel pose, all keypoints confident, upright torso."""
    rng = np.random.default_rng(seed)
    p = np.zeros((17, 3), dtype=np.float32)
    p[:, :2] = rng.uniform(0, size, size=(17, 2)) + 300.0
    p[[5, 6], :2] = np.array([[0.4, 0.1], [0.6, 0.1]]) * size + 300.0
    p[[11, 12], :2] = np.array([[0.4, 0.9], [0.6, 0.9]]) * size + 300.0
    p[:, 2] = 0.9
    return p


def _seq_entries():
    """Two streams; stream 00 has a frame gap of 10 (two segments)."""
    entries = []
    frames = {"00": [1, 2, 3, 4, 14, 15], "01": [1, 2, 3]}
    for s, fr in frames.items():
        for f in fr:
            entries.append({
                "image": f"{s}{f:05d}", "frame": f,
                "position": "mount1" if f < 10 else "mount2",
                "pose1": _pose(f).tolist(), "pose2": _pose(f + 50).tolist(),
            })
    return entries[::-1]  # unsorted on purpose


def test_sequences_order_segments_and_windows():
    seqs = PoseSequences(_seq_entries(), max_gap=5)
    assert seqs.names[0] == "0000001" and seqs.names[-1] == "0100003"
    assert seqs.segment.tolist() == [0, 0, 0, 0, 1, 1, 2, 2, 2]
    assert seqs.frames.tolist() == [1, 2, 3, 4, 14, 15, 1, 2, 3]
    assert not hasattr(seqs, "entries")  # no annotation dicts kept alive
    idx = seqs.window_index([0, 4, 8], window=4)  # offsets -2..+1
    assert idx.tolist() == [[0, 0, 0, 1], [4, 4, 4, 5], [6, 7, 8, 8]]
    poses, present, labels = seqs.batch([1, 5], window=4)
    assert poses.shape == (2, 4, 2, 17, 3) and present.shape == (2, 4, 2)
    assert labels.tolist() == [CLASS_TO_IDX["mount1"], CLASS_TO_IDX["mount2"]]


def test_torch_features_match_numpy():
    entries = load_annotations(SAMPLE)
    seqs = PoseSequences(entries)
    feats = pose_v2_features_torch(torch.from_numpy(seqs.poses),
                                   torch.from_numpy(seqs.present))
    by_name = {e["image"]: e for e in entries}
    expected = np.stack([normalized_pose_features(by_name[n]) for n in seqs.names])
    np.testing.assert_allclose(feats.numpy(), expected, atol=2e-5)
    feats = pose_v2_features_torch(torch.from_numpy(seqs.poses),
                                   torch.from_numpy(seqs.present), angles=False)
    assert feats.shape == (len(seqs), 155)


def test_renormalize_single_matches_numpy():
    for e in load_annotations(SAMPLE)[:30]:
        p = np.asarray(e.get("pose1") or e["pose2"], dtype=np.float32)
        n, _ = normalize_pose_pair(p, None)
        shifted = n.copy()
        ok = n[:, 2] > 0
        shifted[ok, :2] = n[ok, :2] * 1.7 + 0.4
        expected, _ = normalize_pose_pair(shifted, None, conf_threshold=0.0)
        got = _renormalize_single(torch.from_numpy(shifted)).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-5)


def _window_batch():
    seqs = PoseSequences(_seq_entries())
    return seqs.batch([1, 2, 5], window=4)


def test_augment_no_aug_is_identity():
    poses, present, labels = _window_batch()
    p, pr, lab = augment_windows(poses, present, labels, params=NO_AUG)
    torch.testing.assert_close(p, poses)
    assert torch.equal(pr, present) and torch.equal(lab, labels)


def test_augment_swap_and_flip_per_window():
    poses, present, labels = _window_batch()
    p, _, lab = augment_windows(poses, present, labels,
                                params={**NO_AUG, "swap_p": 1.0})
    torch.testing.assert_close(p[:, :, 0], poses[:, :, 1])
    assert lab.tolist() == [CLASS_TO_IDX[swap_label("mount1")]] * 2 + [
        CLASS_TO_IDX[swap_label("mount2")]]
    p, _, _ = augment_windows(poses, present, labels,
                              params={**NO_AUG, "flip_p": 1.0})
    torch.testing.assert_close(p[..., 0], -poses[:, :, :, COCO_FLIP_INDEX, 0])


def test_augment_affine_same_within_window():
    """Without per-frame noise, one window gets one affine: frames that
    are identical before stay identical after."""
    poses, present, labels = _window_batch()
    params = {**NO_AUG, "rotation_deg": 25.0, "x_scale_range": [0.6, 1.4]}
    g = torch.Generator().manual_seed(0)
    p, _, _ = augment_windows(poses, present, labels, generator=g, params=params)
    # window 0 = positions [0, 0, 1, 2]: the repeated edge frame
    torch.testing.assert_close(p[0, 0], p[0, 1])
    assert not torch.allclose(p[0, 0], poses[0, 0])


def test_augment_athlete_drop_and_missing_stay_zero():
    poses, present, labels = _window_batch()
    poses[:, :, 0, 3] = 0.0
    g = torch.Generator().manual_seed(1)
    p, pr, _ = augment_windows(poses, present, labels, generator=g,
                               params={**NO_AUG, "athlete_drop_p": 1.0,
                                       "rotation_deg": 10.0})
    assert pr.sum(-1).eq(1).all()  # exactly one athlete left everywhere
    assert (p[~pr] == 0).all()
    feats = pose_v2_features_torch(p, pr)
    assert torch.isfinite(feats).all()
    kept_xy = p[..., :2][pr]
    valid = p[..., 2][pr] > 0
    centre = (kept_xy * valid[..., None]).sum(-2) / valid.sum(-1, keepdim=True)
    torch.testing.assert_close(centre, torch.zeros_like(centre), atol=1e-5,
                               rtol=0)


def test_smoothing_respects_segments():
    probs = np.zeros((6, NUM_CLASSES))
    probs[:3, 0] = 1.0
    probs[3:, 1] = 1.0
    seg = np.array([0, 0, 0, 1, 1, 1])
    out = smooth_probabilities(probs, seg, 5)
    np.testing.assert_allclose(out, probs)  # nothing leaks across the cut
    probs[1] = 0.0
    probs[1, 2] = 1.0
    out = smooth_probabilities(probs, seg, 3)
    assert out[1].argmax() == 0  # isolated spike smoothed away
    np.testing.assert_allclose(out.sum(1), 1.0)


def test_transition_matrix_and_viterbi():
    labels = np.array([0, 0, 0, 1, 1, 5, 5])
    seg = np.array([0, 0, 0, 0, 0, 1, 1])
    t = transition_matrix(labels, seg, alpha=0.0 + 1e-9)
    assert t[0, 0] == pytest.approx(2 / 3, abs=1e-6)
    assert t[1, 5] == pytest.approx(0.0, abs=1e-6)  # never across segments
    np.testing.assert_allclose(t.sum(1), 1.0)
    # a single noisy frame is removed by a sticky transition matrix
    sticky = np.full((NUM_CLASSES, NUM_CLASSES), 0.01 / (NUM_CLASSES - 1))
    np.fill_diagonal(sticky, 0.99)
    probs = np.full((5, NUM_CLASSES), 0.01)
    probs[:, 0] = 0.8
    probs[2] = 0.01
    probs[2, 3] = 0.6
    out = viterbi_decode(probs / probs.sum(1, keepdims=True),
                         np.zeros(5, dtype=int), sticky)
    assert out.tolist() == [0] * 5


@pytest.mark.parametrize("cls", [PoseTCN, PoseBiGRU])
def test_temporal_models_forward(cls):
    model = cls()
    out = model(torch.randn(3, 16, 175))
    assert out.shape == (3, NUM_CLASSES)


def test_tcn_receptive_field_is_centre_plus_minus_7():
    """Kernel 3, dilations 1/2/4: the centre frame (index 8 of 16) sees
    offsets -7..+7. Frame 0 (offset -8) is outside the field."""
    model = PoseTCN().eval()
    x = torch.randn(1, 16, 175)
    with torch.no_grad():
        ref = model(x)
        inside, outside = x.clone(), x.clone()
        inside[0, 1] += 10.0
        outside[0, 0] += 10.0
        assert not torch.allclose(model(inside), ref)
        torch.testing.assert_close(model(outside), ref)


def test_train_pose_temporal_smoke(tmp_path):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    assert cfg["model"]["name"] == "pose_tcn" and cfg["data"]["window"] == 16
    cfg["training"]["epochs"] = 2
    cfg["data"]["batch_size"] = 64
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    args = types.SimpleNamespace(
        config=str(cfg_path), annotations=SAMPLE, split_config=SPLIT,
        out_dir=str(tmp_path / "run"), epochs=None, device="cpu",
        no_mlflow=True, mlflow_uri=None,
    )
    summary = train_pose_temporal(args)
    assert summary["epochs_run"] == 2
    assert {"raw", "moving_average_9", "hmm_viterbi"} <= set(
        summary["val_postprocessing"])
    model, config = load_checkpoint(summary["best_checkpoint"],
                                    torch.device("cpu"))
    assert isinstance(model, PoseTCN)
    assert isinstance(build_pose_temporal(
        {**config, "model": {**config["model"], "name": "pose_bigru"}}),
        PoseBiGRU)
