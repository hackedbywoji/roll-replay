"""Tests for pose v2 (v4 plan, step 1): normalised features, pose-space
augmentation, PoseMLPv2, its config and the pose v2 trainer."""

import json
import os
import types

import numpy as np
import pytest
import torch
import yaml
from phase2.data import (
    ANGLE_DIM,
    CLASS_TO_IDX,
    CLASSES,
    COCO_FLIP_INDEX,
    MIN_SCALE_DIAG_RATIO,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    POSE_DIM,
    REL_POSE_DIM,
    PoseV2Dataset,
    augment_pose,
    load_annotations,
    normalize_pose_pair,
    normalized_pose_features,
    pose_v2_dim,
    pose_v2_worker_init_fn,
    swap_label,
    symmetric_class_weights,
)
from phase2.model import PoseMLPv2, build_pose_mlp_v2, load_checkpoint
from phase2.pose_v2 import train_pose_v2
from torch import nn

from phase2 import data as data_mod

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "fixtures", "annotations_sample.json")
SPLIT = os.path.join(HERE, "..", "configs", "split.yaml")
CONFIG = os.path.join(HERE, "..", "configs", "train_pose_mlp_v2.yaml")

NO_AUG = {
    "swap_p": 0.0, "flip_p": 0.0, "rotation_deg": 0.0,
    "scale_range": [1.0, 1.0], "x_scale_range": [1.0, 1.0], "shear": 0.0,
    "jitter_sigma": 0.0, "keypoint_dropout": 0.0, "athlete_drop_p": 0.0,
}


def _pose(seed=0, offset=(300.0, 200.0), size=100.0):
    """A plausible (17, 3) pixel pose with all keypoints confident."""
    rng = np.random.default_rng(seed)
    p = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    p[:, :2] = rng.uniform(0, size, size=(NUM_KEYPOINTS, 2)) + offset
    # upright torso of ~0.8 * size, so the scale floor does not trigger
    p[[5, 6], :2] = np.array([[0.4, 0.1], [0.6, 0.1]]) * size + offset
    p[[11, 12], :2] = np.array([[0.4, 0.9], [0.6, 0.9]]) * size + offset
    p[:, 2] = 0.9
    return p


def _entry(p1, p2, position="mount1"):
    e = {"image": "0000001", "position": position, "frame": 1}
    if p1 is not None:
        e["pose1"] = p1.reshape(-1).tolist()
    if p2 is not None:
        e["pose2"] = p2.reshape(-1).tolist()
    return e


# --- features ---------------------------------------------------------------

def test_dims():
    assert pose_v2_dim(True) == POSE_DIM + REL_POSE_DIM + 2 + ANGLE_DIM == 175
    assert pose_v2_dim(False) == 155
    e = _entry(_pose(0), _pose(1))
    assert normalized_pose_features(e).shape == (175,)
    assert normalized_pose_features(e, angles=False).shape == (155,)


def test_scale_and_translation_invariance():
    p1, p2 = _pose(0), _pose(1, offset=(350.0, 210.0))
    a = normalized_pose_features(_entry(p1, p2))
    q1, q2 = p1.copy(), p2.copy()
    for q in (q1, q2):  # same pair at 2.5x resolution, shifted
        q[:, :2] = q[:, :2] * 2.5 + np.array([1000.0, -50.0])
    b = normalized_pose_features(_entry(q1, q2))
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_low_confidence_and_missing_pose_are_zero_with_flags():
    p1 = _pose(0)
    p1[3, 2] = 0.1  # below CONF_THRESHOLD
    f = normalized_pose_features(_entry(p1, None))
    pose1 = f[:51].reshape(NUM_KEYPOINTS, 3)
    np.testing.assert_array_equal(pose1[3], 0.0)
    assert np.all(f[51:102] == 0.0)  # pose2 missing -> zeros
    assert np.all(f[102:153] == 0.0)  # no relative features
    np.testing.assert_array_equal(f[153:155], [1.0, 0.0])
    assert np.isfinite(f).all()


def test_no_pose_at_all_is_all_zero():
    f = normalized_pose_features(_entry(None, None))
    assert f.shape == (175,) and not f.any()


def test_centred_and_torso_scaled():
    n1, n2 = normalize_pose_pair(_pose(0), _pose(1))
    pts = np.concatenate([n1[:, :2], n2[:, :2]])
    np.testing.assert_allclose(pts.mean(axis=0), 0.0, atol=1e-5)
    torso = [
        np.hypot(*(n[[5, 6], :2].mean(0) - n[[11, 12], :2].mean(0)))
        for n in (n1, n2)
    ]
    assert np.median(torso) == pytest.approx(1.0, rel=1e-4)


def test_foreshortened_torso_scale_floor():
    """A torso of 1 px in a 100 px-wide pair must not blow coordinates up."""
    p1 = _pose(0, size=100.0)
    p1[[5, 6], :2] = [350.0, 250.0]
    p1[[11, 12], :2] = [350.0, 251.0]
    n1, _ = normalize_pose_pair(p1, None)
    assert np.abs(n1[:, :2]).max() <= 1.0 / MIN_SCALE_DIAG_RATIO + 1e-4


def test_real_fixture_features_bounded():
    for e in load_annotations(SAMPLE):
        f = normalized_pose_features(e)
        assert f.shape == (175,) and np.isfinite(f).all()
        assert np.abs(f[:POSE_DIM]).max() <= 1.0 / MIN_SCALE_DIAG_RATIO + 1e-3


# --- augmentation -------------------------------------------------------------

def test_swap_label_map():
    assert swap_label("mount1") == "mount2"
    assert swap_label("takedown2") == "takedown1"
    assert swap_label("5050_guard") == "5050_guard"
    assert swap_label("standing") == "standing"
    for c in CLASSES:
        assert swap_label(c) in CLASS_TO_IDX
        assert swap_label(swap_label(c)) == c


def test_no_aug_is_identity():
    n1, n2 = normalize_pose_pair(_pose(0), _pose(1))
    a1, a2, lab = augment_pose(n1, n2, "mount1", np.random.default_rng(0), NO_AUG)
    np.testing.assert_allclose(a1, n1)
    np.testing.assert_allclose(a2, n2)
    assert lab == "mount1"


def test_swap_swaps_athletes_and_label():
    n1, n2 = normalize_pose_pair(_pose(0), _pose(1))
    params = {**NO_AUG, "swap_p": 1.0}
    a1, a2, lab = augment_pose(n1, n2, "half_guard1",
                               np.random.default_rng(0), params)
    np.testing.assert_allclose(a1, n2)
    np.testing.assert_allclose(a2, n1)
    assert lab == "half_guard2"
    _, _, lab = augment_pose(n1, n2, "5050_guard", np.random.default_rng(0),
                             params)
    assert lab == "5050_guard"


def test_flip_mirrors_and_swaps_left_right():
    n1, n2 = normalize_pose_pair(_pose(0), _pose(1))
    params = {**NO_AUG, "flip_p": 1.0}
    a1, _, lab = augment_pose(n1, n2, "mount2", np.random.default_rng(0), params)
    assert lab == "mount2"
    np.testing.assert_allclose(a1[:, 0], -n1[COCO_FLIP_INDEX, 0])
    np.testing.assert_allclose(a1[:, 1], n1[COCO_FLIP_INDEX, 1])
    b1, _, _ = augment_pose(a1, None, "mount2", np.random.default_rng(0), params)
    np.testing.assert_allclose(b1, n1, atol=1e-6)


def test_affine_keeps_missing_keypoints_zero_and_inputs_untouched():
    p1 = _pose(0)
    p1[[2, 7], 2] = 0.0
    n1, n2 = normalize_pose_pair(p1, _pose(1))
    before = n1.copy()
    a1, _, _ = augment_pose(n1, n2, "mount1", np.random.default_rng(3),
                            {"swap_p": 0.0, "flip_p": 0.0, "keypoint_dropout": 0.0,
                             "athlete_drop_p": 0.0})
    np.testing.assert_array_equal(a1[[2, 7]], 0.0)
    assert not np.allclose(a1[0, :2], n1[0, :2])
    np.testing.assert_array_equal(n1, before)


def test_athlete_drop_removes_one_and_recentres():
    n1, n2 = normalize_pose_pair(_pose(0), _pose(1))
    params = {**NO_AUG, "athlete_drop_p": 1.0}
    a1, a2, _ = augment_pose(n1, n2, "mount1", np.random.default_rng(0), params)
    assert (a1 is None) != (a2 is None)
    kept = a1 if a1 is not None else a2
    np.testing.assert_allclose(kept[:, :2].mean(axis=0), 0.0, atol=1e-5)
    f = data_mod.pose_v2_vector(a1, a2)
    assert f[153:155].sum() == 1.0


def test_symmetric_class_weights_equal_for_pairs():
    entries = load_annotations(SAMPLE)
    w = symmetric_class_weights(entries)
    assert w.shape == (NUM_CLASSES,)
    for c in CLASSES:
        assert w[CLASS_TO_IDX[c]] == pytest.approx(
            float(w[CLASS_TO_IDX[swap_label(c)]])
        )


# --- dataset ------------------------------------------------------------------

def test_dataset_shapes_and_labels():
    entries = load_annotations(SAMPLE)[:40]
    for augment in (False, True):
        ds = PoseV2Dataset(entries, augment=augment, seed=1)
        feats, label, name = ds[0]
        assert feats.shape == (175,) and feats.dtype == torch.float32
        assert 0 <= label < NUM_CLASSES and isinstance(name, str)
        assert all(torch.isfinite(ds[i][0]).all() for i in range(len(ds)))
    plain = PoseV2Dataset(entries, augment=False)
    np.testing.assert_allclose(
        plain[5][0].numpy(), normalized_pose_features(entries[5]), atol=1e-6
    )


def test_worker_init_gives_distinct_rngs(monkeypatch):
    entries = load_annotations(SAMPLE)[:4]
    draws = []
    for seed in (11, 12):
        ds = PoseV2Dataset(entries, augment=True, seed=0)
        info = types.SimpleNamespace(seed=seed, dataset=ds)
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda i=info: i)
        pose_v2_worker_init_fn(0)
        draws.append(ds[0][0].numpy())
    assert not np.allclose(draws[0], draws[1])


# --- model and config ---------------------------------------------------------

def test_pose_mlp_v2_architecture():
    model = PoseMLPv2()
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (175, 512), (512, 512), (512, 256), (256, NUM_CLASSES)
    ]
    assert sum(isinstance(m, nn.LayerNorm) for m in model.modules()) == 3
    assert sum(isinstance(m, nn.GELU) for m in model.modules()) == 3
    drops = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
    assert drops == [0.3, 0.3, 0.3]
    out = model(torch.randn(4, 175))
    assert out.shape == (4, NUM_CLASSES)


def test_v2_config_matches_plan():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    assert cfg["model"]["name"] == "pose_mlp_v2"
    assert cfg["model"]["hidden"] == [512, 512, 256]
    assert cfg["model"]["dropout"] == 0.3
    tr = cfg["training"]
    assert (tr["epochs"], tr["lr"], tr["weight_decay"]) == (60, 1e-3, 1e-4)
    assert tr["label_smoothing"] == 0.1 and tr["scheduler"] == "cosine"
    assert tr["class_weighted_loss"] is True
    assert tr["focal_loss"]["enabled"] is False
    assert cfg["data"]["batch_size"] == 512
    assert build_pose_mlp_v2(cfg).input_dim == 175


def test_train_pose_v2_smoke(tmp_path):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg["training"]["epochs"] = 2
    cfg["data"]["batch_size"] = 32
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    args = types.SimpleNamespace(
        config=str(cfg_path), annotations=SAMPLE, split_config=SPLIT,
        out_dir=str(tmp_path / "run"), epochs=None, device="cpu",
        no_mlflow=True, mlflow_uri=None,
    )
    summary = train_pose_v2(args)
    assert summary["selection_metric"] == "macro_f1_present"
    assert summary["epochs_run"] == 2
    assert 1 <= summary["best_epoch"] <= 2
    for k in ("macro_f1_present", "macro_f1_all18", "sink_rate"):
        assert 0.0 <= summary["val_metrics_best"][k] <= 1.0
    with open(tmp_path / "run" / "summary.json") as f:
        assert json.load(f)["model"] == "pose_mlp_v2"
    model, config = load_checkpoint(summary["best_checkpoint"],
                                    torch.device("cpu"))
    assert isinstance(model, PoseMLPv2)
    assert config["model"]["name"] == "pose_mlp_v2"


def test_train_pose_v2_rejects_focal(tmp_path):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg["training"]["focal_loss"]["enabled"] = True
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    args = types.SimpleNamespace(
        config=str(cfg_path), annotations=SAMPLE, split_config=SPLIT,
        out_dir=str(tmp_path / "run"), epochs=None, device="cpu",
        no_mlflow=True, mlflow_uri=None,
    )
    with pytest.raises(ValueError):
        train_pose_v2(args)
