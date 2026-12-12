"""Tests for v4 steps 3 (cropped-image branch) and 4 (late fusion), the
pose-only evaluation path, and inference hardening."""

import json
import os
import types

import numpy as np
import pytest
import torch
import yaml
from phase2.data import (
    CLASS_TO_IDX,
    NUM_CLASSES,
    CropDataset,
    build_crop_transforms,
    crop_box,
    load_annotations,
    load_split,
    split_entries,
)
from phase2.ensemble import (
    evaluate_ensemble,
    fuse,
    load_ensemble,
    load_fusion,
    log_linear_fusion,
    search_fusion_weight,
)
from phase2.evaluate import evaluate_checkpoint, needs_images
from phase2.infer import predict
from phase2.model import PoseMLPv2, build_model, build_pose_temporal
from phase2.train import _set_batchnorm_eval, train
from PIL import Image
from torch import nn

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "fixtures", "annotations_sample.json")
SPLIT = os.path.join(HERE, "..", "configs", "split.yaml")
CONFIGS = os.path.join(HERE, "..", "configs")
CPU = torch.device("cpu")


def _pose(x0, y0, w, h, conf=0.9):
    rng = np.random.default_rng(0)
    p = np.zeros((17, 3), dtype=np.float32)
    p[:, 0] = x0 + rng.uniform(0, w, 17)
    p[:, 1] = y0 + rng.uniform(0, h, 17)
    p[[0, 1], 0], p[[0, 1], 1] = [x0, x0 + w], [y0, y0 + h]  # exact extent
    p[:, 2] = conf
    return p.tolist()


# --- step 3: crops ------------------------------------------------------------

def test_crop_box_square_with_margin_inside_image():
    entry = {"pose1": _pose(400, 300, 100, 200), "pose2": _pose(450, 350, 50, 50)}
    left, top, right, bottom = crop_box(entry, (1280, 720), margin=0.2)
    assert right - left == bottom - top == 240  # 200 * 1.2
    assert (left + right) / 2 == pytest.approx(450, abs=1)
    assert (top + bottom) / 2 == pytest.approx(400, abs=1)


def test_crop_box_ignores_low_confidence_and_shifts_inside():
    pose = np.array(_pose(10, 10, 100, 100))
    pose[2] = [1200, 700, 0.1]  # far outlier, low confidence: ignored
    left, top, right, _bottom = crop_box({"pose1": pose.tolist()}, (640, 480))
    assert right - left == 120
    assert left == 0 and top == 0  # shifted inside (centre would be < 60)


def test_crop_box_fallbacks_whole_frame_padded():
    assert crop_box({}, (640, 480)) == (0, -80, 640, 560)
    # keypoints entirely outside the image (wrong pixel space, B12)
    entry = {"pose1": _pose(5000, 5000, 100, 100)}
    assert crop_box(entry, (640, 480)) == (0, -80, 640, 560)


def test_crop_transforms_have_no_randaugment_or_saturation():
    t = build_crop_transforms(224, train=True)
    names = [type(x).__name__ for x in t.transforms]
    assert "RandAugment" not in names
    jitter = next(x for x in t.transforms if type(x).__name__ == "ColorJitter")
    assert jitter.saturation is None or tuple(jitter.saturation) == (1.0, 1.0)


def test_crop_dataset_item(tmp_path):
    entries = load_annotations(SAMPLE)[:4]
    for e in entries:
        Image.new("RGB", (1280, 720), (10, 20, 30)).save(tmp_path / f"{e['image']}.jpg")
    ds = CropDataset(entries, str(tmp_path),
                     transform=build_crop_transforms(64, train=False))
    img, label, name = ds[0]
    assert img.shape == (3, 64, 64)
    assert label == CLASS_TO_IDX[entries[0]["position"]]
    assert name == entries[0]["image"]


def test_set_batchnorm_eval():
    model = build_model("resnet18", pretrained=False)
    model.train()
    _set_batchnorm_eval(model)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns)
    assert model.fc.training


def test_train_crop_freeze_bn_tiny(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for e in load_annotations(SAMPLE):
        Image.new("RGB", (96, 64), (30, 60, 90)).save(images / f"{e['image']}.jpg")
    with open(os.path.join(CONFIGS, "train_crop_efficientnet_b0.yaml")) as f:
        cfg = yaml.safe_load(f)
    assert cfg["data"]["crop"] is True and cfg["training"]["freeze_bn"] is True
    assert cfg["training"]["focal_loss"]["enabled"] is False
    cfg["model"] = {"name": "resnet18", "num_classes": 18, "pretrained": False}
    cfg["data"].update({"image_size": 32, "num_workers": 0})
    cfg["training"].update({"epochs": 1, "amp": False})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    args = types.SimpleNamespace(
        config=str(cfg_path), annotations=SAMPLE, images_root=str(images),
        image_ext=".jpg", split_config=SPLIT, out_dir=str(tmp_path / "out"),
        checkpoint_dir=str(tmp_path / "ckpt"), resume=None, device="cpu",
        no_mlflow=True, mlflow_uri=None,
    )
    summary = train(args)
    assert summary["best_epoch"] == 1
    m = evaluate_checkpoint(summary["best_checkpoint"], SAMPLE, str(images),
                            "validation", SPLIT, ".jpg", CPU,
                            str(tmp_path / "eval"))
    assert m["n"] == 64 and 0.0 <= m["sink_rate"] <= 1.0


# --- pose-only evaluation ------------------------------------------------------

def _save(path, model, config):
    torch.save({"model_state": model.state_dict(), "config": config}, path)
    return str(path)


def _pose_v2_ckpt(path):
    cfg = {"model": {"name": "pose_mlp_v2"}, "data": {"angles": True}}
    return _save(path, PoseMLPv2(), cfg)


def _temporal_ckpt(path):
    cfg = {"model": {"name": "pose_tcn"},
           "data": {"angles": True, "window": 16, "max_gap": 5}}
    return _save(path, build_pose_temporal(cfg), cfg)


@pytest.mark.parametrize("make", [_pose_v2_ckpt, _temporal_ckpt])
def test_evaluate_pose_only_checkpoint_without_images(tmp_path, make):
    ckpt = make(tmp_path / "pose.pt")
    m = evaluate_checkpoint(ckpt, SAMPLE, None, "validation", SPLIT, ".jpg",
                            CPU, str(tmp_path / "eval"))
    assert m["n"] == 64
    assert set(m) >= {"macro_f1_present", "macro_f1_all18", "sink_rate"}
    assert not needs_images({"model": {"name": "pose_tcn"}})
    assert needs_images({"model": {"name": "efficientnet_b0"}})


def test_evaluate_image_checkpoint_requires_images(tmp_path):
    model = build_model("resnet18", pretrained=False)
    ckpt = _save(tmp_path / "img.pt", model, {"model": {"name": "resnet18"}})
    with pytest.raises(ValueError):
        evaluate_checkpoint(ckpt, SAMPLE, None, "validation", SPLIT, ".jpg",
                            CPU, str(tmp_path / "eval"))


# --- step 4: fusion -----------------------------------------------------------

def test_log_linear_fusion_matches_formula():
    torch.manual_seed(0)
    a, b = torch.randn(5, NUM_CLASSES), torch.randn(5, NUM_CLASSES)
    got = log_linear_fusion([a, b], [0.3, 0.7])
    logp = 0.3 * torch.log_softmax(a, 1) + 0.7 * torch.log_softmax(b, 1)
    torch.testing.assert_close(got, torch.softmax(logp, 1))
    torch.testing.assert_close(log_linear_fusion([a, b], [1.0, 1e-9]),
                               torch.softmax(a, 1), atol=1e-6, rtol=0)


def test_fuse_and_weight_search():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 200).tolist()
    good = np.full((200, NUM_CLASSES), 0.01)
    good[np.arange(200), labels] = 0.9
    noise = rng.dirichlet(np.ones(NUM_CLASSES), 200)
    good /= good.sum(1, keepdims=True)
    for fusion in ("mean_prob", "log_linear"):
        out = fuse([good, noise], [0.5, 0.5], fusion)
        np.testing.assert_allclose(out.sum(1), 1.0, atol=1e-5)
    res = search_fusion_weight([good, noise], labels)
    assert res["best"]["macro_f1_present"] == pytest.approx(1.0)
    assert res["best_w"] >= 0.5
    assert len(res["grid"]) == 21
    with pytest.raises(ValueError):
        fuse([good], [1.0], "bogus")


def test_fusion_config():
    assert load_fusion(os.path.join(CONFIGS, "fusion_pose_crop.yaml")) == "log_linear"
    assert load_fusion(os.path.join(CONFIGS, "ensemble_v1_v2_v3.yaml")) == "mean_prob"


def _fixture_subset(tmp_path):
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    subset = splits["validation"][:16] + splits["train"][:16]
    ann = tmp_path / "annotations.json"
    ann.write_text(json.dumps(subset))
    images = tmp_path / "images"
    images.mkdir()
    for e in subset:
        Image.new("RGB", (320, 240), (10, 20, 30)).save(images / f"{e['image']}.jpg")
    return str(ann), str(images)


def test_ensemble_pose_and_crop_members_with_search(tmp_path):
    ann, images = _fixture_subset(tmp_path)
    pose = _temporal_ckpt(tmp_path / "pose.pt")
    crop_model = build_model("resnet18", pretrained=False)
    crop = _save(tmp_path / "crop.pt", crop_model,
                 {"model": {"name": "resnet18"},
                  "data": {"image_size": 64, "crop": True}})
    cfg_path = tmp_path / "fusion.yaml"
    cfg_path.write_text(yaml.safe_dump(
        {"fusion": "log_linear",
         "members": [{"checkpoint": pose, "weight": 0.5},
                     {"checkpoint": crop, "weight": 0.5}]}))
    members = load_ensemble(str(cfg_path), CPU)
    assert [m["kind"] for m in members] == ["pose", "crop"]
    out = tmp_path / "out"
    m = evaluate_ensemble(members, ann, images, "validation", SPLIT, ".jpg",
                          CPU, str(out), batch_size=8, fusion="log_linear",
                          search_weight=True)
    assert m["n"] == 16 and m["fusion"] == "log_linear"
    assert 0.0 <= m["weight_search"]["best_w"] <= 1.0
    assert (out / "validation_weight_search.json").exists()
    saved = np.load(out / "validation_member_probs.npz")
    assert saved["member0"].shape == saved["member1"].shape == (16, NUM_CLASSES)
    with pytest.raises(ValueError):
        evaluate_ensemble(members, ann, images, "test", SPLIT, ".jpg", CPU,
                          str(out), search_weight=True)


def test_ensemble_pose_only_needs_no_images(tmp_path):
    ann, _ = _fixture_subset(tmp_path)
    a = _pose_v2_ckpt(tmp_path / "a.pt")
    b = _temporal_ckpt(tmp_path / "b.pt")
    cfg_path = tmp_path / "e.yaml"
    cfg_path.write_text(yaml.safe_dump(
        {"members": [{"checkpoint": a}, {"checkpoint": b}]}))
    members = load_ensemble(str(cfg_path), CPU)
    m = evaluate_ensemble(members, ann, None, "validation", SPLIT, ".jpg",
                          CPU, str(tmp_path / "out"))
    assert m["n"] == 16 and len(m["members"]) == 2


# --- inference hardening ------------------------------------------------------

def _image_ckpt(tmp_path, name="resnet18", extra=None):
    model = build_model(name, pretrained=False)
    cfg = {"model": {"name": name, "num_classes": 18}}
    ckpt = {"model_state": model.state_dict(), "config": cfg}
    ckpt.update(extra or {})
    path = tmp_path / f"{name}.pt"
    torch.save(ckpt, path)
    return str(path)


def test_predict_accepts_rgba_and_grayscale(tmp_path):
    ckpt = _image_ckpt(tmp_path)
    for mode in ("RGBA", "L"):
        top, probs = predict(Image.new(mode, (64, 48)), ckpt, "cpu", top_k=2)
        assert len(top) == 2 and abs(sum(probs) - 1.0) < 1e-4


def test_predict_hybrid_with_and_without_poses(tmp_path):
    scaler = {"mean": [0.0] * 102, "std": [1.0] * 102}
    ckpt = _image_ckpt(tmp_path, "hybrid_efficientnet_b0", {"scaler": scaler})
    image = Image.new("RGB", (320, 240))
    top, _ = predict(image, ckpt, CPU, top_k=3)
    assert len(top) == 3
    top, probs = predict(image, ckpt, CPU, top_k=3,
                         pose1=_pose(10, 10, 50, 80), pose2=_pose(60, 20, 40, 60))
    assert abs(sum(probs) - 1.0) < 1e-4


def test_predict_rejects_pose_only_checkpoint(tmp_path):
    ckpt = _pose_v2_ckpt(tmp_path / "pose.pt")
    with pytest.raises(ValueError):
        predict(Image.new("RGB", (64, 64)), ckpt, CPU)


def test_predict_reloads_replaced_checkpoint(tmp_path):
    ckpt = _image_ckpt(tmp_path)
    image = Image.new("RGB", (64, 48), (200, 100, 50))
    _, p1 = predict(image, ckpt, CPU)
    _, p1_again = predict(image, ckpt, CPU)
    assert p1 == p1_again
    torch.manual_seed(123)
    model = build_model("resnet18", pretrained=False)
    torch.save({"model_state": model.state_dict(),
                "config": {"model": {"name": "resnet18"}}}, ckpt)
    os.utime(ckpt, (os.path.getmtime(ckpt) + 5,) * 2)
    _, p2 = predict(image, ckpt, CPU)
    assert p2 != p1
