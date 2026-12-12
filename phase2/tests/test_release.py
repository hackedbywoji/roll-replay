"""Tests for the release export (weights-only checkpoints, manifest)."""

import torch
from phase2.model import build_pose_temporal, load_checkpoint

from phase2.release import TEST_METRICS, release_manifest, weights_only


def test_weights_only_roundtrip_drops_optimizer(tmp_path):
    cfg = {"model": {"name": "pose_tcn", "channels": 16, "num_classes": 18},
           "data": {"window": 16, "angles": True}}
    model = build_pose_temporal(cfg)
    src = tmp_path / "full.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg,
                "optimizer_state": {"big": torch.zeros(1000)}, "best_epoch": 3}, src)
    dst = weights_only(str(src), str(tmp_path / "rel" / "slim.pt"))
    slim = torch.load(dst, weights_only=False)
    assert set(slim) == {"model_state", "config", "best_epoch"}
    reloaded, _ = load_checkpoint(dst, torch.device("cpu"))
    for a, b in zip(model.state_dict().values(), reloaded.state_dict().values()):
        assert torch.equal(a, b)


def test_manifest_labels_validation_and_test(tmp_path):
    files = {}
    for role in ("pose", "crop", "transitions"):
        p = tmp_path / f"{role}.bin"
        p.write_bytes(role.encode())
        files[role] = str(p)
    m = release_manifest(files, [0.75, 0.25])
    assert m["fusion"]["weights"] == [0.75, 0.25]
    assert m["metrics"]["validation"]["macro_f1_present"] == 0.8151
    assert "VALIDATION" in m["metrics"]["validation"]["note"]
    assert m["metrics"]["test"] == TEST_METRICS
    assert "TEST" in m["metrics"]["test"]["note"]
    assert set(m["sha256"]) == {"pose.bin", "crop.bin", "transitions.bin"}


def test_build_model_repo(tmp_path):
    import importlib.util
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rel = os.path.join(here, "release")
    needed = ("pose_tcn_weights.pt", "crop_efficientnet_b0_weights.pt")
    if not all(os.path.exists(os.path.join(rel, f)) for f in needed):
        import pytest
        pytest.skip("release weights are not committed (git-ignored *.pt)")
    spec = importlib.util.spec_from_file_location(
        "build_space", os.path.join(here, "app", "build_space.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "model"
    files = mod.build_model_repo(str(out))
    assert files[0] == "README.md"
    card = (out / "README.md").read_text()
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0")
    for needle in ("0.7691", "ViCoS", "AGPL-3.0", "10.1145/3552437.3555707",
                   "github.com/jowigutierrez/roll-replay"):
        assert needle in card
    assert sorted(os.listdir(out)) == sorted(files)
