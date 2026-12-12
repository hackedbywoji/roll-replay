"""B10: ``train.py --resume`` (claude-review-v3.md).

1. resuming after the backbone was unfrozen (freeze_epochs > 0) must
   rebuild the 2-group optimizer before loading its state;
2. ``patience_left`` must be defined on resume, also for checkpoints
   that predate it, when the first resumed epoch does not improve;
3. ``best_epoch`` must come from best.pt, not from last.pt's epoch.

Tiny ResNet18 (pretrained=False) on 32 px dummy images, CPU only.
"""

import os
import types

import pytest
import torch
import yaml
from phase2.data import load_annotations
from phase2.train import train
from PIL import Image

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "fixtures", "annotations_sample.json")
SPLIT = os.path.join(HERE, "..", "configs", "split.yaml")


@pytest.fixture()
def setup(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for e in load_annotations(SAMPLE):
        Image.new("RGB", (40, 40), color=(30, 60, 90)).save(
            images / f"{e['image']}.jpg"
        )
    cfg = {
        "model": {"name": "resnet18", "num_classes": 18, "pretrained": False},
        "data": {"image_size": 32, "batch_size": 64, "num_workers": 0},
        "training": {
            "epochs": 2, "freeze_epochs": 1, "lr_head": 1e-3,
            "lr_backbone": 1e-4, "weight_decay": 1e-4,
            "label_smoothing": 0.1, "patience": 5, "seed": 0, "amp": False,
        },
        "logging": {"mlflow_experiment": "test"},
    }

    def make_args(epochs, resume=None, patience=5):
        cfg["training"]["epochs"] = epochs
        cfg["training"]["patience"] = patience
        cfg_path = tmp_path / f"cfg_{epochs}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        return types.SimpleNamespace(
            config=str(cfg_path), annotations=SAMPLE,
            images_root=str(images), image_ext=".jpg", split_config=SPLIT,
            out_dir=str(tmp_path / "out"), checkpoint_dir=str(tmp_path / "ckpt"),
            resume=resume, device="cpu", no_mlflow=True, mlflow_uri=None,
        )

    return tmp_path, make_args


def test_resume_after_unfreeze(setup):
    tmp_path, make_args = setup
    train(make_args(epochs=2))  # epoch 2 unfreezes -> 2 param groups
    last = torch.load(tmp_path / "ckpt" / "last.pt", weights_only=False)
    assert last["unfrozen"] is True
    assert len(last["optimizer_state"]["param_groups"]) == 2
    summary = train(make_args(epochs=3, resume=str(tmp_path / "ckpt" / "last.pt")))
    assert [h["epoch"] for h in summary["history"]] == [3]
    assert summary["selection_metric"] == "macro_f1_present"


def test_resume_legacy_checkpoint_no_improvement(setup):
    """Old last.pt without patience_left/best_epoch; best.pt unbeatable:
    the resumed epoch does not improve, patience runs out, and best_epoch
    is best.pt's epoch (earlier than the resumed range)."""
    tmp_path, make_args = setup
    train(make_args(epochs=2))
    ckpt_dir = tmp_path / "ckpt"
    best = torch.load(ckpt_dir / "best.pt", weights_only=False)
    best["best_macro_f1"] = 2.0  # nothing can beat it
    torch.save(best, ckpt_dir / "best.pt")
    last = torch.load(ckpt_dir / "last.pt", weights_only=False)
    for k in ("patience_left", "best_epoch", "selection_metric"):
        last.pop(k)
    last["epoch"] = 2
    torch.save(last, ckpt_dir / "last.pt")

    summary = train(make_args(epochs=4, resume=str(ckpt_dir / "last.pt"),
                              patience=1))
    assert [h["epoch"] for h in summary["history"]] == [3]  # early stop
    assert summary["best_epoch"] == best["epoch"]
    assert summary["val_accuracy"] is None  # best epoch not in this history
