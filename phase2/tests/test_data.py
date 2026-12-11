"""Tests for the dataset loader and the by-stream split (plan §4).

The split must never leak: no stream in two splits, and every class in
train and test. Tests run on a small fixture sampled from the real
annotations (257 entries, all 16 streams, all 18 classes in train and test).
"""

import os

import numpy as np
import torch
from PIL import Image

from phase2.data import (
    CLASSES,
    NUM_CLASSES,
    POSE_DIM,
    REL_POSE_DIM,
    BJJDataset,
    HybridDataset,
    PoseDataset,
    build_transforms,
    class_weights,
    classes_in,
    fit_pose_scaler,
    load_annotations,
    load_split,
    pose_features,
    relative_pose_features,
    split_entries,
    stream_of,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
SAMPLE = os.path.join(FIXTURES, "annotations_sample.json")
SPLIT = os.path.join(os.path.dirname(__file__), "..", "configs", "split.yaml")

TRAIN_STREAMS = {"00", "03", "06", "09", "11", "14"}
VAL_STREAMS = {"01", "04", "07", "12"}
TEST_STREAMS = {"02", "05", "08", "10", "13", "15"}


def test_annotations_parse():
    entries = load_annotations(SAMPLE)
    assert len(entries) > 200
    for e in entries:
        assert set(e.keys()) >= {"image", "position", "frame"}
        assert e["position"] in CLASSES
        assert len(e["image"]) == 7


def test_split_matches_plan():
    stream_to_split = load_split(SPLIT)
    assert {s for s, v in stream_to_split.items() if v == "train"} == TRAIN_STREAMS
    assert {s for s, v in stream_to_split.items() if v == "validation"} == VAL_STREAMS
    assert {s for s, v in stream_to_split.items() if v == "test"} == TEST_STREAMS
    # all 16 streams assigned exactly once
    assert len(stream_to_split) == 16


def test_split_no_stream_overlap():
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    seen = {}
    for split_name, split_entries_list in splits.items():
        for e in split_entries_list:
            stream = stream_of(e["image"])
            assert seen.get(stream, split_name) == split_name, (
                f"stream {stream} in two splits"
            )
            seen[stream] = split_name


def test_split_all_classes_in_train_and_test():
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    assert classes_in(splits["train"]) == set(CLASSES)
    assert classes_in(splits["test"]) == set(CLASSES)


def test_pose_features_shape_and_missing_pose():
    entries = load_annotations(SAMPLE)
    # an entry with only one pose present must still give 102 features
    one_pose = next(e for e in entries if "pose1" not in e or "pose2" not in e)
    feats = pose_features(one_pose)
    assert feats.shape == (102,)
    assert feats.dtype == np.float32
    both = next(
        e for e in entries if "pose1" in e and "pose2" in e
    )
    assert np.count_nonzero(pose_features(both)) > 0


def test_pose_dataset_and_scaler():
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    mean, std = fit_pose_scaler(splits["train"])
    assert mean.shape == (102,) and std.shape == (102,)
    assert (std > 0).all()
    ds = PoseDataset(splits["train"][:32], mean, std)
    feats, label, name = ds[0]
    assert feats.shape == (102,)
    assert isinstance(label, int) and 0 <= label < NUM_CLASSES
    assert isinstance(name, str)


def test_class_weights_inverse_frequency():
    entries = load_annotations(SAMPLE)
    w = class_weights(entries)
    assert w.shape == (NUM_CLASSES,)
    assert (w > 0).all()
    # the rarest class gets the largest weight
    counts = {c: sum(1 for e in entries if e["position"] == c) for c in CLASSES}
    rarest = min(counts, key=counts.get)
    assert w[CLASSES.index(rarest)] == w.max()


def test_image_dataset_batch_shapes(tmp_path):
    entries = load_annotations(SAMPLE)[:16]
    # create dummy images matching the fixture names
    for e in entries:
        Image.new("RGB", (320, 240), color=(10, 20, 30)).save(
            tmp_path / f"{e['image']}.jpg"
        )
    ds = BJJDataset(
        entries, str(tmp_path), transform=build_transforms(224, train=False)
    )
    assert len(ds) == 16
    imgs, labels, _names = zip(*[ds[i] for i in range(4)])
    batch = torch.stack(list(imgs))
    assert batch.shape == (4, 3, 224, 224)
    assert all(0 <= int(l) < NUM_CLASSES for l in labels)


def test_hybrid_dataset_shapes(tmp_path):
    entries = load_annotations(SAMPLE)[:16]
    mean, std = fit_pose_scaler(entries)
    for e in entries:
        Image.new("RGB", (320, 240), color=(10, 20, 30)).save(
            tmp_path / f"{e['image']}.jpg"
        )
    ds = HybridDataset(
        entries,
        str(tmp_path),
        transform=build_transforms(224, train=False),
        mean=mean,
        std=std,
    )
    assert len(ds) == 16
    img, pose, label, name = ds[0]
    assert img.shape == (3, 224, 224)
    assert pose.shape == (102,)
    assert pose.dtype == torch.float32
    assert isinstance(label, int) and 0 <= label < NUM_CLASSES
    assert isinstance(name, str)


def test_hybrid_dataset_missing_pose_finite(tmp_path):
    entries = load_annotations(SAMPLE)
    one_pose = next(e for e in entries if "pose1" not in e or "pose2" not in e)
    mean, std = fit_pose_scaler(entries)
    Image.new("RGB", (320, 240), color=(10, 20, 30)).save(
        tmp_path / f"{one_pose['image']}.jpg"
    )
    ds = HybridDataset(
        [one_pose], str(tmp_path),
        transform=build_transforms(224, train=False),
        mean=mean,
        std=std,
    )
    _img, pose, _label, _name = ds[0]
    assert pose.shape == (102,)
    assert torch.isfinite(pose).all()


def test_relative_pose_features_values():
    # pose2 is 10 px to the right of pose1 on every keypoint
    pose1 = [[100.0 + i, 200.0, 1.0] for i in range(17)]
    pose2 = [[110.0 + i, 200.0, 1.0] for i in range(17)]
    entry = {
        "image": "0000001", "position": "standing", "frame": 0,
        "pose1": pose1, "pose2": pose2,
    }
    feats = relative_pose_features(entry)
    assert feats.shape == (REL_POSE_DIM,)
    assert feats.dtype == np.float32
    # layout per keypoint is [dx, dy, dist]
    assert np.allclose(feats[0::3], -10.0)
    assert np.allclose(feats[1::3], 0.0)
    assert np.allclose(feats[2::3], 10.0)


def test_relative_pose_features_missing_pose():
    entry = {
        "image": "0000001", "position": "standing", "frame": 0,
        "pose1": [[100.0, 200.0, 1.0]] * 17,
    }
    assert relative_pose_features(entry).shape == (REL_POSE_DIM,)
    assert np.count_nonzero(relative_pose_features(entry)) == 0


def test_pose_features_relative_flag():
    entries = load_annotations(SAMPLE)
    both = next(e for e in entries if "pose1" in e and "pose2" in e)
    base = pose_features(both)
    ext = pose_features(both, relative_pose=True)
    assert base.shape == (POSE_DIM,)
    assert ext.shape == (POSE_DIM + REL_POSE_DIM,)
    assert np.array_equal(ext[:POSE_DIM], base)
    assert np.count_nonzero(ext[POSE_DIM:]) > 0
    one_pose = next(e for e in entries if "pose1" not in e or "pose2" not in e)
    assert np.count_nonzero(pose_features(one_pose, relative_pose=True)[POSE_DIM:]) == 0


def test_fit_pose_scaler_relative():
    entries = load_annotations(SAMPLE)
    splits = split_entries(entries, load_split(SPLIT))
    mean, std = fit_pose_scaler(splits["train"], relative_pose=True)
    assert mean.shape == (POSE_DIM + REL_POSE_DIM,)
    assert std.shape == (POSE_DIM + REL_POSE_DIM,)
    assert (std > 0).all()


def test_hybrid_dataset_relative_pose(tmp_path):
    entries = load_annotations(SAMPLE)[:16]
    mean, std = fit_pose_scaler(entries, relative_pose=True)
    for e in entries:
        Image.new("RGB", (320, 240), color=(10, 20, 30)).save(
            tmp_path / f"{e['image']}.jpg"
        )
    ds = HybridDataset(
        entries,
        str(tmp_path),
        transform=build_transforms(224, train=False),
        mean=mean,
        std=std,
        relative_pose=True,
    )
    assert len(ds) == 16
    _img, pose, _label, _name = ds[0]
    assert pose.shape == (POSE_DIM + REL_POSE_DIM,)
    assert pose.dtype == torch.float32
    assert torch.isfinite(pose).all()
