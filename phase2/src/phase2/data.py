"""Dataset loading for the BJJ Positions Dataset (ViCoS Lab, Ljubljana).

Ground facts (verified from annotations.json, 2026-12-11):
- 120,279 entries, 18 classes, keys lowercase: image, position, frame,
  pose1, pose2. A missing pose means the key is ABSENT, not null.
- Image names are 7 digits, no extension recorded; first 2 digits are the
  camera-stream prefix (00-15). The image extension is confirmed in Colab
  with ``unzip -l`` and passed as ``image_ext``.
- Poses are 17 COCO keypoints as [x, y, confidence] triplets, in pixels.
  Image size is not recorded, so pose features are standardised with the
  train-split mean/std (see ``fit_pose_scaler``), not divided by image size.
"""

import json
import os
from collections import Counter

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Canonical class order (alphabetical, fixed). Index i <-> CLASSES[i].
CLASSES = [
    "5050_guard",
    "back1",
    "back2",
    "closed_guard1",
    "closed_guard2",
    "half_guard1",
    "half_guard2",
    "mount1",
    "mount2",
    "open_guard1",
    "open_guard2",
    "side_control1",
    "side_control2",
    "standing",
    "takedown1",
    "takedown2",
    "turtle1",
    "turtle2",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
NUM_KEYPOINTS = 17
POSE_DIM = 2 * NUM_KEYPOINTS * 3  # two athletes x 17 keypoints x [x, y, c]
# Relative-geometry features (v3, opt-in): per keypoint, the displacement
# between the two athletes (dx, dy) plus its length -> 17 x 3 = 51 numbers.
REL_POSE_DIM = 3 * NUM_KEYPOINTS


def pose_dim(relative_pose: bool = False) -> int:
    """Pose-feature length: 102 base numbers, 153 with relative geometry."""
    return POSE_DIM + (REL_POSE_DIM if relative_pose else 0)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_annotations(path: str) -> list:
    """Load annotations.json (a JSON array of objects)."""
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise TypeError(f"expected a JSON array in {path}")
    return entries


def stream_of(image_name: str) -> str:
    """Camera-stream prefix: first 2 digits of the 7-digit image name."""
    return str(image_name)[:2]


def load_split(split_path: str) -> dict:
    """Load configs/split.yaml -> {"train": [...], "validation": [...], ...}."""
    with open(split_path, encoding="utf-8") as f:
        split = yaml.safe_load(f)
    stream_to_split = {}
    for split_name, streams in split.items():
        for stream in streams:
            if stream in stream_to_split:
                raise ValueError(f"stream {stream} appears in two splits")
            stream_to_split[stream] = split_name
    return stream_to_split


def split_entries(entries: list, stream_to_split: dict) -> dict:
    """Partition entries by stream. Returns {split_name: [entries]}."""
    out = {}
    for entry in entries:
        split = stream_to_split.get(stream_of(entry["image"]))
        if split is None:
            raise ValueError(f"image {entry['image']} has no split assigned")
        out.setdefault(split, []).append(entry)
    return out


def classes_in(entries: list) -> set:
    """Set of position labels present in the given entries."""
    return {entry["position"] for entry in entries}


def pose_features(entry: dict, relative_pose: bool = False) -> np.ndarray:
    """102 pose numbers: pose1 then pose2, each 17 keypoints x [x, y, c].

    A missing pose (key absent) is zero-filled. With ``relative_pose``,
    51 extra numbers are appended (see ``relative_pose_features``) for
    a 153-dim vector; with the flag off the format is unchanged.
    """
    feats = np.zeros(POSE_DIM, dtype=np.float32)
    for athlete in range(2):
        pose = entry.get(f"pose{athlete + 1}")
        if pose is None:
            continue
        arr = np.asarray(pose, dtype=np.float32).reshape(-1)
        feats[athlete * NUM_KEYPOINTS * 3 : (athlete + 1) * NUM_KEYPOINTS * 3] = arr
    if relative_pose:
        feats = np.concatenate([feats, relative_pose_features(entry)])
    return feats


def relative_pose_features(entry: dict) -> np.ndarray:
    """51 relative-geometry numbers between the two athletes' poses.

    Per keypoint (17): dx = x1 - x2, dy = y1 - y2, dist = hypot(dx, dy).
    The displacement tells the model how the two bodies sit relative to
    each other — the signal that separates half guard from side control
    from 50-50, which look alike in pixels. Zero-filled when either pose
    is missing (same convention as ``pose_features``).
    """
    feats = np.zeros(REL_POSE_DIM, dtype=np.float32)
    pose1 = entry.get("pose1")
    pose2 = entry.get("pose2")
    if pose1 is None or pose2 is None:
        return feats
    p1 = np.asarray(pose1, dtype=np.float32).reshape(NUM_KEYPOINTS, 3)
    p2 = np.asarray(pose2, dtype=np.float32).reshape(NUM_KEYPOINTS, 3)
    d = p1[:, :2] - p2[:, :2]
    dist = np.sqrt((d**2).sum(axis=1, keepdims=True))
    return np.concatenate([d, dist], axis=1).reshape(-1).astype(np.float32)


def fit_pose_scaler(train_entries: list, relative_pose: bool = False) -> tuple:
    """Mean/std of the pose features on the training split (for z-scoring)."""
    feats = np.stack(
        [pose_features(e, relative_pose=relative_pose) for e in train_entries]
    )
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0  # constant features (e.g. always-missing keypoints)
    return mean, std


def class_weights(entries: list) -> torch.Tensor:
    """Inverse-frequency class weights for a weighted cross-entropy loss."""
    counts = Counter(entry["position"] for entry in entries)
    weights = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    total = len(entries)
    for name, idx in CLASS_TO_IDX.items():
        weights[idx] = total / (NUM_CLASSES * counts.get(name, 1))
    return weights


class PoseDataset(Dataset):
    """Pose-only dataset for the MLP baseline (no images needed)."""

    def __init__(self, entries, mean=None, std=None):
        self.entries = list(entries)
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        feats = pose_features(entry)
        if self.mean is not None and self.std is not None:
            feats = (feats - self.mean) / self.std
        return (
            torch.from_numpy(feats),
            CLASS_TO_IDX[entry["position"]],
            entry["image"],
        )


def build_transforms(image_size: int = 224, train: bool = True):
    """ImageNet-normalised transforms. No vertical flip (up/down matters in
    grappling); rotation at most +-10 degrees."""
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2
                ),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class BJJDataset(Dataset):
    """Image dataset. Images live in ``images_root`` as
    ``<image><image_ext>`` (e.g. ``0000001.jpg``); the extension is confirmed
    in Colab and passed explicitly because the annotations do not record it.
    """

    def __init__(self, entries, images_root, transform=None, image_ext=".jpg"):
        self.entries = list(entries)
        self.images_root = images_root
        self.transform = transform
        self.image_ext = image_ext

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        path = os.path.join(
            self.images_root, f"{entry['image']}{self.image_ext}"
        )
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, CLASS_TO_IDX[entry["position"]], entry["image"]


class HybridDataset(Dataset):
    """Image + pose dataset for the hybrid model.

    Returns (image_tensor, pose_tensor, label, name) per item. Image
    loading/transforms are identical to BJJDataset; pose features reuse
    pose_features() (missing pose = zero-filled) and are z-scored with the
    train-split mean/std passed as ``mean``/``std`` (like PoseDataset).
    With ``relative_pose=True`` the pose vector is 153-dim (102 base +
    51 relative-geometry numbers); the scaler must then be fit with the
    same flag (see ``fit_pose_scaler``).
    """

    def __init__(self, entries, images_root, transform=None, image_ext=".jpg",
                 mean=None, std=None, relative_pose=False):
        self.entries = list(entries)
        self.images_root = images_root
        self.transform = transform
        self.image_ext = image_ext
        self.mean = mean
        self.std = std
        self.relative_pose = relative_pose

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        path = os.path.join(
            self.images_root, f"{entry['image']}{self.image_ext}"
        )
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        feats = pose_features(entry, relative_pose=self.relative_pose)
        if self.mean is not None and self.std is not None:
            feats = (feats - self.mean) / self.std
        return (
            img,
            torch.from_numpy(feats),
            CLASS_TO_IDX[entry["position"]],
            entry["image"],
        )
