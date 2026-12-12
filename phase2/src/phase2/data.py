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


# ---------------------------------------------------------------------------
# Pose v2 (v4 plan, step 1): view-normalised pose features + pose-space
# augmentation. New functions only; the v1-v3 paths above are unchanged.
# ---------------------------------------------------------------------------

# Keypoints below this detector confidence are treated as missing.
CONF_THRESHOLD = 0.3
# Floor on the scale as a fraction of the joint-box diagonal. Measured on
# annotations.json: torso/diagonal has median 0.29 and p1 0.11; the
# frames below ~0.06 are torsos foreshortened towards the camera, and
# dividing by them blew coordinates up to ~100 torso units (224 frames
# above 10). With the floor at 0.1, coordinates stay within ~10 and
# only ~0.8% of frames change.
MIN_SCALE_DIAG_RATIO = 0.1
# COCO left/right mirror: index i of a flipped pose reads keypoint
# COCO_FLIP_INDEX[i] of the original (nose and eyes/ears/limbs swapped).
COCO_FLIP_INDEX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
# COCO indices used for the torso length and the joint angles.
_L_SHOULDER, _R_SHOULDER, _L_HIP, _R_HIP = 5, 6, 11, 12
# (a, b, c): angle at b between b->a and b->c, per side (left first).
JOINT_ANGLE_TRIPLETS = [
    (5, 7, 9), (6, 8, 10),     # elbows
    (11, 5, 7), (12, 6, 8),    # shoulders
    (5, 11, 13), (6, 12, 14),  # hips
    (11, 13, 15), (12, 14, 16),  # knees
]
# Per athlete: 8 joint angles (/pi, in [0, 1]) + torso direction (sin, cos).
ANGLES_PER_ATHLETE = len(JOINT_ANGLE_TRIPLETS) + 2
ANGLE_DIM = 2 * ANGLES_PER_ATHLETE

# Athlete swap: X1 <-> X2. 5050_guard and standing are symmetric.
SWAP_LABEL = {
    "back1": "back2",
    "closed_guard1": "closed_guard2",
    "half_guard1": "half_guard2",
    "mount1": "mount2",
    "open_guard1": "open_guard2",
    "side_control1": "side_control2",
    "takedown1": "takedown2",
    "turtle1": "turtle2",
}
SWAP_LABEL.update({v: k for k, v in list(SWAP_LABEL.items())})

DEFAULT_POSE_AUGMENT = {
    "swap_p": 0.5,
    "flip_p": 0.5,
    "rotation_deg": 25.0,
    "scale_range": [0.8, 1.2],
    "x_scale_range": [0.6, 1.4],
    "shear": 0.2,
    "jitter_sigma": 0.03,
    "keypoint_dropout": 0.10,
    "athlete_drop_p": 0.15,
}


def pose_v2_dim(angles: bool = True) -> int:
    """102 base + 51 relative + 2 presence flags (+ 20 angles) = 155/175."""
    return POSE_DIM + REL_POSE_DIM + 2 + (ANGLE_DIM if angles else 0)


def swap_label(name: str) -> str:
    """Label after swapping the two athletes (X1 <-> X2)."""
    return SWAP_LABEL.get(name, name)


def _raw_pose(entry: dict, key: str):
    pose = entry.get(key)
    if pose is None:
        return None
    return np.asarray(pose, dtype=np.float32).reshape(NUM_KEYPOINTS, 3).copy()


def _valid(pose) -> np.ndarray:
    """Boolean mask of usable keypoints (confidence > 0 after thresholding)."""
    return pose[:, 2] > 0


def _torso_length(pose):
    """Shoulder-midpoint to hip-midpoint distance from confident keypoints,
    or None if no shoulder or no hip is usable."""
    ok = _valid(pose)
    shoulders = [i for i in (_L_SHOULDER, _R_SHOULDER) if ok[i]]
    hips = [i for i in (_L_HIP, _R_HIP) if ok[i]]
    if not shoulders or not hips:
        return None
    s = pose[shoulders, :2].mean(axis=0)
    h = pose[hips, :2].mean(axis=0)
    length = float(np.hypot(*(s - h)))
    return length if length > 1e-6 else None


def normalize_pose_pair(p1, p2, conf_threshold: float = CONF_THRESHOLD):
    """Normalise two (17, 3) pixel poses (either may be None) jointly.

    - keypoints with confidence < ``conf_threshold`` become (0, 0, 0);
    - centre = mean of the remaining keypoints of both athletes;
    - scale = median torso length of the present athletes, falling back
      to the diagonal of the joint box of the remaining keypoints, and
      never below ``MIN_SCALE_DIAG_RATIO`` x that diagonal (guards
      against torsos foreshortened to a few pixels);
    - x' = (x - cx) / scale, y' = (y - cy) / scale (confidence kept).

    Returns (n1, n2) with the same None-ness as the inputs, except that a
    pose with no usable keypoint at all becomes None (treated as missing).
    The result is camera-scale and position invariant: the same pair
    shot at another resolution or zoom gives the same numbers.
    """
    poses = []
    for p in (p1, p2):
        if p is None:
            poses.append(None)
            continue
        p = np.asarray(p, dtype=np.float32).reshape(NUM_KEYPOINTS, 3).copy()
        low = p[:, 2] < conf_threshold
        p[low] = 0.0
        poses.append(p if _valid(p).any() else None)
    present = [p for p in poses if p is not None]
    if not present:
        return None, None
    pts = np.concatenate([p[_valid(p), :2] for p in present])
    centre = pts.mean(axis=0)
    torsos = [t for t in (_torso_length(p) for p in present) if t is not None]
    diag = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
    if torsos:
        scale = max(float(np.median(torsos)), MIN_SCALE_DIAG_RATIO * diag)
    else:
        scale = diag
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    out = []
    for p in poses:
        if p is None:
            out.append(None)
            continue
        ok = _valid(p)
        q = p.copy()
        q[ok, :2] = (p[ok, :2] - centre) / scale
        out.append(q)
    return out[0], out[1]


def _joint_angles(pose) -> np.ndarray:
    """8 joint angles / pi plus torso direction (sin, cos); 0 where any
    keypoint involved is missing."""
    feats = np.zeros(ANGLES_PER_ATHLETE, dtype=np.float32)
    if pose is None:
        return feats
    ok = _valid(pose)
    for k, (a, b, c) in enumerate(JOINT_ANGLE_TRIPLETS):
        if ok[a] and ok[b] and ok[c]:
            v1 = pose[a, :2] - pose[b, :2]
            v2 = pose[c, :2] - pose[b, :2]
            n = np.linalg.norm(v1) * np.linalg.norm(v2)
            if n > 1e-9:
                cos = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
                feats[k] = np.arccos(cos) / np.pi
    shoulders = [i for i in (_L_SHOULDER, _R_SHOULDER) if ok[i]]
    hips = [i for i in (_L_HIP, _R_HIP) if ok[i]]
    if shoulders and hips:
        d = pose[shoulders, :2].mean(axis=0) - pose[hips, :2].mean(axis=0)
        n = float(np.hypot(*d))
        if n > 1e-9:
            feats[-2] = d[0] / n  # sin-like: horizontal component
            feats[-1] = d[1] / n  # cos-like: vertical component
    return feats


def pose_v2_vector(n1, n2, angles: bool = True) -> np.ndarray:
    """Feature vector from two normalised poses (either may be None).

    Layout: [pose1 17x(x,y,c) | pose2 17x(x,y,c) | 17x(dx,dy,dist) |
    has_pose1, has_pose2 | angles pose1 (10) | angles pose2 (10)].
    Missing poses/keypoints are zeros AFTER normalising; relative features
    only where the keypoint is usable in both athletes.
    """
    base = np.zeros(POSE_DIM, dtype=np.float32)
    rel = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    flags = np.array([n1 is not None, n2 is not None], dtype=np.float32)
    for i, p in enumerate((n1, n2)):
        if p is not None:
            base[i * NUM_KEYPOINTS * 3 : (i + 1) * NUM_KEYPOINTS * 3] = (
                p.reshape(-1)
            )
    if n1 is not None and n2 is not None:
        both = _valid(n1) & _valid(n2)
        d = n1[both, :2] - n2[both, :2]
        rel[both, :2] = d
        rel[both, 2] = np.sqrt((d**2).sum(axis=1))
    parts = [base, rel.reshape(-1), flags]
    if angles:
        parts += [_joint_angles(n1), _joint_angles(n2)]
    return np.concatenate(parts).astype(np.float32)


def normalized_pose_features(entry: dict, angles: bool = True) -> np.ndarray:
    """Pose v2 features of one annotation entry (no augmentation).

    See ``normalize_pose_pair`` and ``pose_v2_vector``. Length
    ``pose_v2_dim(angles)``: 175 with angles, 155 without.
    """
    n1, n2 = normalize_pose_pair(_raw_pose(entry, "pose1"),
                                 _raw_pose(entry, "pose2"))
    return pose_v2_vector(n1, n2, angles=angles)


def _flip_pose(pose):
    if pose is None:
        return None
    q = pose[COCO_FLIP_INDEX].copy()
    ok = _valid(q)
    q[ok, 0] = -q[ok, 0]
    return q


def augment_pose(p1, p2, label: str, rng=None, params=None):
    """Pose-space augmentation for training (inputs already normalised).

    In order: athlete swap (p1 <-> p2, label X1 <-> X2), horizontal flip
    (x -> -x with COCO left/right swap, label unchanged), a view affine
    (rotation, isotropic scale, anisotropic x scale, shear), Gaussian
    jitter (torso units), keypoint dropout and, with ``athlete_drop_p``,
    dropping one whole athlete (its flag turns off and the remaining
    athlete is re-centred/re-scaled, as a real missing detection would
    be). Only usable keypoints are moved; missing ones stay (0, 0, 0).
    Returns (p1, p2, label); inputs are not modified.
    """
    rng = rng if rng is not None else np.random.default_rng()
    cfg = dict(DEFAULT_POSE_AUGMENT)
    if params:
        cfg.update(params)
    p1 = None if p1 is None else np.array(p1, dtype=np.float32, copy=True)
    p2 = None if p2 is None else np.array(p2, dtype=np.float32, copy=True)

    if rng.random() < cfg["swap_p"]:
        p1, p2 = p2, p1
        label = swap_label(label)
    if rng.random() < cfg["flip_p"]:
        p1, p2 = _flip_pose(p1), _flip_pose(p2)

    theta = np.deg2rad(rng.uniform(-cfg["rotation_deg"], cfg["rotation_deg"]))
    scale = rng.uniform(*cfg["scale_range"])
    sx = rng.uniform(*cfg["x_scale_range"])
    shear = rng.uniform(-cfg["shear"], cfg["shear"])
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    aff = rot @ np.array([[sx, shear], [0.0, 1.0]], dtype=np.float32) * scale

    out = []
    for p in (p1, p2):
        if p is not None:
            ok = _valid(p)
            p[ok, :2] = p[ok, :2] @ aff.T
            if cfg["jitter_sigma"] > 0:
                p[ok, :2] += rng.normal(
                    0.0, cfg["jitter_sigma"], size=(int(ok.sum()), 2)
                ).astype(np.float32)
            if cfg["keypoint_dropout"] > 0:
                drop = ok & (rng.random(NUM_KEYPOINTS) < cfg["keypoint_dropout"])
                p[drop] = 0.0
            if not _valid(p).any():
                p = None
        out.append(p)
    p1, p2 = out

    if p1 is not None and p2 is not None and rng.random() < cfg["athlete_drop_p"]:
        if rng.random() < 0.5:
            p1 = None
        else:
            p2 = None
        p1, p2 = normalize_pose_pair(p1, p2, conf_threshold=0.0)
    return p1, p2, label


def symmetric_class_weights(entries: list) -> torch.Tensor:
    """Inverse-frequency weights on athlete-swap-symmetrised counts.

    With swap augmentation at p=0.5, X1 and X2 each get on average
    (n1 + n2) / 2 examples per epoch, so the weights use that count.
    """
    counts = Counter(entry["position"] for entry in entries)
    total = len(entries)
    weights = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for name, idx in CLASS_TO_IDX.items():
        n = (counts.get(name, 0) + counts.get(swap_label(name), 0)) / 2.0
        weights[idx] = total / (NUM_CLASSES * max(n, 1.0))
    return weights


def pose_v2_worker_init_fn(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` for an augmenting ``PoseV2Dataset``.

    Forked workers inherit identical copies of the dataset's NumPy RNG,
    so without this every worker would draw the same augmentations.
    torch gives each worker (and each epoch) its own seed; reuse it.
    """
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(info.seed % (2**32))


class PoseV2Dataset(Dataset):
    """Pose v2 dataset: normalised poses, optional on-the-fly augmentation.

    Poses are normalised once at construction. With ``augment=True`` each
    item is augmented with ``augment_pose`` (the label may change through
    the athlete swap); otherwise the feature matrix is precomputed.
    Returns (features, label_idx, image_name) like ``PoseDataset``.
    """

    def __init__(self, entries, augment: bool = False, angles: bool = True,
                 augment_params=None, seed: int = 0):
        self.entries = list(entries)
        self.augment = augment
        self.angles = angles
        self.augment_params = augment_params
        self.rng = np.random.default_rng(seed)
        self.pairs = [
            normalize_pose_pair(_raw_pose(e, "pose1"), _raw_pose(e, "pose2"))
            for e in self.entries
        ]
        self.features = None
        if not augment:
            self.features = np.stack(
                [pose_v2_vector(a, b, angles=angles) for a, b in self.pairs]
            ) if self.pairs else np.zeros((0, pose_v2_dim(angles)), np.float32)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        label = entry["position"]
        if self.features is not None:
            feats = self.features[idx]
        else:
            p1, p2 = self.pairs[idx]
            p1, p2, label = augment_pose(
                p1, p2, label, rng=self.rng, params=self.augment_params
            )
            feats = pose_v2_vector(p1, p2, angles=self.angles)
        return (
            torch.from_numpy(np.ascontiguousarray(feats)),
            CLASS_TO_IDX[label],
            entry["image"],
        )


# ---------------------------------------------------------------------------
# Cropped-image branch (v4 plan, step 3): crop around the two athletes to
# remove most of the scene (the camera/scene shortcut behind the back/turtle
# sink). New functions only; BJJDataset/HybridDataset are unchanged.
# ---------------------------------------------------------------------------

CROP_MARGIN = 0.2
MIN_CROP_PX = 32.0


def crop_box(entry: dict, image_size, margin: float = CROP_MARGIN,
             conf_threshold: float = CONF_THRESHOLD):
    """Square crop (left, top, right, bottom) around both athletes.

    Union of the boxes of the keypoints with ``c >= conf_threshold`` of
    both poses, side = longest box side x (1 + ``margin``) (at least
    ``MIN_CROP_PX``), centred on the union box and shifted to lie inside
    the image when it fits. Without usable keypoints, or when the box
    does not overlap the image at all (poses not in this image's pixel
    space, see B12), the whole frame padded to a square is used.
    ``image_size`` is (width, height). Coordinates may fall outside the
    image only when the square is larger than the image: PIL pads those
    areas with black.
    """
    width, height = image_size
    pts = []
    for key in ("pose1", "pose2"):
        pose = _raw_pose(entry, key)
        if pose is not None:
            pts.append(pose[pose[:, 2] >= conf_threshold, :2])
    pts = np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)
    overlaps = False
    if len(pts):
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        overlaps = (hi[0] >= 0 and hi[1] >= 0
                    and lo[0] <= width and lo[1] <= height)
    if not len(pts) or not overlaps:
        side = float(max(width, height))
        cx, cy = width / 2.0, height / 2.0
    else:
        side = max(float((hi - lo).max()) * (1.0 + margin), MIN_CROP_PX)
        cx, cy = (lo + hi) / 2.0
        # shift inside the image along each axis where the side fits
        if side <= width:
            cx = min(max(cx, side / 2.0), width - side / 2.0)
        if side <= height:
            cy = min(max(cy, side / 2.0), height - side / 2.0)
    half = side / 2.0
    cx, cy = float(cx), float(cy)
    return (round(cx - half), round(cy - half),
            round(cx + half), round(cy + half))


def build_crop_transforms(image_size: int = 224, train: bool = True):
    """Transforms for square athlete crops (step 3).

    No RandAugment, and ColorJitter without saturation: the gi colour is
    the only image cue for which athlete is X1/X2 (B12). Train:
    RandomResizedCrop(scale 0.85-1), flip, rotation +-10 degrees,
    brightness/contrast 0.2. Eval: resize the (already square) crop.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.0
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class CropDataset(Dataset):
    """Image dataset on square crops around the two athletes (step 3).

    Same item format as ``BJJDataset`` (image, label, name), so train.py,
    evaluate.py and ensemble.py route it like an image-only model.
    """

    def __init__(self, entries, images_root, transform=None, image_ext=".jpg",
                 margin: float = CROP_MARGIN):
        self.entries = list(entries)
        self.images_root = images_root
        self.transform = transform
        self.image_ext = image_ext
        self.margin = margin

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        path = os.path.join(
            self.images_root, f"{entry['image']}{self.image_ext}"
        )
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.crop(crop_box(entry, img.size, margin=self.margin))
            if self.transform is not None:
                img = self.transform(img)
        return img, CLASS_TO_IDX[entry["position"]], entry["image"]
