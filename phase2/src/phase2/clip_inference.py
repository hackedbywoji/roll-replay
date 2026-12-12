"""Clip inference: run the FROZEN Roll Replay pipeline on a match video.

Video in; annotated video + JSON out (per-second position timeline with
confidences, time in each position, diagnostics). Nothing here retrains
or retunes anything: the two members, the fusion weight (w = 0.75 from
``configs/fusion_pose_crop.yaml``), the 16-frame TCN window, max_gap = 5
and the HMM-Viterbi decoding are exactly the frozen spec in
``final-pipeline.md``. The HMM transition matrix is read from
``release/hmm_transitions_train.npy`` (train split only; see
``export_transitions``).

Stages (each reads the video sequentially; frames are never all held in
memory):

1. **Resample** the clip to the frame rate the TCN was trained at
   (``TRAINING_FPS`` = 30, an assumption: the dataset does not record its
   fps; see ``resample_indices``). Never upsampled.
2. **Track people** with the Phase 1 detector (``yolo11s.pt``) and the
   Ultralytics tracker, on the resampled frames.
3. **Select the athletes** (``AthleteSelector``): the two athletes are a
   region, not necessarily two tracks, because the detector often merges
   two entangled grapplers into one box. Optional seed points (a click on
   each athlete) override the automatic pick. Rejected tracks (referee,
   crowd) are kept for the diagnostics and to veto skeletons.
4. **Pose per athlete**: YOLO11-pose on an upscaled crop around the
   athlete region (far, small athletes get many more keypoints that way),
   at most two skeletons kept (``pick_skeletons``).
5. **Identity** A/B (= pose1/pose2 = the dataset's athlete 1/2) carried
   frame to frame by keypoint distance (``assign_identities``); frames
   where the two bodies overlap are flagged as entangled (swap risk).
6. **Frozen classifier**: pose TCN on 16-frame windows of the same pose v2
   features as training (``PoseSequences``: same normalisation, same
   missing-pose zeros + presence flags, same segment rule), crop
   EfficientNet-B0 on the training crop rule (``infer.predict``),
   log-linear fusion, HMM-Viterbi per segment.
7. **Timeline**: per-second majority label, run-length segments, time in
   each position and in each position family (athlete-agnostic).

Honest labelling: the weights were trained on the Ljubljana BJJ dataset
(gi sparring filmed from the side by three phone cameras, dataset poses); on any
other footage the predictions are out-of-domain and unvalidated. The JSON
and the CLI both say so (``DOMAIN_NOTICE``).

Run from phase2/:
    PYTHONPATH=src python -m phase2.clip_inference VIDEO --out-dir OUT \\
        [--seed X,Y --seed X,Y --seed-time 0] [--start 0 --duration 60]
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import yaml

from .data import CLASSES, NUM_CLASSES, NUM_KEYPOINTS

PHASE2_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_DIR = os.path.dirname(PHASE2_DIR)
FUSION_CONFIG = os.path.join(PHASE2_DIR, "configs", "fusion_pose_crop.yaml")
TRANSITIONS_PATH = os.path.join(PHASE2_DIR, "release", "hmm_transitions_train.npy")
# Copy of the Phase 1 tracker config (repo/trackers/), kept in phase2/ so
# the package is self-contained (Docker / Space builds use phase2/ only).
TRACKER_CONFIG = os.path.join(PHASE2_DIR, "configs", "ultralytics_tracker.yaml")

# The dataset does not record its frame rate. Frames are numbered
# consecutively (median gap 1 in every train stream) and the material was
# filmed on phones, so 30 fps is the working assumption; the clip is
# resampled to it and the motion check in the diagnostics compares
# per-frame keypoint motion with the training data.
TRAINING_FPS = 30.0
# Median per-frame displacement of a normalised keypoint (torso units),
# consecutive frames, train split (streams 00/03/06/09/11/14), measured
# 2026-12-12 on the dataset poses: lag 1 0.053, lag 2 0.079, lag 3 0.103.
TRAIN_MOTION_LAG1 = 0.053
MAX_GAP = 5  # frozen (final-pipeline.md); in resampled frames
DET_CONF = 0.1  # detector cut before the tracker (see track_people)

DOMAIN_NOTICE = {
    "trained_on": (
        "Ljubljana BJJ Positions Dataset (ViCoS Lab, University of "
        "Ljubljana): gi sparring filmed from the side by three phone cameras, "
        "the dataset's own verified poses."
    ),
    "weights_licence": (
        "CC BY-NC-SA 4.0, inherited from the dataset: non-commercial use "
        "only, ShareAlike."
    ),
    "pose_estimator": (
        "Ultralytics YOLO11-pose and YOLO11 detector (AGPL-3.0). These are "
        "not the poses the classifier was trained on."
    ),
    "out_of_domain": (
        "Predictions on any other footage (competitions, other cameras, "
        "other gyms, no-gi) are OUT-OF-DOMAIN and unvalidated: no accuracy "
        "figure applies to them."
    ),
    "reported_numbers": (
        "The pipeline's only reported figure here is VALIDATION "
        "macro_f1_present 0.8151 (Ljubljana held-out camera views, 14 of 18 "
        "classes, dataset poses). It does not measure this clip."
    ),
}


def notice_text() -> str:
    return (
        "OUT-OF-DOMAIN NOTICE: model trained on Ljubljana gi side-camera "
        "footage (CC BY-NC-SA 4.0 weights, non-commercial). Predictions on "
        "other footage are out-of-domain and unvalidated. Pose/detection: "
        "Ultralytics YOLO11 (AGPL-3.0)."
    )


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_indices(n_frames: int, src_fps: float, target_fps: float = TRAINING_FPS,
                     start_frame: int = 0, end_frame: int | None = None):
    """Source frame indices to keep so the clip runs at ``target_fps``.

    Frames are taken at the nearest source frame to every 1/target_fps
    seconds; never upsampled (a clip slower than the target keeps every
    frame and runs at its own rate). Returns (indices int64, effective fps).
    """
    if n_frames <= 0 or src_fps <= 0:
        raise ValueError("need a positive frame count and fps")
    end = n_frames if end_frame is None else min(end_frame, n_frames)
    if not 0 <= start_frame < end:
        raise ValueError("empty frame range")
    if target_fps <= 0 or target_fps >= src_fps * 0.999:
        return np.arange(start_frame, end, dtype=np.int64), float(src_fps)
    step = src_fps / target_fps
    idx = np.round(start_frame + np.arange(0, end - start_frame, step)).astype(np.int64)
    idx = np.unique(idx[idx < end])
    return idx, float(target_fps)


# ---------------------------------------------------------------------------
# Box helpers
# ---------------------------------------------------------------------------

def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def frac_inside(inner, outer) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = box_area(inner)
    return ix * iy / a if a > 0 else 0.0


def box_union(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.array([boxes[:, 0].min(), boxes[:, 1].min(),
                     boxes[:, 2].max(), boxes[:, 3].max()])


def box_gap(a, b) -> float:
    """Distance between two boxes (0 when they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


def expand_box(box, margin: float, size, min_side: float = 0.0):
    """Grow ``box`` by ``margin`` x its longest side on every edge (and to at
    least ``min_side``), clipped to the image ``size`` = (width, height)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    side = max(x2 - x1, y2 - y1)
    pad = margin * side
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = max((x2 - x1) / 2 + pad, min_side / 2)
    hh = max((y2 - y1) / 2 + pad, min_side / 2)
    w, h = size
    return np.array([max(0.0, cx - hw), max(0.0, cy - hh),
                     min(float(w), cx + hw), min(float(h), cy + hh)])


def point_in_polygon(x: float, y: float, poly) -> bool:
    """Even-odd rule; ``poly`` is a list of (x, y)."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xc:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# Athlete selection
# ---------------------------------------------------------------------------

UPRIGHT_HW = 1.8  # box height/width above this = standing upright
# A track joining the athletes must be at least this fraction of the
# athlete region's area (spectators behind the mat are far smaller).
MIN_AREA_RATIO = 0.2


def plausible_athlete_box(b, region) -> bool:
    """Size and ground-contact test for a box joining the athlete region:
    area >= ``MIN_AREA_RATIO`` x region area, and its bottom (feet) in the
    lower half of the region or below (people standing behind the mat
    have their feet above the athletes)."""
    if box_area(b) < MIN_AREA_RATIO * box_area(region):
        return False
    return b[3] >= region[1] + 0.5 * (region[3] - region[1])


@dataclass
class TrackStats:
    track_id: int
    n: int
    presence: float      # fraction of sampled frames the track is seen in
    area: float          # median box area / frame area
    hw: float            # median height/width
    upright: float       # fraction of frames with h/w > UPRIGHT_HW
    contact: float       # fraction of its frames touching a similar-size box
    in_region: float     # fraction of frames whose feet are in the mat polygon
    score: float = 0.0


def track_stats(frames_tracks, frame_size, polygon=None) -> dict:
    """Per-track features for the athlete score.

    ``frames_tracks``: list (one per sampled frame) of float arrays
    (N, 6) = [track_id, x1, y1, x2, y2, conf]. ``polygon``: optional mat
    region, (x, y) pixel points; a box counts as inside when its
    bottom-centre (feet) is inside.
    """
    w, h = frame_size
    n_frames = max(len(frames_tracks), 1)
    per = {}
    for rows in frames_tracks:
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        areas = [box_area(r[1:5]) for r in rows]
        for i, r in enumerate(rows):
            b = r[1:5]
            bw, bh = max(b[2] - b[0], 1e-6), max(b[3] - b[1], 1e-6)
            touch = False
            for j, o in enumerate(rows):
                if i == j:
                    continue
                ratio = min(areas[i], areas[j]) / max(areas[i], areas[j], 1e-9)
                if ratio > 0.3 and box_gap(b, o[1:5]) <= 0.15 * max(bh, bw):
                    touch = True
                    break
            feet_in = (point_in_polygon((b[0] + b[2]) / 2, b[3], polygon)
                       if polygon else True)
            d = per.setdefault(int(r[0]), {"area": [], "hw": [], "touch": 0,
                                           "in": 0})
            d["area"].append(areas[i] / (w * h))
            d["hw"].append(bh / bw)
            d["touch"] += touch
            d["in"] += feet_in
    out = {}
    for tid, d in per.items():
        n = len(d["area"])
        hw = np.asarray(d["hw"])
        out[tid] = TrackStats(
            track_id=tid, n=n, presence=n / n_frames,
            area=float(np.median(d["area"])), hw=float(np.median(hw)),
            upright=float(np.mean(hw > UPRIGHT_HW)), contact=d["touch"] / n,
            in_region=d["in"] / n,
        )
    return out


def athlete_scores(stats: dict) -> dict:
    """Athlete-likeness per track (higher = more likely an athlete).

    score = presence x relative size x groundedness x (0.5 + 0.5 contact)
    x in_region. Size (linear) is relative to the largest long-lived track
    (athletes and referee are the big people nearest the camera; the
    crowd is small and fragmented). Groundedness penalises tracks that
    stand upright most of the time (the referee), down to 0.25.
    """
    long_lived = [s.area for s in stats.values() if s.presence >= 0.2]
    ref_area = max(long_lived) if long_lived else max(
        (s.area for s in stats.values()), default=1.0)
    out = {}
    for tid, s in stats.items():
        size = min(1.0, s.area / max(ref_area, 1e-12))
        grounded = 1.0 - 0.75 * s.upright
        s.score = (s.presence * size * grounded
                   * (0.5 + 0.5 * s.contact) * s.in_region)
        out[tid] = s.score
    return out


@dataclass
class Selection:
    """Per sampled frame: the athlete region (or None) and the track ids
    used for it; plus the overall choice for the diagnostics."""
    roi: list                     # per frame: np.array(4) or None
    athlete_ids: list             # per frame: sorted list of track ids
    rejected_boxes: list          # per frame: list of (track_id, box)
    method: str = "auto"
    initial_ids: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    adopted: list = field(default_factory=list)   # (frame, track_id)
    dropped: list = field(default_factory=list)   # (frame, track_id)
    held_frames: int = 0
    lost_frames: int = 0
    held: list = field(default_factory=list)      # per frame: region held


def _seed_tracks(rows, seeds, frame_size):
    """Track ids under (or nearest to) each seed point in one frame."""
    ids = []
    diag = float(np.hypot(*frame_size))
    for sx, sy in seeds:
        best, best_d = None, 0.05 * diag
        for r in rows:
            b = r[1:5]
            inside = b[0] <= sx <= b[2] and b[1] <= sy <= b[3]
            d = 0.0 if inside else box_gap(b, (sx, sy, sx, sy))
            if inside:
                # several boxes can contain the click: prefer the smallest
                d = -1.0 / max(box_area(b), 1.0)
            if d < best_d:
                best, best_d = int(r[0]), d
        if best is not None and best not in ids:
            ids.append(best)
    return ids


def initial_athletes(stats: dict, frames_tracks, max_ids: int = 2) -> list:
    """Automatic pick: the best-scoring track, plus the track it is most
    often in contact with if that one is also athlete-like (its score at
    least 35% of the best). One id is a valid answer: the detector often
    merges two entangled athletes into one box."""
    if not stats:
        return []
    ranked = sorted(stats.values(), key=lambda s: s.score, reverse=True)
    best = ranked[0]
    chosen = [best.track_id]
    together = {}
    for rows in frames_tracks:
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        mine = [r for r in rows if int(r[0]) == best.track_id]
        if not mine:
            continue
        b = mine[0][1:5]
        scale = max(b[2] - b[0], b[3] - b[1])
        for r in rows:
            tid = int(r[0])
            if tid != best.track_id and box_gap(b, r[1:5]) <= 0.15 * scale:
                together[tid] = together.get(tid, 0) + 1
    partners = sorted(
        (t for t in together
         if stats[t].score >= 0.35 * best.score and stats[t].upright < 0.8
         and stats[t].area >= MIN_AREA_RATIO * best.area),
        key=lambda t: (together[t], stats[t].score), reverse=True)
    chosen += partners[: max_ids - 1]
    return chosen


class AthleteSelector:
    """Follows the athlete region frame to frame.

    The athletes are tracked as a *region* (union of the athlete track
    boxes), because the detector often merges two entangled grapplers into
    one box and the tracker re-numbers people after occlusions.

    - start: seed points at ``seed_frame`` (the boxes under each click) or
      the automatic pick (``initial_athletes``), at the first frame where
      an initial id is visible. The follower runs forwards from there and
      backwards to the start of the clip, with the same rules;
    - every frame: region = union of the present athlete boxes;
    - rejected: any other track seen for more than ``established_s`` (the
      referee, spectators) is never adopted;
    - adoption: a *young* track (seen for at most ``young_s``) joins the
      athletes when it touches the previous region (box gap <= 15% of its
      size) while fewer than two athlete boxes are visible, or when it
      overlaps the region (IoU >= ``adopt_iou`` or centre inside). This
      is how an athlete splitting off a merged box, or a re-numbered
      athlete, is picked up;
    - dropping: an athlete id that stands upright at more than half its
      height from every other athlete box for ``drop_after_s`` is dropped
      and rejected (a referee adopted while he stood close);
    - loss: with no athlete box visible the last region is held for
      ``hold_s``; after that the frame has no region until a young track
      touches the held region or, once it is gone, the best-scoring
      non-rejected track is re-acquired.
    """

    def __init__(self, frame_size, fps: float, polygon=None, seeds=None,
                 seed_frame: int = 0, adopt_iou: float = 0.3,
                 hold_s: float = 3.0, drop_after_s: float = 3.0,
                 young_s: float = 0.5, established_s: float = 1.0):
        self.frame_size = frame_size
        self.fps = fps
        self.polygon = polygon
        self.seeds = seeds
        self.seed_frame = seed_frame
        self.adopt_iou = adopt_iou
        self.hold = max(1, round(hold_s * fps))
        self.drop_after = max(1, round(drop_after_s * fps))
        self.young = max(1, round(young_s * fps))
        self.established = max(self.young + 1, round(established_s * fps))

    def run(self, frames_tracks) -> Selection:
        frames_tracks = [np.asarray(r, dtype=np.float64).reshape(-1, 6)
                         for r in frames_tracks]
        n = len(frames_tracks)
        stats = track_stats(frames_tracks, self.frame_size, self.polygon)
        scores = athlete_scores(stats)
        method = "auto"
        init, start = [], 0
        if self.seeds and n:
            start = min(max(self.seed_frame, 0), n - 1)
            init = _seed_tracks(frames_tracks[start], self.seeds, self.frame_size)
            method = "seed"
            if not init:
                method = "auto (seeds matched no person)"
        if not init:
            init = initial_athletes(stats, frames_tracks)
            start = next((f for f, rows in enumerate(frames_tracks)
                          if set(rows[:, 0].astype(int)) & set(init)), 0)
        sel = Selection(roi=[None] * n, athlete_ids=[[] for _ in range(n)],
                        rejected_boxes=[[] for _ in range(n)], method=method,
                        held=[False] * n,
                        initial_ids=[int(t) for t in init],
                        scores={int(k): round(float(v), 4)
                                for k, v in scores.items()})
        if n:
            self._follow(frames_tracks, range(start, n), init, scores, sel)
            if start > 0:
                self._follow(frames_tracks, range(start - 1, -1, -1), init,
                             scores, sel, first_box=frames_tracks[start])
        return sel

    def _feet_ok(self, b) -> bool:
        return (self.polygon is None
                or point_in_polygon((b[0] + b[2]) / 2, b[3], self.polygon))

    def _follow(self, frames_tracks, order, init, scores, sel, first_box=None):
        athletes = {int(t) for t in init}
        rejected, seen, apart = set(), {}, {}
        last_roi, since_seen = None, 0
        # everyone else visible where the follower starts is established
        # (referee, spectators): never adopted
        start_rows = frames_tracks[order[0]] if first_box is None else first_box
        rejected |= {int(r[0]) for r in start_rows} - athletes
        if first_box is not None:
            boxes0 = {int(r[0]): r[1:5] for r in first_box}
            known = [boxes0[t] for t in athletes if t in boxes0]
            last_roi = box_union(known) if known else None
        for f in order:
            rows = frames_tracks[f]
            boxes = {int(r[0]): r[1:5] for r in rows}
            for t in boxes:
                seen[t] = seen.get(t, 0) + 1
                if (t not in athletes and seen[t] > self.established):
                    rejected.add(t)
            present = [t for t in athletes if t in boxes]
            if last_roi is not None:
                for t, b in boxes.items():
                    if t in athletes or t in rejected or seen[t] > self.young:
                        continue
                    if not self._feet_ok(b) or not plausible_athlete_box(b, last_roi):
                        continue
                    side = max(b[2] - b[0], b[3] - b[1])
                    touching = box_gap(b, last_roi) <= 0.15 * side
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    strong = (box_iou(b, last_roi) >= self.adopt_iou
                              or (last_roi[0] <= cx <= last_roi[2]
                                  and last_roi[1] <= cy <= last_roi[3]))
                    if strong or (touching and len(present) < 2):
                        athletes.add(t)
                        present.append(t)
                        sel.adopted.append((f, t))
            if len(present) >= 2:
                for t in list(present):
                    b = boxes[t]
                    bh = b[3] - b[1]
                    hw = bh / max(b[2] - b[0], 1e-6)
                    gap = min(box_gap(b, boxes[o]) for o in present if o != t)
                    apart[t] = apart.get(t, 0) + 1 if (
                        hw > UPRIGHT_HW and gap > 0.5 * bh) else 0
                    if apart[t] >= self.drop_after and len(present) >= 2:
                        athletes.discard(t)
                        rejected.add(t)
                        present.remove(t)
                        sel.dropped.append((f, t))
            if not present and last_roi is None:
                cands = [t for t, b in boxes.items() if t not in rejected
                         and scores.get(t, 0.0) > 0 and self._feet_ok(b)]
                if cands:
                    t = max(cands, key=lambda c: scores[c])
                    athletes.add(t)
                    present = [t]
                    sel.adopted.append((f, t))
            if present:
                roi = box_union([boxes[t] for t in present])
                last_roi, since_seen = roi, 0
                sel.roi[f] = roi
            elif last_roi is not None and since_seen < self.hold:
                since_seen += 1
                sel.held_frames += 1
                sel.held[f] = True
                sel.roi[f] = last_roi.copy()
            else:
                last_roi = None
                sel.lost_frames += 1
            sel.athlete_ids[f] = sorted(present)
            sel.rejected_boxes[f] = [(t, b) for t, b in boxes.items()
                                     if t not in present]


# ---------------------------------------------------------------------------
# Pose per athlete
# ---------------------------------------------------------------------------

def pick_skeletons(cands, roi, rejected_boxes, max_n: int = 2,
                   min_score: float = 0.15):
    """Choose at most ``max_n`` pose detections that belong to the athletes.

    ``cands``: list of dicts {"box": (4,), "conf": float, "kpts": (17, 3)}
    in full-frame pixels. Score = detection conf x fraction of the
    candidate box inside the athlete region. A candidate must also pass
    ``plausible_athlete_box`` (big enough, feet in the lower half of the
    region): spectators standing behind the mat overlap the top of the
    region but have their feet above the athletes. A candidate that matches a
    rejected track (IoU >= 0.5) better than the region is vetoed (that is
    the referee or a spectator standing inside the crop). Returns the
    chosen candidates, best first.
    """
    if roi is None:
        return []
    scored = []
    for c in cands:
        b = c["box"]
        inside = frac_inside(b, roi)
        veto = any(box_iou(b, rb) >= 0.5 and box_iou(b, rb) > box_iou(b, roi)
                   for _, rb in rejected_boxes)
        s = float(c["conf"]) * inside
        if not veto and s >= min_score and plausible_athlete_box(b, roi):
            scored.append((s, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:max_n]]


def _pose_scale(kpts) -> float:
    ok = kpts[:, 2] > 0.3
    if ok.sum() < 2:
        return 0.0
    pts = kpts[ok, :2]
    return float(np.hypot(*(pts.max(0) - pts.min(0))))


def pose_distance(a, b) -> float:
    """Mean distance of the keypoints confident in both poses, divided by
    the larger pose extent; inf when fewer than 3 are shared."""
    ok = (a[:, 2] > 0.3) & (b[:, 2] > 0.3)
    if ok.sum() < 3:
        return float("inf")
    scale = max(_pose_scale(a), _pose_scale(b), 1e-6)
    return float(np.linalg.norm(a[ok, :2] - b[ok, :2], axis=1).mean() / scale)


def _centre(c):
    b = c["box"]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def assign_identities(per_frame, seeds=None, memory: int = 30,
                      entangled_iou: float = 0.3):
    """Order each frame's skeletons as (A, B) consistently over time.

    ``per_frame``: list of lists of candidates (``pick_skeletons``
    output). Returns (poses (T, 2, 17, 3) float32 pixel keypoints with
    zeros where missing, present (T, 2) bool, entangled (T,) bool,
    ambiguous (T,) bool).

    A and B are first fixed at the first frame with two skeletons: the
    skeleton nearest seed 1 is A (without seeds: the left-most one). After
    that each frame's skeletons go to whichever assignment has the
    smaller total distance to A's and B's last seen poses (keypoint
    distance, centre distance as fallback), remembered for ``memory``
    frames. A frame is *entangled* when the two skeleton boxes overlap
    (IoU >= ``entangled_iou``) and *ambiguous* when both assignments cost
    nearly the same: identity swaps happen there and nowhere else.
    """
    T = len(per_frame)
    poses = np.zeros((T, 2, NUM_KEYPOINTS, 3), dtype=np.float32)
    present = np.zeros((T, 2), dtype=bool)
    entangled = np.zeros(T, dtype=bool)
    ambiguous = np.zeros(T, dtype=bool)
    last = [None, None]   # last seen candidate per identity
    age = [10**9, 10**9]

    def cost(c, ident):
        if last[ident] is None or age[ident] > memory:
            return None
        d = pose_distance(c["kpts"], last[ident]["kpts"])
        if np.isfinite(d):
            return d
        lb = last[ident]["box"]
        scale = max(lb[2] - lb[0], lb[3] - lb[1], 1e-6)
        return float(np.linalg.norm(_centre(c) - _centre(last[ident])) / scale)

    for t, cands in enumerate(per_frame):
        cands = list(cands)[:2]
        age = [a + 1 for a in age]
        if len(cands) == 2:
            entangled[t] = box_iou(cands[0]["box"], cands[1]["box"]) >= entangled_iou
        order = None
        if len(cands) == 2:
            c = [[cost(cands[i], j) for j in range(2)] for i in range(2)]
            fresh = [c[0][j] is not None for j in range(2)]
            if all(fresh):
                keep = c[0][0] + c[1][1]
                swap = c[0][1] + c[1][0]
                order = (0, 1) if keep <= swap else (1, 0)
                ambiguous[t] = abs(keep - swap) < 0.1 * max(keep, swap, 1e-6) + 0.02
            elif any(fresh):
                # one identity remembered: give it its nearest skeleton
                known = 0 if fresh[0] else 1
                near = 0 if c[0][known] <= c[1][known] else 1
                order = (near, 1 - near) if known == 0 else (1 - near, near)
            else:
                # nothing remembered (start, or after a gap longer than
                # ``memory``): seed 1 nearest is A, else the left-most
                if seeds and last[0] is None and last[1] is None:
                    s1 = np.asarray(seeds[0], dtype=float)
                    d0 = np.linalg.norm(_centre(cands[0]) - s1)
                    d1 = np.linalg.norm(_centre(cands[1]) - s1)
                    order = (0, 1) if d0 <= d1 else (1, 0)
                else:
                    left = _centre(cands[0])[0] <= _centre(cands[1])[0]
                    order = (0, 1) if left else (1, 0)
                if last[0] is not None or last[1] is not None:
                    ambiguous[t] = True   # re-initialised after a long gap
            for ident, i in enumerate(order):
                poses[t, ident] = cands[i]["kpts"]
                present[t, ident] = True
                last[ident], age[ident] = cands[i], 0
        elif len(cands) == 1:
            c0, c1 = cost(cands[0], 0), cost(cands[0], 1)
            ident = 1 if (c1 is not None and (c0 is None or c1 < c0)) else 0
            if c0 is not None and c1 is not None:
                ambiguous[t] = abs(c0 - c1) < 0.1 * max(c0, c1, 1e-6) + 0.02
            poses[t, ident] = cands[0]["kpts"]
            present[t, ident] = True
            last[ident], age[ident] = cands[0], 0
    return poses, present, entangled, ambiguous


# ---------------------------------------------------------------------------
# Classifier inputs and outputs
# ---------------------------------------------------------------------------

def pose_entries(poses, present):
    """Annotation-style entries for ``PoseSequences``: one per frame with at
    least one skeleton, ``frame`` = resampled frame index (frames without
    any skeleton are absent, exactly like unannotated frames in the
    dataset, so a run of more than ``MAX_GAP`` of them starts a new
    segment). Keypoints stay in pixels; ``normalize_pose_pair`` (inside
    ``PoseSequences``) applies the training normalisation, confidence
    threshold and missing-pose convention."""
    entries = []
    for t in range(len(poses)):
        if not present[t].any():
            continue
        e = {"image": f"CL{t:07d}", "frame": int(t), "position": CLASSES[0]}
        for k in range(2):
            if present[t, k]:
                e[f"pose{k + 1}"] = poses[t, k].reshape(-1).tolist()
        entries.append(e)
    return entries


def position_family(name: str) -> str:
    """Athlete-agnostic position: mount1/mount2 -> mount."""
    return name[:-1] if name and name[-1] in "12" else name


def per_frame_family_probs(probs) -> dict:
    fam = {}
    for i, c in enumerate(CLASSES):
        fam.setdefault(position_family(c), []).append(i)
    return {f: probs[:, idx].sum(axis=1) for f, idx in fam.items()}


def timeline(times, labels, conf, duration: float, bin_s: float = 1.0,
             min_coverage: float = 0.5):
    """Per-second timeline from per-frame predictions.

    ``times``: seconds of every sampled frame; ``labels``: class index per
    frame or -1 (no prediction: no athletes found); ``conf``: fused
    probability of the decoded class per frame. Each ``bin_s`` bin gets
    the majority class of its predicted frames (ties: higher mean
    confidence) with ``confidence`` = mean of those frames' fused
    probability, and ``coverage`` = predicted frames / frames in the bin.
    Bins below ``min_coverage`` are labelled None.
    """
    times = np.asarray(times, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    conf = np.asarray(conf, dtype=np.float64)
    n_bins = int(np.ceil(duration / bin_s - 1e-9))
    out = []
    for b in range(n_bins):
        lo, hi = b * bin_s, min((b + 1) * bin_s, duration)
        m = (times >= lo) & (times < hi)
        n = int(m.sum())
        pred = m & (labels >= 0)
        cov = float(pred.sum()) / n if n else 0.0
        row = {"t_start": round(lo, 3), "t_end": round(hi, 3), "class": None,
               "family": None, "confidence": None, "coverage": round(cov, 3)}
        if n and cov >= min_coverage:
            labs = labels[pred]
            vals, counts = np.unique(labs, return_counts=True)
            top = counts.max()
            tied = vals[counts == top]
            best = max(tied, key=lambda v: conf[pred][labs == v].mean())
            row["class"] = CLASSES[int(best)]
            row["family"] = position_family(row["class"])
            row["confidence"] = round(float(conf[pred][labs == best].mean()), 4)
        out.append(row)
    return out


def segments_from_labels(times, labels, frame_dt: float):
    """Run-length segments [{start, end, class}] of the per-frame labels
    (-1 = no prediction is a segment of class None)."""
    out = []
    for t, lab in zip(times, labels):
        cls = CLASSES[int(lab)] if lab >= 0 else None
        if out and out[-1]["class"] == cls and abs(out[-1]["end"] - t) < 1.5 * frame_dt:
            out[-1]["end"] = round(float(t) + frame_dt, 3)
        else:
            out.append({"start": round(float(t), 3),
                        "end": round(float(t) + frame_dt, 3), "class": cls})
    return out


def time_in_position(labels, frame_dt: float) -> dict:
    """Seconds per class, per family, and with no prediction."""
    labels = np.asarray(labels, dtype=np.int64)
    by_class, by_family = {}, {}
    for lab in labels[labels >= 0]:
        c = CLASSES[int(lab)]
        by_class[c] = by_class.get(c, 0.0) + frame_dt
        f = position_family(c)
        by_family[f] = by_family.get(f, 0.0) + frame_dt
    def r(d):
        return {k: round(v, 2) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}

    return {"by_class_s": r(by_class), "by_family_s": r(by_family),
            "no_prediction_s": round(float((labels < 0).sum()) * frame_dt, 2)}


# ---------------------------------------------------------------------------
# Frozen pipeline pieces
# ---------------------------------------------------------------------------

def load_frozen_config(path: str = FUSION_CONFIG) -> dict:
    """Member checkpoints and weights from the frozen fusion config."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    members = cfg["members"]
    if len(members) != 2 or cfg.get("fusion") != "log_linear":
        raise ValueError("expected the frozen 2-member log-linear fusion")
    return {
        "fusion": cfg["fusion"],
        "pose_checkpoint": os.path.join(PHASE2_DIR, members[0]["checkpoint"]),
        "crop_checkpoint": os.path.join(PHASE2_DIR, members[1]["checkpoint"]),
        "weights": [float(members[0]["weight"]), float(members[1]["weight"])],
    }


def load_transitions(path: str = TRANSITIONS_PATH) -> np.ndarray:
    trans = np.load(path)
    if trans.shape != (NUM_CLASSES, NUM_CLASSES) or not np.allclose(trans.sum(1), 1.0):
        raise ValueError(f"{path} is not an 18x18 row-stochastic matrix")
    return trans


def export_transitions(annotations: str, split_config: str, out_path: str,
                       max_gap: int = MAX_GAP) -> np.ndarray:
    """Write the frozen HMM transition matrix (train split only).

    Entries of non-train streams are discarded while the JSON is parsed
    (only image/frame/position of train entries are kept), so no test or
    validation label is used. Same estimate as
    ``fused_smoothing.train_transitions``.
    """
    from .data import CLASS_TO_IDX, load_split, stream_of
    from .pose_temporal import segment_ids, sequence_order, transition_matrix

    stream_to_split = load_split(split_config)
    train_streams = {s for s, sp in stream_to_split.items() if sp == "train"}

    def hook(o):
        if "image" in o:
            if stream_of(o["image"]) not in train_streams:
                return None
            return {k: o[k] for k in ("image", "frame", "position")}
        return o

    with open(annotations, encoding="utf-8") as f:
        train = [e for e in json.load(f, object_hook=hook) if e is not None]
    if not train:
        raise ValueError("no train entries")
    names = [e["image"] for e in train]
    frames = [e["frame"] for e in train]
    order = sequence_order(names, frames)
    names = [names[i] for i in order]
    frames = np.asarray(frames, dtype=np.int64)[order]
    labels = np.array([CLASS_TO_IDX[train[i]["position"]] for i in order])
    trans = transition_matrix(labels, segment_ids(names, frames, max_gap))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.save(out_path, trans)
    return trans


def classify_poses(poses, present, pose_checkpoint: str, device="cpu"):
    """Pose TCN probabilities for every frame with a skeleton.

    Returns (frame indices (M,), probs (M, 18), segment ids (M,)), in frame
    order. Same windows/segments/features as ``pose_temporal`` training
    and evaluation (``PoseSequences`` + ``predict_probabilities``).
    """
    import torch

    from .model import load_checkpoint
    from .pose_temporal import PoseSequences, predict_probabilities

    entries = pose_entries(poses, present)
    if not entries:
        return (np.zeros(0, np.int64), np.zeros((0, NUM_CLASSES), np.float32),
                np.zeros(0, np.int64))
    model, cfg = load_checkpoint(pose_checkpoint, torch.device(device))
    data_cfg = cfg.get("data", {})
    seqs = PoseSequences(entries, max_gap=MAX_GAP)
    probs = predict_probabilities(model, seqs, data_cfg.get("window", 16),
                                  torch.device(device),
                                  angles=data_cfg.get("angles", True))
    return seqs.frames.copy(), probs, seqs.segment.copy()


# ---------------------------------------------------------------------------
# Video stages
# ---------------------------------------------------------------------------

def video_info(path: str):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    info = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def video_duration(path: str) -> float:
    """Length in seconds: container duration from ffprobe if available
    (right for variable-frame-rate phone video), else frames / fps."""
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", path], check=False, capture_output=True,
                           text=True, timeout=60)
        try:
            return float(r.stdout.strip())
        except ValueError:
            pass
    info = video_info(path)
    return info["frames"] / info["fps"] if info["fps"] > 0 else 0.0


def prepare_window(src: str, out_path: str, start_s: float = 0.0,
                   max_s: float = 10.0, max_side: int = 1280, fps: float = TRAINING_FPS,
                   timeout_s: float = 300.0) -> dict:
    """Cut ``[start_s, start_s + max_s)`` out of an uploaded video *before*
    the heavy stages, so a long, 4K, HEVC or variable-frame-rate upload
    becomes a short constant-fps H.264 file the pipeline handles in bounded
    time and memory. Needs ffmpeg; without it the original file is returned
    and ``run_clip``'s own start/duration window applies.

    Returns a dict: ``path`` (file to analyse), ``source_duration_s``,
    ``start_s``, ``end_s`` (the window actually analysed, in the source's
    time), ``trimmed`` (True if the source was longer than the window) and
    ``reencoded`` (True if ``path`` is the ffmpeg cut). Raises ValueError if
    the start is past the end of the video."""
    dur = video_duration(src)
    if dur <= 0:
        raise ValueError("could not read the video's length")
    if start_s < 0 or start_s >= dur:
        raise ValueError(f"start time {start_s:.1f} s is past the end of the video "
                         f"({dur:.1f} s)")
    end = min(dur, start_s + max_s)
    out = {"source_duration_s": round(dur, 3), "start_s": round(start_s, 3),
           "end_s": round(end, 3), "trimmed": dur > start_s + max_s + 1e-3,
           "reencoded": False, "path": src}
    if not shutil.which("ffmpeg"):
        return out
    scale = (f"scale='if(gte(iw,ih),min({max_side},iw),-2)'"
             f":'if(gte(iw,ih),-2,min({max_side},ih))'")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start_s:.3f}", "-i", src,
           "-t", f"{end - start_s:.3f}", "-vf", f"{scale},fps={fps:g}", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"could not cut the video with ffmpeg: {r.stderr.strip()[-300:]}")
    out.update(path=out_path, reencoded=True)
    return out


def iter_frames(path: str, indices):
    """Yield (position, source index, BGR frame) for the wanted indices,
    decoding sequentially (no seeking: exact and cheap)."""
    import cv2

    wanted = iter(enumerate(indices))
    pos, target = next(wanted, (None, None))
    cap = cv2.VideoCapture(path)
    i = 0
    try:
        while target is not None:
            ok = cap.grab()
            if not ok:
                break
            if i == target:
                ok, frame = cap.retrieve()
                if ok:
                    yield pos, i, frame
                pos, target = next(wanted, (None, None))
            i += 1
    finally:
        cap.release()


def track_people(video, indices, detector="yolo11s.pt", tracker=TRACKER_CONFIG,
                 imgsz: int = 640, conf: float = DET_CONF, device="cpu", log=print):
    """Stage 2: person tracks on the resampled frames -> list of (N, 6).

    ``conf`` is deliberately low (0.1): the tracker config decides what
    starts a track (``new_track_thresh``) and associates low-score boxes
    with live tracks (``track_low_thresh``); cutting at 0.25 before the
    tracker drops exactly the entangled, lying athletes it should keep."""
    from ultralytics import YOLO

    model = YOLO(detector)
    out = [np.zeros((0, 6))] * len(indices)
    t0 = time.time()
    for pos, _, frame in iter_frames(video, indices):
        r = model.track(frame, persist=True, tracker=tracker, classes=[0],
                        conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        b = r.boxes
        if b.id is not None and len(b):
            out[pos] = np.concatenate(
                [b.id.cpu().numpy()[:, None], b.xyxy.cpu().numpy(),
                 b.conf.cpu().numpy()[:, None]], axis=1)
        if (pos + 1) % 300 == 0:
            log(f"  tracked {pos + 1}/{len(indices)} frames "
                f"({time.time() - t0:.0f}s)")
    return out


def estimate_poses(video, indices, selection: Selection, frame_size,
                   pose_model="yolo11s-pose.pt", imgsz: int = 640,
                   margin: float = 0.25, min_side: float = 256.0,
                   device="cpu", log=print):
    """Stage 4: YOLO11-pose on an upscaled crop around the athlete region.

    While the selector is only *holding* a region (no athlete box
    detected), the region follows the skeletons found in the previous
    frame instead (the union of their boxes), so a pair the detector lost
    is not left behind if it moves.

    Returns per frame the chosen skeletons (``pick_skeletons``) in
    full-frame pixels, and the number of raw pose detections."""
    from ultralytics import YOLO

    model = YOLO(pose_model)
    chosen = [[] for _ in indices]
    raw = np.zeros(len(indices), dtype=np.int64)
    t0 = time.time()
    prev = None   # union of the previous frame's chosen skeleton boxes
    for pos, _, frame in iter_frames(video, indices):
        roi = selection.roi[pos]
        if roi is None:
            prev = None
            continue
        held = bool(selection.held[pos]) if selection.held else False
        if held and prev is not None:
            roi = prev
            selection.roi[pos] = roi
        x1, y1, x2, y2 = expand_box(roi, margin, frame_size, min_side).round().astype(int)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        r = model.predict(crop, imgsz=imgsz, conf=0.25, device=device,
                          verbose=False)[0]
        cands = []
        if r.keypoints is not None and len(r.boxes):
            kp = r.keypoints.data.cpu().numpy().copy()  # (n, 17, 3)
            kp[..., 0] += x1
            kp[..., 1] += y1
            bx = r.boxes.xyxy.cpu().numpy() + np.array([x1, y1, x1, y1])
            for k in range(len(bx)):
                cands.append({"box": bx[k], "conf": float(r.boxes.conf[k]),
                              "kpts": kp[k].astype(np.float32)})
        raw[pos] = len(cands)
        chosen[pos] = pick_skeletons(cands, roi, selection.rejected_boxes[pos])
        prev = (box_union([c["box"] for c in chosen[pos]]) if chosen[pos]
                else (prev if held else None))
        if (pos + 1) % 300 == 0:
            log(f"  posed {pos + 1}/{len(indices)} frames ({time.time() - t0:.0f}s)")
    return chosen, raw


def crop_probabilities(video, indices, frames_with_pose, poses, present,
                       crop_checkpoint, device="cpu", batch_size: int = 16,
                       log=print):
    """Crop EfficientNet-B0 probabilities for the given frames.

    Same input path as ``infer.predict`` (and evaluation): the training
    crop rule ``data.crop_box`` (union of both poses' keypoints with
    c >= 0.3, + ``crop_margin``, square) and the eval transforms of
    ``data.build_crop_transforms``; only batched. Identity order does not
    matter for the crop.
    """
    import cv2
    import torch
    from PIL import Image

    from .data import build_crop_transforms, crop_box
    from .infer import load_for_inference

    model, config, _ = load_for_inference(crop_checkpoint, device)
    data_cfg = config.get("data", {})
    if not data_cfg.get("crop", False):
        raise ValueError("crop member checkpoint is not a cropped-image model")
    transform = build_crop_transforms(data_cfg.get("image_size", 224), train=False)
    margin = data_cfg.get("crop_margin", 0.2)
    model_device = next(model.parameters()).device
    wanted = {int(f) for f in frames_with_pose}
    out, batch, keys = {}, [], []
    t0 = time.time()

    def flush():
        with torch.no_grad():
            probs = torch.softmax(model(torch.stack(batch).to(model_device)), dim=1)
        for k, pr in zip(keys, probs.cpu().numpy()):
            out[k] = pr.astype(np.float32)
        batch.clear()
        keys.clear()

    for pos, _, frame in iter_frames(video, indices):
        if pos not in wanted:
            continue
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        entry = {}
        for k in range(2):
            if present[pos, k]:
                entry[f"pose{k + 1}"] = poses[pos, k].tolist()
        batch.append(transform(img.crop(crop_box(entry, img.size, margin=margin))))
        keys.append(pos)
        if len(batch) == batch_size:
            flush()
            if len(out) % 320 == 0:
                log(f"  crop model {len(out)}/{len(wanted)} frames "
                    f"({time.time() - t0:.0f}s)")
    if batch:
        flush()
    if not len(frames_with_pose):
        return np.zeros((0, NUM_CLASSES), np.float32)
    return np.stack([out[int(f)] for f in frames_with_pose])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
_ID_COLOURS = [(255, 140, 0), (0, 165, 255)]  # BGR: A blue-ish, B orange


def _family_colour(fam: str):
    if fam is None:
        return (60, 60, 60)
    h = sum(ord(ch) * (i + 7) for i, ch in enumerate(fam)) % 180
    import cv2

    hsv = np.uint8([[[h, 200, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def render_video(video, indices, fps, out_path, selection, poses, present,
                 frame_labels, frame_conf, entangled, frame_size, log=print):
    """Annotated video at the effective fps: athlete region, skeletons
    (A blue, B orange), rejected people in grey, the decoded class, a
    timeline strip coloured by position family, and the notice."""
    import cv2

    w, h = frame_size
    strip_h = 28
    tmp = out_path + ".tmp.mp4"
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (w, h + strip_h))
    n = len(indices)
    strip = np.zeros((strip_h, w, 3), dtype=np.uint8)
    for t in range(n):
        x0, x1 = int(t * w / n), int((t + 1) * w / n) + 1
        lab = frame_labels[t]
        col = _family_colour(position_family(CLASSES[lab]) if lab >= 0 else None)
        strip[:, x0:x1] = col
    font = cv2.FONT_HERSHEY_SIMPLEX
    for pos, _, frame in iter_frames(video, indices):
        for _, b in selection.rejected_boxes[pos]:
            p = b.astype(int)
            cv2.rectangle(frame, (p[0], p[1]), (p[2], p[3]), (128, 128, 128), 1)
        roi = selection.roi[pos]
        if roi is not None:
            p = roi.astype(int)
            cv2.rectangle(frame, (p[0], p[1]), (p[2], p[3]), (0, 255, 0), 2)
        for k in range(2):
            if not present[pos, k]:
                continue
            kp = poses[pos, k]
            for a, b in _SKELETON:
                if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                    cv2.line(frame, tuple(kp[a, :2].astype(int)),
                             tuple(kp[b, :2].astype(int)), _ID_COLOURS[k], 2)
            ok = kp[:, 2] > 0.3
            if ok.any():
                top = kp[ok][np.argmin(kp[ok, 1])]
                cv2.putText(frame, "A" if k == 0 else "B",
                            (int(top[0]), int(top[1]) - 6), font, 0.6,
                            _ID_COLOURS[k], 2)
        lab = frame_labels[pos]
        text = (f"{CLASSES[lab]}  p={frame_conf[pos]:.2f}" if lab >= 0
                else "no athletes / no prediction")
        if entangled[pos]:
            text += "  [entangled: A/B may swap]"
        cv2.rectangle(frame, (0, 0), (w, 54), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, 22), font, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "OUT-OF-DOMAIN demo: trained on Ljubljana gi "
                    "side-camera footage (CC BY-NC-SA). Unvalidated here.",
                    (10, 46), font, 0.45, (0, 200, 255), 1)
        bar = strip.copy()
        cx = int((pos + 0.5) * w / n)
        cv2.line(bar, (cx, 0), (cx, strip_h), (255, 255, 255), 2)
        writer.write(np.vstack([frame, bar]))
    writer.release()
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v",
                            "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                            out_path], capture_output=True, check=False)
        if r.returncode == 0:
            os.remove(tmp)
            return out_path
        log("  ffmpeg re-encode failed; keeping the mp4v file")
    os.replace(tmp, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def motion_check(poses, present, lag: int = 1):
    """Median per-frame displacement of normalised keypoints (torso units)
    between frames ``lag`` apart, same measure as ``TRAIN_MOTION_LAG1``.
    A ratio far above 1 means the clip moves faster per frame than the
    training data (wrong fps, or pose jitter)."""
    from .data import normalize_pose_pair

    vals = []
    for t in range(len(poses) - lag):
        a = normalize_pose_pair(poses[t, 0] if present[t, 0] else None,
                                poses[t, 1] if present[t, 1] else None)
        b = normalize_pose_pair(poses[t + lag, 0] if present[t + lag, 0] else None,
                                poses[t + lag, 1] if present[t + lag, 1] else None)
        for p, q in zip(a, b):
            if p is None or q is None:
                continue
            ok = (p[:, 2] > 0) & (q[:, 2] > 0)
            if ok.sum() >= 5:
                vals.append(np.linalg.norm(p[ok, :2] - q[ok, :2], axis=1).mean())
    return float(np.median(vals)) if vals else None


def run_clip(video, out_dir, target_fps=TRAINING_FPS, start_s=0.0,
             duration_s=None, seeds=None, seed_time_s=0.0, polygon=None,
             detector="yolo11s.pt", pose_model="yolo11s-pose.pt",
             det_imgsz=640, pose_imgsz=640, device="cpu", render=True,
             transitions=TRANSITIONS_PATH, pose_checkpoint=None,
             crop_checkpoint=None, log=None) -> dict:
    """Run every stage on one video; write ``<stem>_positions.json`` and
    (``render``) ``<stem>_annotated.mp4`` in ``out_dir``. Returns the JSON.

    ``pose_checkpoint`` / ``crop_checkpoint`` replace the member paths of
    the frozen config (e.g. the weights-only release copies); the fusion
    weights always come from the frozen config."""
    if log is None:
        def log(*a):
            print(*a, flush=True)
    from .ensemble import fuse
    from .pose_temporal import viterbi_decode

    t_all = time.time()
    runtime = {}
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video))[0]
    log(notice_text())
    info = video_info(video)
    frame_size = (info["width"], info["height"])
    start = round(start_s * info["fps"])
    end = None if duration_s is None else start + round(duration_s * info["fps"])
    indices, eff_fps = resample_indices(info["frames"], info["fps"], target_fps,
                                        start, end)
    times = (indices - start) / info["fps"]
    duration = (indices[-1] - start + 1) / info["fps"]
    frozen = load_frozen_config()
    if pose_checkpoint:
        frozen["pose_checkpoint"] = os.path.abspath(pose_checkpoint)
    if crop_checkpoint:
        frozen["crop_checkpoint"] = os.path.abspath(crop_checkpoint)
    trans = load_transitions(transitions)
    log(f"{video}: {info['frames']} frames at {info['fps']:.3f} fps, "
        f"{info['width']}x{info['height']}; {len(indices)} frames kept "
        f"(effective {eff_fps:.2f} fps)")

    t = time.time()
    log("stage 1/5: person tracking")
    frames_tracks = _cached_tracks(
        os.path.join(out_dir, f"{stem}_tracks.npz"), video, indices, detector,
        det_imgsz, device, log)
    runtime["tracking_s"] = round(time.time() - t, 1)

    t = time.time()
    seed_frame = int(np.searchsorted(times, seed_time_s)) if seeds else 0
    selector = AthleteSelector(frame_size, eff_fps, polygon=polygon,
                               seeds=seeds, seed_frame=seed_frame)
    sel = selector.run(frames_tracks)
    runtime["selection_s"] = round(time.time() - t, 2)
    log(f"stage 2/5: athletes {sel.initial_ids} ({sel.method}); "
        f"adopted {len(sel.adopted)}, dropped {len(sel.dropped)}, "
        f"lost frames {sel.lost_frames}")

    t = time.time()
    log("stage 3/5: pose on the athlete region")
    chosen, raw_pose_counts = estimate_poses(
        video, indices, sel, frame_size, pose_model, imgsz=pose_imgsz,
        device=device, log=log)
    poses, present, entangled, ambiguous = assign_identities(chosen, seeds=seeds)
    runtime["pose_s"] = round(time.time() - t, 1)

    t = time.time()
    log("stage 4/5: frozen classifier (TCN + crop, log-linear, HMM-Viterbi)")
    frames_p, p_pose, seg = classify_poses(poses, present,
                                           frozen["pose_checkpoint"], device)
    p_crop = crop_probabilities(video, indices, frames_p, poses, present,
                                frozen["crop_checkpoint"], device, log=log)
    labels = np.full(len(indices), -1, dtype=np.int64)
    conf = np.zeros(len(indices), dtype=np.float64)
    fused = np.zeros((0, NUM_CLASSES))
    if len(frames_p):
        fused = fuse([p_pose, p_crop], frozen["weights"], frozen["fusion"])
        decoded = viterbi_decode(fused, seg, trans)
        labels[frames_p] = decoded
        conf[frames_p] = fused[np.arange(len(decoded)), decoded]
    runtime["classifier_s"] = round(time.time() - t, 1)

    frame_dt = 1.0 / eff_fps
    result = {
        "notice": DOMAIN_NOTICE,
        "input": {"video": os.path.abspath(video), **info,
                  "start_s": round(start_s, 3), "duration_s": round(duration, 3)},
        "pipeline": {
            "frozen_spec": "phase2/final-pipeline.md",
            "pose_member": os.path.relpath(frozen["pose_checkpoint"], PHASE2_DIR),
            "crop_member": os.path.relpath(frozen["crop_checkpoint"], PHASE2_DIR),
            "fusion": frozen["fusion"], "weights": frozen["weights"],
            "smoothing": "hmm_viterbi", "max_gap_frames": MAX_GAP,
            "transitions": os.path.relpath(transitions, PHASE2_DIR)
            if os.path.isabs(transitions) else transitions,
            "training_fps_assumed": TRAINING_FPS, "effective_fps": eff_fps,
            "detector": detector, "pose_model": pose_model,
            "identity": "A = pose1 = the dataset's athlete 1, B = pose2 = "
                        "athlete 2; A is the athlete nearest seed 1, else the "
                        "left-most at the first frame with two skeletons",
        },
        "timeline_per_second": timeline(times, labels, conf, duration),
        "segments": segments_from_labels(times, labels, frame_dt),
        "time_in_position": time_in_position(labels, frame_dt),
    }
    agree = None
    if len(frames_p):
        agree = float((p_pose.argmax(1) == p_crop.argmax(1)).mean())
        fam_pose = np.array([position_family(CLASSES[i]) for i in p_pose.argmax(1)])
        fam_crop = np.array([position_family(CLASSES[i]) for i in p_crop.argmax(1)])
        fam_agree = float((fam_pose == fam_crop).mean())
    n = len(indices)
    n_sk = present.sum(axis=1)
    motion = motion_check(poses, present)
    result["diagnostics"] = {
        "frames": n,
        "selection": {
            "method": sel.method, "initial_track_ids": sel.initial_ids,
            "adopted": [list(map(int, a)) for a in sel.adopted],
            "dropped": [list(map(int, d)) for d in sel.dropped],
            "frames_with_region": int(sum(r is not None for r in sel.roi)),
            "frames_region_held": sel.held_frames,
            "frames_lost": sel.lost_frames,
            "top_track_scores": dict(sorted(sel.scores.items(),
                                            key=lambda kv: -kv[1])[:8]),
        },
        "pose": {
            "frames_0_skeletons": int((n_sk == 0).sum()),
            "frames_1_skeleton": int((n_sk == 1).sum()),
            "frames_2_skeletons": int((n_sk == 2).sum()),
            "mean_raw_pose_detections_in_crop": round(float(raw_pose_counts.mean()), 2),
            "mean_keypoint_conf_present": round(float(
                poses[present][..., 2].mean()) if present.any() else 0.0, 3),
            "entangled_frames": int(entangled.sum()),
            "ambiguous_identity_frames": int(ambiguous.sum()),
        },
        "fps_motion_check": {
            "clip_median_lag1": None if motion is None else round(motion, 4),
            "train_median_lag1": TRAIN_MOTION_LAG1,
            "ratio": None if motion is None else round(motion / TRAIN_MOTION_LAG1, 2),
            "note": "dataset poses are curated; estimator jitter alone "
                    "raises the clip value, so a ratio somewhat above 1 is "
                    "expected even at the right fps",
        },
        "members": {
            "frames_classified": len(frames_p),
            "segments": int(seg.max() + 1) if len(seg) else 0,
            "pose_crop_argmax_agreement": None if agree is None else round(agree, 3),
            "pose_crop_family_agreement": None if agree is None else round(fam_agree, 3),
            "pose_member_top_classes": _top_counts(p_pose),
            "crop_member_top_classes": _top_counts(p_crop),
            "fused_raw_top_classes": _top_counts(fused),
            "mean_fused_conf_decoded": round(float(conf[labels >= 0].mean()), 3)
            if (labels >= 0).any() else None,
        },
        "runtime_s": runtime,
    }
    json_path = os.path.join(out_dir, f"{stem}_positions.json")
    if render:
        t = time.time()
        log("stage 5/5: rendering")
        vid = render_video(video, indices, eff_fps,
                           os.path.join(out_dir, f"{stem}_annotated.mp4"), sel,
                           poses, present, labels, conf, entangled, frame_size,
                           log=log)
        runtime["render_s"] = round(time.time() - t, 1)
        result["outputs"] = {"video": vid}
    runtime["total_s"] = round(time.time() - t_all, 1)
    result.setdefault("outputs", {})["json"] = json_path
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    np.savez_compressed(
        os.path.join(out_dir, f"{stem}_frames.npz"), source_index=indices,
        times=times, labels=labels, conf=conf, poses=poses, present=present,
        entangled=entangled, ambiguous=ambiguous, frames_classified=frames_p,
        p_pose=p_pose, p_crop=p_crop, fused=fused)
    return result


def _cached_tracks(path, video, indices, detector, imgsz, device, log):
    """Tracks from ``path`` when it was made with the same video, frames,
    detector and size; otherwise track and save them there."""
    key = json.dumps([os.path.abspath(video), os.path.getsize(video),
                      os.path.basename(detector), imgsz, DET_CONF,
                      len(indices), int(indices[0]), int(indices[-1])])
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                log(f"  reusing tracks from {path}")
                rows = z["rows"]
                return [rows[rows[:, 0] == i, 1:] for i in range(len(indices))]
    tracks = track_people(video, indices, detector, imgsz=imgsz, device=device,
                          log=log)
    rows = np.concatenate([np.c_[np.full(len(r), i), r] for i, r in enumerate(tracks)
                           if len(r)] or [np.zeros((0, 7))])
    np.savez_compressed(path, key=np.array(key), rows=rows)
    return tracks


def _top_counts(probs, k: int = 5) -> dict:
    if len(probs) == 0:
        return {}
    vals, counts = np.unique(np.asarray(probs).argmax(1), return_counts=True)
    order = np.argsort(-counts)[:k]
    return {CLASSES[int(vals[i])]: round(float(counts[i]) / len(probs), 3)
            for i in order}


def _default_weights(name: str) -> str:
    """The repo's copy of an Ultralytics weight file if present, else the
    bare name (Ultralytics downloads it)."""
    local = os.path.join(REPO_DIR, name)
    return local if os.path.exists(local) else name


def _point(s: str):
    x, y = s.split(",")
    return float(x), float(y)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Frozen Roll Replay pipeline on a video. " + notice_text())
    parser.add_argument("video")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-fps", type=float, default=TRAINING_FPS,
                        help="resample to this rate (training assumption: 30)")
    parser.add_argument("--start", type=float, default=0.0, help="seconds")
    parser.add_argument("--duration", type=float, default=None, help="seconds")
    parser.add_argument("--seed", type=_point, action="append", default=None,
                        metavar="X,Y", help="pixel point on athlete 1, then "
                        "athlete 2 (give twice); overrides automatic selection")
    parser.add_argument("--seed-time", type=float, default=0.0,
                        help="clip time (s, from --start) the seeds refer to")
    parser.add_argument("--mat-polygon", type=str, default=None,
                        help="x1,y1;x2,y2;... pixel polygon of the mat: people "
                        "whose feet are outside are ignored")
    parser.add_argument("--detector", default=_default_weights("yolo11s.pt"))
    parser.add_argument("--pose-model", default=_default_weights("yolo11s-pose.pt"))
    parser.add_argument("--pose-checkpoint", default=None,
                        help="override the frozen config's pose member path")
    parser.add_argument("--crop-checkpoint", default=None,
                        help="override the frozen config's crop member path")
    parser.add_argument("--det-imgsz", type=int, default=640)
    parser.add_argument("--pose-imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--transitions", default=TRANSITIONS_PATH)
    args = parser.parse_args(argv)
    if args.seed is not None and len(args.seed) != 2:
        parser.error("--seed must be given exactly twice (athlete 1, athlete 2)")
    polygon = ([_point(p) for p in args.mat_polygon.split(";")]
               if args.mat_polygon else None)
    result = run_clip(args.video, args.out_dir, args.target_fps, args.start,
                      args.duration, args.seed, args.seed_time, polygon,
                      args.detector, args.pose_model, args.det_imgsz,
                      args.pose_imgsz, args.device, not args.no_video,
                      args.transitions, args.pose_checkpoint,
                      args.crop_checkpoint)
    print(json.dumps({"time_in_position": result["time_in_position"],
                      "runtime_s": result["diagnostics"]["runtime_s"]}, indent=2))
    print(notice_text())


if __name__ == "__main__":
    main()
