#!/usr/bin/env python3
"""Roll Replay — track two grapplers in a video and draw their trails.

Two passes, because ByteTrack alone cannot promise stable identities when two
bodies are entangled:
  - Pass 1 runs detection + tracking and records every detection. The two
    track IDs seen in the most frames are the two athletes; short-lived IDs
    are fragments created when the tracker loses someone mid-entanglement.
  - Pass 2 re-reads the video and renders only those two athletes, with
    stable labels (Fighter A / Fighter B), smoothed trails and stats.

Pipeline (what each piece is for):
  - YOLO11 (Ultralytics) detects every person in each frame.
  - ByteTrack keeps each person's identity stable from frame to frame, so
    "Fighter A" does not suddenly become "Fighter B" mid-roll.
  - OpenCV draws boxes, trails and an on-screen HUD onto the output video.
  - The per-frame positions are saved as JSON, so any stat or chart can be
    rebuilt later without re-running detection.

Usage:
    python src/track.py --input footage/pexels_8611714.mp4 --output out/tracked.mp4
    python src/track.py --input footage/pexels_8611714.mp4 --output out/tracked.mp4 \\
        --stats out/stats.json --trail-map out/trail_map.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict, deque

import cv2
import numpy as np

# BGR colours for Fighter A and Fighter B.
PALETTE = [(255, 191, 0), (0, 140, 255)]  # azure blue, orange
OTHER_BOX = (160, 160, 160)  # grey: detections that are not the two athletes
TRAIL_LEN = 450  # frames of history kept per fighter (~15 s at 30 fps)
SMOOTH_WINDOW = 5  # frames averaged to steady the feet point
MIN_TRAIL_STEP_PX = 2.0  # ignore jitter smaller than this
TIMELINE_HZ = 10.0  # timeline samples per second of video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track two grapplers and draw their trails.")
    parser.add_argument("--input", required=True, help="Input video file.")
    parser.add_argument("--output", required=True, help="Annotated output video (mp4).")
    parser.add_argument("--stats", default=None, help="Where to write the stats JSON.")
    parser.add_argument("--trail-map", default=None, help="Where to write the trail-map PNG.")
    parser.add_argument("--model", default="yolo11s.pt", help="YOLO weights (default: yolo11s.pt).")
    parser.add_argument("--tracker", default="trackers/ultralytics_tracker.yaml",
                        help="Tracker config (default: trackers/ultralytics_tracker.yaml).")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--width", type=int, default=1280, help="Output video width.")
    return parser.parse_args()


def feet_point(box: np.ndarray) -> tuple[float, float]:
    """Bottom-centre of a bounding box: where the athlete stands on the mat."""
    x1, _y1, x2, y2 = box
    return (float((x1 + x2) / 2), float(y2))


def zone_name(x: float, width: int) -> str:
    """Which third of the frame the athlete is in."""
    if x < width / 3:
        return "left"
    if x < 2 * width / 3:
        return "centre"
    return "right"


def smooth(points: deque) -> tuple[float, float]:
    """Mean of the last few feet points: kills box wobble without lag."""
    recent = list(points)[-SMOOTH_WINDOW:]
    xs, ys = zip(*recent)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def timeline_stride(fps: float) -> int:
    """Frames between timeline samples so the timeline is ~TIMELINE_HZ
    whatever the clip's frame rate (3 at 29.97/30 fps, 6 at 60 fps)."""
    return max(1, round(fps / TIMELINE_HZ))


def select_athletes(
    frames_seen: dict[int, int], first_seen: dict[int, int]
) -> tuple[list[int], dict[int, str], list[int]]:
    """Pick the two athletes from pass-1 track statistics.

    The two track IDs seen in the most frames are the athletes (ties: the
    one seen first). Labels follow first appearance: the athlete seen
    first is Fighter A. Every other ID is a fragment or a bystander.
    Returns (athletes, {track_id: label}, fragments).
    """
    ranked = sorted(frames_seen, key=lambda tid: (-frames_seen[tid], first_seen[tid]))
    athletes = ranked[:2]
    labels = {tid: f"Fighter {chr(65 + i)}" for i, tid in
              enumerate(sorted(athletes, key=lambda tid: first_seen[tid]))}
    return athletes, labels, ranked[2:]


def main() -> None:
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if in_w <= 0 or in_h <= 0:
        cap.release()
        raise SystemExit(f"Could not read the frame size of {args.input}")
    out_h = int(args.width * in_h / in_w)

    # ---- Pass 1: detect + track, record everything -----------------------
    detections: list[dict[int, np.ndarray]] = []  # per frame: {track_id: box}
    frames_seen: dict[int, int] = defaultdict(int)
    first_seen: dict[int, int] = {}
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (args.width, out_h))
        result = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            classes=[0],  # person only
            conf=args.conf,
            imgsz=args.imgsz,
            verbose=False,
        )[0]
        per_frame: dict[int, np.ndarray] = {}
        if result.boxes is not None and result.boxes.id is not None:
            ids = result.boxes.id.cpu().numpy().astype(int)
            boxes = result.boxes.xyxy.cpu().numpy()
            for track_id, box in zip(ids, boxes):
                per_frame[track_id] = box
                frames_seen[track_id] += 1
                first_seen.setdefault(track_id, frame_idx)
        detections.append(per_frame)
        frame_idx += 1
    cap.release()
    total_frames = frame_idx

    # The two athletes are the two track IDs seen in the most frames.
    athletes, labels, fragments = select_athletes(frames_seen, first_seen)

    # ---- Pass 2: render only the two athletes ----------------------------
    cap = cv2.VideoCapture(args.input)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (args.width, out_h),
    )
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Could not open the output video for writing: {args.output}")

    raw_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    trails: dict[int, list] = defaultdict(list)
    last_point: dict[int, tuple[float, float]] = {}
    distance_px: dict[int, float] = defaultdict(float)
    seen_so_far: dict[int, int] = defaultdict(int)
    zone_frames: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    timeline: list[dict] = []
    stride = timeline_stride(fps)

    for frame_idx, per_frame in enumerate(detections):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (args.width, out_h))
        visible: dict[int, tuple[float, float]] = {}

        for track_id, box in per_frame.items():
            point = feet_point(box)
            raw_history[track_id].append(point)
            if track_id not in athletes:
                # A fragment or a third person: plain box, no label, no trail.
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), OTHER_BOX, 1)
                continue
            smoothed = smooth(raw_history[track_id])
            visible[track_id] = smoothed
            seen_so_far[track_id] += 1
            zone_frames[track_id][zone_name(smoothed[0], args.width)] += 1
            if track_id in last_point:
                distance_px[track_id] += math.dist(last_point[track_id], smoothed)
            if not trails[track_id] or math.dist(trails[track_id][-1], smoothed) > MIN_TRAIL_STEP_PX:
                trails[track_id].append(smoothed)
            last_point[track_id] = smoothed

            colour = PALETTE[list(labels).index(track_id) % len(PALETTE)]
            pts = np.array(trails[track_id], dtype=np.int32)
            if len(pts) > 1:
                cv2.polylines(frame, [pts], False, colour, 3, cv2.LINE_AA)
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(
                frame,
                labels[track_id],
                (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colour,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(frame, (int(smoothed[0]), int(smoothed[1])), 5, colour, -1)

        # HUD panel: distance covered so far, per fighter (live counts).
        lines = [
            f"{labels[tid]}: {distance_px[tid]:.0f} px  |  {seen_so_far[tid] / fps:.1f} s"
            for tid in labels
        ]
        if lines:
            overlay = frame.copy()
            cv2.rectangle(overlay, (8, 8), (430, 8 + 28 * len(lines) + 10), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
            for i, line in enumerate(lines):
                cv2.putText(
                    frame, line, (16, 36 + 28 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
                )

        # Timeline sample (10 Hz) for charts and the LinkedIn post.
        if frame_idx % stride == 0:
            sample: dict = {"t": round(frame_idx / fps, 2)}
            for track_id, point in visible.items():
                sample[labels[track_id]] = [round(point[0], 1), round(point[1], 1)]
            if len(visible) == 2:
                (x1, y1), (x2, y2) = list(visible.values())
                sample["gap_px"] = round(math.dist((x1, y1), (x2, y2)), 1)
            timeline.append(sample)

        writer.write(frame)

    cap.release()
    writer.release()

    duration_s = total_frames / fps
    fighters = []
    for track_id, label in labels.items():
        seen = frames_seen[track_id]
        fighters.append(
            {
                "track_id": int(track_id),
                "label": label,
                "frames_visible": seen,
                "time_visible_s": round(seen / fps, 2),
                "distance_px": round(distance_px[track_id], 1),
                "avg_speed_px_s": round(distance_px[track_id] / max(seen / fps, 1e-6), 1),
                "zone_share": {
                    z: round(c / max(seen, 1), 3)
                    for z, c in zone_frames[track_id].items()
                },
            }
        )

    stats = {
        "input": os.path.basename(args.input),
        "frames": total_frames,
        "fps": round(fps, 2),
        "duration_s": round(duration_s, 2),
        "output_size": [args.width, out_h],
        "fighters": fighters,
        "fragments": len(fragments),
        "timeline": timeline,
    }
    if args.stats:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats)), exist_ok=True)
        with open(args.stats, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)

    if args.trail_map:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5.6))
        ax.set_xlim(0, args.width)
        ax.set_ylim(out_h, 0)
        ax.set_aspect("equal")
        ax.set_title("Trails on the mat")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        for track_id, label in labels.items():
            pts = np.array(trails[track_id])
            if len(pts) < 2:
                continue
            rgb = tuple(c / 255 for c in PALETTE[list(labels).index(track_id) % len(PALETTE)][::-1])
            ax.plot(pts[:, 0], pts[:, 1], color=rgb, linewidth=2, label=label)
            ax.scatter([pts[0, 0]], [pts[0, 1]], color=rgb, marker="o", s=60)
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], color=rgb, marker="X", s=80)
        ax.legend()
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.trail_map)), exist_ok=True)
        fig.savefig(args.trail_map, dpi=150)
        plt.close(fig)

    print(json.dumps({k: v for k, v in stats.items() if k != "timeline"}, indent=2))
    print(f"\nWrote {args.output} ({total_frames} frames, {duration_s:.1f} s)")


if __name__ == "__main__":
    main()
