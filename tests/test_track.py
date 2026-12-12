"""Unit tests for the pure helpers of src/track.py (Phase 1).

No video, no YOLO: ultralytics is only imported inside main(). Run from
the repo root: .venv/bin/python -m pytest tests -q
"""

import os
import sys
from collections import deque

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import track


def test_feet_point_is_bottom_centre():
    assert track.feet_point(np.array([10.0, 20.0, 30.0, 80.0])) == (20.0, 80.0)


@pytest.mark.parametrize(
    "x, zone", [(0, "left"), (426, "left"), (427, "centre"), (853, "centre"),
                (854, "right"), (1279, "right")],
)
def test_zone_name_thirds(x, zone):
    assert track.zone_name(x, 1280) == zone


def test_smooth_uses_last_window():
    pts = deque([(0.0, 0.0)] * 3 + [(10.0, 20.0)] * track.SMOOTH_WINDOW)
    assert track.smooth(pts) == (10.0, 20.0)
    assert track.smooth(deque([(1.0, 3.0), (3.0, 5.0)])) == (2.0, 4.0)


def test_select_athletes_longest_tracks_labelled_by_first_seen():
    frames_seen = {7: 300, 3: 500, 9: 40, 12: 300}
    first_seen = {7: 50, 3: 10, 9: 0, 12: 60}
    athletes, labels, fragments = track.select_athletes(frames_seen, first_seen)
    assert athletes == [3, 7]  # 7 beats 12 on the tie: seen earlier
    assert labels == {3: "Fighter A", 7: "Fighter B"}
    assert fragments == [12, 9]


def test_select_athletes_label_order_follows_first_appearance():
    athletes, labels, _ = track.select_athletes({1: 10, 2: 99}, {1: 0, 2: 5})
    assert athletes == [2, 1]
    assert labels == {1: "Fighter A", 2: "Fighter B"}


def test_select_athletes_empty_and_single():
    assert track.select_athletes({}, {}) == ([], {}, [])
    athletes, labels, fragments = track.select_athletes({4: 3}, {4: 1})
    assert athletes == [4] and labels == {4: "Fighter A"} and fragments == []


@pytest.mark.parametrize(
    "fps, stride", [(29.97, 3), (30.0, 3), (25.0, 2), (60.0, 6), (59.94, 6),
                    (5.0, 1)],
)
def test_timeline_stride_keeps_10hz(fps, stride):
    # was a hard-coded every-3rd-frame: 10 Hz only for ~30 fps clips
    assert track.timeline_stride(fps) == stride
