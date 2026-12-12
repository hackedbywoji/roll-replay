"""Tests for the clip inference module: synthetic data only (no footage,
no ultralytics, no OpenCV)."""

import json

import numpy as np
import pytest
from phase2.clip_inference import (
    AthleteSelector,
    assign_identities,
    athlete_scores,
    export_transitions,
    initial_athletes,
    load_frozen_config,
    pick_skeletons,
    pose_entries,
    position_family,
    resample_indices,
    segments_from_labels,
    time_in_position,
    timeline,
    track_stats,
)
from phase2.data import CLASS_TO_IDX, CLASSES, NUM_CLASSES
from phase2.fused_smoothing import train_transitions
from phase2.pose_temporal import PoseSequences

SIZE = (1280, 626)


# --------------------------------------------------------------- resampling

def test_resample_same_rate_keeps_every_frame():
    idx, fps = resample_indices(100, 30.0, 30.0)
    assert fps == 30.0
    np.testing.assert_array_equal(idx, np.arange(100))


def test_resample_60_to_30_takes_every_other_frame():
    idx, fps = resample_indices(120, 60.0, 30.0)
    assert fps == 30.0
    np.testing.assert_array_equal(idx, np.arange(0, 120, 2))


def test_resample_ntsc_to_30_keeps_all_and_never_upsamples():
    idx, fps = resample_indices(300, 29.97, 30.0)
    assert len(idx) == 300 and fps == pytest.approx(29.97)
    idx, fps = resample_indices(100, 15.0, 30.0)
    assert len(idx) == 100 and fps == 15.0


def test_resample_25_to_15_spacing_and_range():
    idx, fps = resample_indices(250, 25.0, 15.0, start_frame=50, end_frame=200)
    assert fps == 15.0
    assert idx[0] == 50 and idx[-1] < 200
    assert np.all(np.diff(idx) >= 1) and np.all(np.diff(idx) <= 2)
    # ~15 frames per second of source time
    assert abs(len(idx) - 150 / 25 * 15) <= 1


def test_resample_rejects_empty_range():
    with pytest.raises(ValueError):
        resample_indices(10, 30.0, 30.0, start_frame=10)


# --------------------------------------------------------- athlete selection

def _rows(*boxes):
    """rows (N, 6) from (id, x1, y1, x2, y2) tuples, conf 0.9."""
    return np.array([[*b, 0.9] for b in boxes], dtype=np.float64).reshape(-1, 6)


def _scene(n=60, referee_walks=True):
    """Referee (id 1): tall, upright, beside the pair. Athletes: one merged,
    wide, grounded box (id 2). A spectator (id 3): small, upright, far."""
    frames = []
    for f in range(n):
        rx = 300 + (5 * f if referee_walks else 0)
        frames.append(_rows(
            (1, rx, 150, rx + 80, 400),            # referee: h/w ~3
            (2, 600, 300, 820, 420),               # merged pair: h/w ~0.55
            (3, 50, 100, 80, 160),                 # spectator
        ))
    return frames


def test_track_stats_upright_and_contact():
    stats = track_stats(_scene(), SIZE)
    assert stats[1].upright == 1.0 and stats[2].upright == 0.0
    assert stats[2].presence == 1.0
    assert 0.0 <= stats[2].contact <= 1.0


def test_scores_prefer_grounded_pair_over_referee_and_crowd():
    stats = track_stats(_scene(), SIZE)
    scores = athlete_scores(stats)
    assert scores[2] > scores[1] > 0
    assert scores[2] > scores[3]
    assert initial_athletes(stats, _scene()) == [2]


def test_polygon_excludes_people_off_the_mat():
    poly = [(0, 250), (1280, 250), (1280, 626), (0, 626)]
    stats = track_stats(_scene(), SIZE, polygon=poly)
    assert stats[3].in_region == 0.0
    assert athlete_scores(stats)[3] == 0.0


def test_selector_follows_pair_and_rejects_referee():
    sel = AthleteSelector(SIZE, fps=10.0).run(_scene())
    assert sel.method == "auto" and sel.initial_ids == [2]
    assert all(ids == [2] for ids in sel.athlete_ids)
    assert all(1 not in ids for ids in sel.athlete_ids)
    roi = sel.roi[10]
    np.testing.assert_allclose(roi, [600, 300, 820, 420])
    assert any(t == 1 for t, _ in sel.rejected_boxes[10])


def test_selector_adopts_athlete_splitting_off_but_not_referee():
    frames = _scene(n=40, referee_walks=False)
    # from frame 20 one athlete stands up: new id 8 touching the pair box,
    # the pair box shrinks to the athlete still on the ground
    for f in range(20, 40):
        frames[f] = _rows((1, 300, 150, 380, 400), (2, 600, 330, 720, 420),
                          (8, 722, 160, 800, 420), (3, 50, 100, 80, 160))
    sel = AthleteSelector(SIZE, fps=10.0).run(frames)
    assert (20, 8) in sel.adopted
    assert sel.athlete_ids[30] == [2, 8]
    assert all(1 not in ids for ids in sel.athlete_ids)


def test_selector_holds_region_then_loses_it():
    frames = _scene(n=40, referee_walks=False)
    for f in range(10, 40):   # pair undetected from frame 10
        frames[f] = _rows((1, 300, 150, 380, 400))
    sel = AthleteSelector(SIZE, fps=10.0, hold_s=1.0).run(frames)
    assert sel.roi[12] is not None and sel.held[12]   # held
    assert sel.roi[25] is None              # lost after 1 s
    assert sel.held_frames == 10
    assert all(1 not in ids for ids in sel.athlete_ids)   # never re-acquired


def test_selector_seeds_override_auto_pick():
    frames = [_rows((1, 100, 300, 300, 420), (2, 600, 300, 820, 420))
              for _ in range(10)]
    # both tracks look alike; the clicks decide
    sel = AthleteSelector(SIZE, fps=10.0, seeds=[(150, 350), (250, 350)],
                          seed_frame=5).run(frames)
    assert sel.method == "seed" and sel.initial_ids == [1]
    assert all(ids == [1] for ids in sel.athlete_ids)   # backwards too


def test_selector_seed_on_nothing_falls_back_to_auto():
    sel = AthleteSelector(SIZE, fps=10.0, seeds=[(5, 5), (6, 6)]).run(_scene())
    assert sel.method.startswith("auto") and sel.initial_ids == [2]


# --------------------------------------------------------------- pose match

def _cand(box, conf=0.9, offset=0.0):
    kp = np.zeros((17, 3), dtype=np.float32)
    x1, y1, x2, y2 = box
    kp[:, 0] = np.linspace(x1, x2, 17) + offset
    kp[:, 1] = np.linspace(y1, y2, 17)
    kp[:, 2] = 0.9
    return {"box": np.array(box, dtype=np.float64), "conf": conf, "kpts": kp}


def test_pick_skeletons_inside_region_and_vetoes_referee():
    roi = np.array([600, 300, 820, 420])
    a, b = _cand((600, 300, 720, 420)), _cand((700, 320, 820, 420), conf=0.8)
    ref = _cand((560, 150, 640, 400), conf=0.95)   # referee overlapping crop
    far = _cand((100, 100, 150, 200))
    rejected = [(1, np.array([560, 150, 640, 400]))]
    got = pick_skeletons([ref, a, far, b], roi, rejected)
    assert len(got) == 2 and got[0] is a and got[1] is b
    assert pick_skeletons([a], None, []) == []


def test_pick_skeletons_rejects_spectator_behind_the_pair():
    roi = np.array([600, 280, 820, 420])
    athlete = _cand((600, 300, 820, 420), conf=0.7)
    spectator = _cand((640, 200, 700, 330), conf=0.95)  # feet above mid-region
    tiny = _cand((700, 380, 720, 420), conf=0.95)       # 2% of the region
    assert pick_skeletons([spectator, tiny, athlete], roi, []) == [athlete]


def test_pick_skeletons_keeps_at_most_two():
    roi = np.array([0, 0, 400, 200])
    cands = [_cand((i * 100, 0, i * 100 + 90, 200), conf=0.5 + i / 10)
             for i in range(4)]
    got = pick_skeletons(cands, roi, [])
    assert [c["conf"] for c in got] == [0.8, 0.7]


def test_identities_stable_when_detection_order_flips():
    left, right = (100, 100, 200, 300), (400, 100, 500, 300)
    per_frame = []
    for t in range(10):
        a, b = _cand(left, offset=t), _cand(right, offset=t)
        per_frame.append([a, b] if t % 2 == 0 else [b, a])
    poses, present, entangled, _ = assign_identities(per_frame)
    assert present.all()
    assert np.all(poses[:, 0, 0, 0] < 300)      # A stays the left athlete
    assert np.all(poses[:, 1, 0, 0] > 300)
    assert not entangled.any()


def test_identities_seed_decides_who_is_A():
    left, right = _cand((100, 100, 200, 300)), _cand((400, 100, 500, 300))
    poses, _, _, _ = assign_identities([[left, right]], seeds=[(450, 200), (150, 200)])
    assert poses[0, 0, 0, 0] >= 400


def test_identities_single_skeleton_goes_to_nearest_and_missing_is_zero():
    left, right = (100, 100, 200, 300), (400, 100, 500, 300)
    per_frame = [[_cand(left), _cand(right)], [_cand(right)], [], [_cand(left)]]
    poses, present, _, _ = assign_identities(per_frame)
    assert present[1].tolist() == [False, True]
    assert present[2].tolist() == [False, False]
    assert np.all(poses[2] == 0) and np.all(poses[1, 0] == 0)
    assert present[3].tolist() == [True, False]


def test_identities_reinitialise_after_long_gap():
    left, right = (100, 100, 200, 300), (400, 100, 500, 300)
    per_frame = ([[_cand(left), _cand(right)]] + [[]] * 40
                 + [[_cand(right), _cand(left)]])
    poses, present, _, ambiguous = assign_identities(per_frame, memory=30)
    assert present[-1].all()
    assert poses[-1, 0, 0, 0] < 300     # left-most is A again
    assert ambiguous[-1]


def test_identities_flags_entangled_overlap():
    a, b = _cand((100, 100, 300, 300)), _cand((120, 110, 310, 310))
    _, _, entangled, _ = assign_identities([[a, b]])
    assert entangled[0]


def test_pose_entries_follow_training_missing_pose_convention():
    poses = np.zeros((8, 2, 17, 3), dtype=np.float32)
    present = np.zeros((8, 2), dtype=bool)
    rng = np.random.default_rng(0)
    for t in range(8):
        if t == 3:
            continue                       # no skeleton: frame absent
        poses[t, 0] = np.c_[rng.uniform(0, 500, (17, 2)), np.full(17, 0.9)]
        present[t, 0] = True
        if t % 2 == 0:
            poses[t, 1] = np.c_[rng.uniform(0, 500, (17, 2)), np.full(17, 0.9)]
            present[t, 1] = True
    entries = pose_entries(poses, present)
    assert [e["frame"] for e in entries] == [0, 1, 2, 4, 5, 6, 7]
    assert "pose2" not in entries[1]            # absent key, as in the dataset
    seqs = PoseSequences(entries, max_gap=5)
    assert seqs.present[1].tolist() == [True, False]
    assert np.all(seqs.poses[1, 1] == 0)        # zeros for the missing athlete
    assert seqs.segment.max() == 0              # gap of 1 frame: one segment
    entries_gap = pose_entries(
        np.concatenate([poses, np.zeros((6, 2, 17, 3), np.float32), poses]),
        np.concatenate([present, np.zeros((6, 2), bool), present]))
    assert PoseSequences(entries_gap, max_gap=5).segment.max() == 1


# ----------------------------------------------------------------- timeline

def test_position_family():
    assert position_family("mount1") == "mount"
    assert position_family("5050_guard") == "5050_guard"
    assert position_family("standing") == "standing"


def test_timeline_majority_confidence_and_coverage():
    fps = 10.0
    times = np.arange(30) / fps
    m1, m2 = CLASS_TO_IDX["mount1"], CLASS_TO_IDX["standing"]
    labels = np.array([m1] * 7 + [m2] * 3 + [m2] * 10 + [-1] * 8 + [m1] * 2)
    conf = np.array([0.8] * 7 + [0.5] * 3 + [0.6] * 10 + [0.0] * 8 + [0.9] * 2)
    tl = timeline(times, labels, conf, duration=3.0)
    assert [r["class"] for r in tl] == ["mount1", "standing", None]
    assert tl[0]["confidence"] == pytest.approx(0.8)
    assert tl[0]["family"] == "mount"
    assert tl[2]["coverage"] == pytest.approx(0.2)


def test_segments_and_time_in_position():
    dt = 0.1
    times = np.arange(6) * dt
    s, m = CLASS_TO_IDX["standing"], CLASS_TO_IDX["mount2"]
    labels = np.array([s, s, -1, m, m, m])
    segs = segments_from_labels(times, labels, dt)
    assert [g["class"] for g in segs] == ["standing", None, "mount2"]
    assert segs[2]["start"] == pytest.approx(0.3) and segs[2]["end"] == pytest.approx(0.6)
    tip = time_in_position(labels, dt)
    assert tip["by_class_s"] == {"mount2": 0.3, "standing": 0.2}
    assert tip["by_family_s"]["mount"] == 0.3
    assert tip["no_prediction_s"] == 0.1


# ----------------------------------------------------- frozen pipeline glue

def test_frozen_config_is_the_frozen_spec():
    cfg = load_frozen_config()
    assert cfg["fusion"] == "log_linear"
    assert cfg["weights"] == [0.75, 0.25]
    assert cfg["pose_checkpoint"].endswith("runs/pose_temporal/best.pt")
    assert cfg["crop_checkpoint"].endswith(
        "runs/crop_efficientnet_b0/checkpoints/best.pt")


def test_export_transitions_matches_fused_smoothing_and_ignores_non_train(tmp_path):
    split = tmp_path / "split.yaml"
    split.write_text('train: ["00"]\nvalidation: ["01"]\ntest: ["02"]\n')
    entries = []
    seq = ["standing"] * 4 + ["takedown1"] * 2 + ["mount1"] * 3
    for i, pos in enumerate(seq):
        entries.append({"image": f"00{i:05d}", "frame": i, "position": pos,
                         "pose1": [0.0] * 51})
    # validation/test entries with labels that would change the matrix
    for i in range(20):
        entries.append({"image": f"02{i:05d}", "frame": i,
                        "position": "back1" if i % 2 else "turtle2"})
        entries.append({"image": f"01{i:05d}", "frame": i, "position": "back2"})
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(entries))
    out = tmp_path / "release" / "t.npy"
    got = export_transitions(str(ann), str(split), str(out))
    np.testing.assert_allclose(np.load(out), got)
    from phase2.data import load_split

    ref = train_transitions(entries, load_split(str(split)))
    np.testing.assert_allclose(got, ref)
    assert got.shape == (NUM_CLASSES, NUM_CLASSES)
    b1 = CLASSES.index("back1")
    assert np.allclose(got[b1], 1.0 / NUM_CLASSES)   # no back1 rows seen


def test_batched_crop_probabilities_match_infer_predict(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import torch
    from phase2.clip_inference import crop_probabilities, iter_frames
    from phase2.infer import predict
    from phase2.model import build_model
    from PIL import Image

    torch.manual_seed(0)
    model = build_model("resnet18", pretrained=False)
    ckpt = tmp_path / "crop.pt"
    torch.save({"model_state": model.state_dict(),
                "config": {"model": {"name": "resnet18", "num_classes": 18},
                           "data": {"image_size": 64, "crop": True,
                                    "crop_margin": 0.2}}}, ckpt)
    video = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(6):
        writer.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    writer.release()
    poses = np.zeros((6, 2, 17, 3), np.float32)
    poses[..., :2] = rng.uniform(20, 100, (6, 2, 17, 2))
    poses[..., 2] = 0.9
    present = np.ones((6, 2), bool)
    present[2, 1] = False
    indices = np.arange(6)
    frames = np.array([0, 2, 5])
    got = crop_probabilities(video, indices, frames, poses, present, str(ckpt),
                             batch_size=2, log=lambda *_: None)
    decoded = {pos: f for pos, _, f in iter_frames(video, indices)}
    for row, f in zip(got, frames):
        img = Image.fromarray(cv2.cvtColor(decoded[f], cv2.COLOR_BGR2RGB))
        p2 = poses[f, 1].tolist() if present[f, 1] else None
        _, ref = predict(img, str(ckpt), "cpu", pose1=poses[f, 0].tolist(), pose2=p2)
        np.testing.assert_allclose(row, ref, atol=1e-5)
