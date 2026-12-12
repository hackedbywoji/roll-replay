"""Tests for fused-probability smoothing (v4 step 5)."""

import json
import os

import numpy as np
import pytest
from phase2.data import (
    CLASS_TO_IDX,
    NUM_CLASSES,
    load_annotations,
    load_split,
    split_entries,
)
from phase2.ensemble import fuse
from phase2.fused_smoothing import (
    load_annotation_meta,
    load_member_probs,
    postprocess,
    run,
    train_transitions,
)
from phase2.pose_temporal import (
    PoseSequences,
    segment_ids,
    sequence_order,
    smooth_probabilities,
    viterbi_decode,
)

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "fixtures", "annotations_sample.json")
SPLIT = os.path.join(HERE, "..", "configs", "split.yaml")


def _onehotish(labels, rng, noise=0.3):
    p = rng.random((len(labels), NUM_CLASSES)) * noise
    p[np.arange(len(labels)), labels] += 1.0
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def test_segment_ids_streams_and_gaps():
    names = ["0100001", "0100002", "0100009", "0400001", "0400002"]
    frames = [1, 2, 9, 1, 2]
    assert segment_ids(names, frames, max_gap=5).tolist() == [0, 0, 1, 2, 2]
    assert segment_ids(names, frames, max_gap=10).tolist() == [0, 0, 0, 1, 1]


def test_sequence_order_sorts_by_stream_then_frame():
    names = ["0400002", "0100009", "0400001", "0100001"]
    frames = [2, 9, 1, 1]
    assert sequence_order(names, frames).tolist() == [3, 1, 2, 0]


def test_segments_match_pose_sequences():
    entries = load_annotations(SAMPLE)
    seqs = PoseSequences(entries, max_gap=5)
    names = [e["image"] for e in entries]
    frames = [e["frame"] for e in entries]
    order = sequence_order(names, frames)
    assert [names[i] for i in order] == seqs.names
    seg = segment_ids(seqs.names, seqs.frames, 5)
    assert np.array_equal(seg, seqs.segment)


def test_load_annotation_meta_drops_poses():
    meta = load_annotation_meta(SAMPLE)
    full = load_annotations(SAMPLE)
    assert len(meta) == len(full)
    assert all(set(m) == {"image", "frame", "position"} for m in meta)
    assert [m["image"] for m in meta] == [e["image"] for e in full]


def test_postprocess_input_order_and_variants():
    rng = np.random.default_rng(0)
    names = [f"01{i:05d}" for i in range(20)] + [f"04{i:05d}" for i in range(20)]
    frames = list(range(20)) * 2
    labels = np.array([0] * 10 + [1] * 10 + [2] * 20)
    probs = _onehotish(labels, rng)
    trans = np.full((NUM_CLASSES, NUM_CLASSES), 0.01) + np.eye(NUM_CLASSES)
    trans /= trans.sum(1, keepdims=True)
    ref = postprocess(probs, names, frames, trans, (5,))
    assert set(ref) == {"raw", "moving_average_5", "hmm_viterbi"}

    perm = rng.permutation(len(names))
    shuf = postprocess(probs[perm], [names[i] for i in perm],
                       [frames[i] for i in perm], trans, (5,))
    for k in ref:
        assert np.array_equal(shuf[k], ref[k][perm])

    seg = segment_ids(names, frames)
    assert np.array_equal(ref["hmm_viterbi"], viterbi_decode(probs, seg, trans))
    assert np.array_equal(ref["moving_average_5"],
                          smooth_probabilities(probs, seg, 5).argmax(1))

    only = postprocess(probs, names, frames, trans, (5,), variants=["raw"])
    assert list(only) == ["raw"]
    with pytest.raises(ValueError):
        postprocess(probs, names, frames, None, (), variants=["hmm_viterbi"])


def test_hmm_removes_single_frame_flicker():
    names = [f"01{i:05d}" for i in range(9)]
    frames = list(range(9))
    probs = np.full((9, NUM_CLASSES), 0.01)
    probs[:, 3] = 0.6
    probs[4, 3], probs[4, 7] = 0.3, 0.5  # one-frame flicker to class 7
    probs /= probs.sum(1, keepdims=True)
    trans = np.full((NUM_CLASSES, NUM_CLASSES), 0.001) + np.eye(NUM_CLASSES)
    trans /= trans.sum(1, keepdims=True)
    out = postprocess(probs, names, frames, trans, ())
    assert out["raw"][4] == 7
    assert (out["hmm_viterbi"] == 3).all()


def test_train_transitions_uses_train_only():
    meta = load_annotation_meta(SAMPLE)
    s2s = load_split(SPLIT)
    trans = train_transitions(meta, s2s)
    assert trans.shape == (NUM_CLASSES, NUM_CLASSES)
    assert np.allclose(trans.sum(1), 1.0)
    # changing a validation label must not move the train-only matrix
    val_i = next(i for i, e in enumerate(meta) if s2s[e["image"][:2]] == "validation")
    meta[val_i] = {**meta[val_i], "position": "back1"}
    assert np.array_equal(train_transitions(meta, s2s), trans)


def _write_member_npz(path, entries, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array([CLASS_TO_IDX[e["position"]] for e in entries])
    m0, m1 = _onehotish(labels, rng, 1.5), _onehotish(labels, rng, 3.0)
    np.savez_compressed(path, names=np.array([e["image"] for e in entries]),
                        labels=labels, member0=m0, member1=m1)
    return labels, [m0, m1]


def test_run_validation_reports_all_and_reproduces_raw_fusion(tmp_path):
    entries = split_entries(load_annotations(SAMPLE), load_split(SPLIT))["validation"]
    npz = tmp_path / "validation_member_probs.npz"
    labels, members = _write_member_npz(npz, entries)
    names, lab, mem = load_member_probs(str(npz))
    assert np.array_equal(lab, labels) and len(mem) == 2

    out = tmp_path / "out"
    s = run(str(npz), SAMPLE, SPLIT, "validation", [0.75, 0.25],
            smooth_windows=(9, 15), out_dir=str(out))
    assert set(s["variants"]) == {"raw", "moving_average_9",
                                  "moving_average_15", "hmm_viterbi"}
    raw = fuse(members, [0.75, 0.25], "log_linear").argmax(1)
    assert s["variants"]["raw"]["accuracy"] == round(float((raw == labels).mean()), 4)
    saved = json.loads((out / "validation_smoothed_metrics.json").read_text())
    assert saved["final"] == "hmm_viterbi"
    with np.load(out / "validation_final_predictions.npz") as z:
        assert z["preds"].shape == (len(entries),)
        assert [str(n) for n in z["names"]] == names


def test_run_test_split_computes_only_frozen_variant(tmp_path):
    entries = split_entries(load_annotations(SAMPLE), load_split(SPLIT))["test"]
    npz = tmp_path / "test_member_probs.npz"
    _write_member_npz(npz, entries)
    s = run(str(npz), SAMPLE, SPLIT, "test", [0.75, 0.25], final="raw")
    assert list(s["variants"]) == ["raw"]
    s = run(str(npz), SAMPLE, SPLIT, "test", [0.75, 0.25], final="hmm_viterbi")
    assert list(s["variants"]) == ["hmm_viterbi"]


def test_run_rejects_wrong_split_and_bad_weights(tmp_path):
    entries = split_entries(load_annotations(SAMPLE), load_split(SPLIT))["validation"]
    npz = tmp_path / "v.npz"
    _write_member_npz(npz, entries)
    with pytest.raises(ValueError, match="streams not in"):
        run(str(npz), SAMPLE, SPLIT, "test", [0.75, 0.25])
    with pytest.raises(ValueError, match="weights"):
        run(str(npz), SAMPLE, SPLIT, "validation", [1.0])
