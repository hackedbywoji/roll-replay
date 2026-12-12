"""Space demo (app/app.py): clip path wiring and honest output.

gradio is replaced by a stub and ``run_clip`` by a fake, so the test
needs no server, no network, no video and no weights.
"""

import importlib.util
import os
import sys
import types

import pytest

APP = os.path.join(os.path.dirname(__file__), "..", "app", "app.py")


def _load_app(monkeypatch):
    fake_gr = types.ModuleType("gradio")
    fake_gr.Error = type("Error", (Exception,), {})
    fake_gr.SelectData = object
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    spec = importlib.util.spec_from_file_location("bjj_app_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_result(json_path):
    return {
        "timeline_per_second": [
            {"t_start": 0.0, "t_end": 1.0, "class": "mount1", "family": "mount",
             "confidence": 0.71, "coverage": 1.0},
            {"t_start": 1.0, "t_end": 2.0, "class": None, "family": None,
             "confidence": None, "coverage": 0.0},
        ],
        "time_in_position": {"by_class_s": {"mount1": 1.0},
                             "by_family_s": {"mount": 1.0}, "no_prediction_s": 1.0},
        "diagnostics": {"frames": 60, "selection": {"method": "seed"},
                        "pose": {"frames_2_skeletons": 25, "entangled_frames": 3},
                        "runtime_s": {"total_s": 12.0}},
        "outputs": {"json": json_path, "video": "annotated.mp4"},
    }


def test_analyse_runs_clip_path_with_release_weights(monkeypatch, tmp_path):
    app = _load_app(monkeypatch)
    release = {"pose": "p.pt", "crop": "c.pt", "transitions": "t.npy"}
    monkeypatch.setattr(app, "get_release", lambda: release)
    calls = {}

    def fake_run_clip(video, out_dir, **kw):
        calls.update(kw, video=video)
        return _fake_result(str(tmp_path / "x.json"))

    monkeypatch.setattr(app, "run_clip", fake_run_clip)
    vid, rows, md, js = app.analyse("clip.mp4", [(10, 20), (30, 40)], 5)
    assert calls["pose_checkpoint"] == "p.pt" and calls["crop_checkpoint"] == "c.pt"
    assert calls["transitions"] == "t.npy"
    assert calls["seeds"] == [(10, 20), (30, 40)] and calls["start_s"] == 5.0
    assert calls["duration_s"] == app.MAX_SECONDS
    assert vid == "annotated.mp4" and js.endswith("x.json")
    assert rows == [["0-1 s", "mount1", "mount", "0.71"], ["1-2 s", "-", "-", ""]]
    assert "Out-of-domain" in md and "unvalidated" in md
    assert "CC BY-NC-SA" in md and "AGPL" in md


def test_analyse_needs_two_clicks_or_none(monkeypatch):
    app = _load_app(monkeypatch)
    monkeypatch.setattr(app, "get_release", dict)
    with pytest.raises(app.gr.Error):
        app.analyse("clip.mp4", [(1, 2)])
    with pytest.raises(app.gr.Error):
        app.analyse(None, [])


def test_release_resolved_from_local_folder(monkeypatch, tmp_path):
    app = _load_app(monkeypatch)
    rel = tmp_path / "release"
    rel.mkdir()
    for f in app.RELEASE_FILES.values():
        (rel / f).write_bytes(b"x")
    monkeypatch.setattr(app, "HERE", str(tmp_path))
    paths = app.resolve_release()
    assert paths["crop"] == str(rel / "crop_efficientnet_b0_weights.pt")
