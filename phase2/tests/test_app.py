"""Gradio demo (app/app.py): the outputs must be types gradio can render.

gradio itself is replaced by a stub, so the test needs no server, no
network and no weights; it only checks what ``classify`` returns.
"""

import importlib.util
import os
import sys
import types

from phase2.data import CLASSES
from PIL import Image

APP = os.path.join(os.path.dirname(__file__), "..", "app", "app.py")


class _Component:
    def __init__(self, *args, **kwargs):
        pass


def _load_app(monkeypatch):
    fake_gr = types.ModuleType("gradio")
    fake_gr.Image = fake_gr.Label = fake_gr.Interface = _Component
    fake_gr.Error = type("Error", (Exception,), {})
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    spec = importlib.util.spec_from_file_location("bjj_app_under_test", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_classify_returns_renderable_chart(monkeypatch):
    app = _load_app(monkeypatch)
    probs = [1.0 / len(CLASSES)] * len(CLASSES)
    monkeypatch.setattr(app, "get_checkpoint", lambda: "unused.pt")
    monkeypatch.setattr(
        app, "predict",
        lambda image, checkpoint, device, top_k: (
            [(CLASSES[0], 0.5), (CLASSES[1], 0.3), (CLASSES[2], 0.2)], probs
        ),
    )
    labels, chart = app.classify(Image.new("RGB", (32, 32)))
    assert labels == {CLASSES[0]: 0.5, CLASSES[1]: 0.3, CLASSES[2]: 0.2}
    # gr.Image accepts PIL images / arrays / paths; raw PNG bytes raise
    # "Cannot process this value as an Image" on every prediction.
    assert isinstance(chart, Image.Image)
    assert chart.size[0] > 0 and chart.size[1] > 0
