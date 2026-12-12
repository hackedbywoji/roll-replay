"""Hugging Face Spaces demo: BJJ position classifier (Gradio, CPU).

Loads the best checkpoint from weights/best.pt, or from the Hugging Face
Hub (jowigutierrez/bjj-position-classifier) if no local checkpoint exists.
The checkpoint is resolved lazily on the first prediction, so the app
starts without weights and reports a clear error in the UI instead of
serving a random model.
"""

import io
import os
import sys

import gradio as gr
import matplotlib
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from phase2.infer import predict

LOCAL_CHECKPOINT = os.environ.get(
    "BJJ_CHECKPOINT",
    os.path.join(os.path.dirname(__file__), "..", "weights", "best.pt"),
)
HF_REPO = "jowigutierrez/bjj-position-classifier"


def resolve_checkpoint() -> str:
    """Local weights first, then the Hugging Face Hub."""
    if os.path.exists(LOCAL_CHECKPOINT):
        return LOCAL_CHECKPOINT
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(HF_REPO, "best.pt")
    except Exception as exc:
        raise RuntimeError(
            "No trained weights found. Put the checkpoint at "
            f"{LOCAL_CHECKPOINT} or publish it to {HF_REPO}."
        ) from exc


_CHECKPOINT = None


def get_checkpoint() -> str:
    """Resolve the checkpoint once, on first use."""
    global _CHECKPOINT
    if _CHECKPOINT is None:
        _CHECKPOINT = resolve_checkpoint()
    return _CHECKPOINT


def classify(image):
    """Return top-3 labels and a bar chart of all 18 class probabilities."""
    from phase2.data import CLASSES

    if image is None:
        raise gr.Error("Upload a frame first.")
    try:
        checkpoint = get_checkpoint()
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc
    top, probs = predict(image, checkpoint, device="cpu", top_k=3)
    labels = {label: round(prob, 4) for label, prob in top}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(CLASSES, probs)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("probability")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    # gr.Image output takes a PIL image / array / path, not raw PNG bytes
    # (bytes raise "Cannot process this value as an Image").
    with Image.open(buf) as chart:
        chart.load()
        return labels, chart.copy()


EXAMPLES = os.path.join(os.path.dirname(__file__), "examples")
example_images = []
if os.path.isdir(EXAMPLES):
    example_images = [
        [os.path.join(EXAMPLES, f)]
        for f in sorted(os.listdir(EXAMPLES))
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Frame from a roll"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 positions"),
        gr.Image(label="All 18 classes"),
    ],
    title="Roll Replay — BJJ Position Classifier",
    description=(
        "PyTorch classifier trained on the Ljubljana BJJ Positions Dataset "
        "(120,279 labelled images, 18 classes, CC BY-NC-SA 4.0). "
        "Upload a frame of two athletes sparring; the model predicts the "
        "position. Held-out camera view accuracy is reported honestly in "
        "the roll-replay repo — this is viewpoint generalisation, not a "
        "new match."
    ),
    examples=example_images or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
