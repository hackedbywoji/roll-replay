"""Hugging Face Space: Roll Replay clip demo (video in, position timeline out).

Runs the FROZEN pipeline through ``phase2.clip_inference``: person
tracking + athlete selection, YOLO11-pose per athlete, pose TCN + crop
EfficientNet-B0 (log-linear fusion, w = 0.75), HMM-Viterbi. The UI says
plainly that predictions on uploaded footage are out-of-domain.

Layouts supported (the import path is resolved at start-up):
- repo: ``phase2/app/app.py`` with the package in ``phase2/src``;
- Space bundle (``app/build_space.py``): ``app.py`` next to ``src/``,
  ``configs/`` and (optionally) ``release/``.

Weights: the release files (``pose_tcn_weights.pt``,
``crop_efficientnet_b0_weights.pt``, ``hmm_transitions_train.npy``) are
read from a local ``release/`` folder, else downloaded from the Hugging
Face Hub repo ``BJJ_HF_REPO`` at revision ``BJJ_HF_REVISION`` (pin it).
They are resolved on the first analysis, so the app starts without them
and reports a clear error instead of serving a random model.
"""

import os
import sys
import tempfile

import gradio as gr
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (os.path.join(HERE, "src"), os.path.join(HERE, "..", "src")):
    if os.path.isdir(os.path.join(_cand, "phase2")):
        sys.path.insert(0, os.path.abspath(_cand))
        break

from phase2.clip_inference import DOMAIN_NOTICE, notice_text, run_clip

HF_REPO = os.environ.get("BJJ_HF_REPO", "jowigutierrez/bjj-position-classifier")
HF_REVISION = os.environ.get("BJJ_HF_REVISION")  # pin a commit for the Space
RELEASE_FILES = {
    "pose": "pose_tcn_weights.pt",
    "crop": "crop_efficientnet_b0_weights.pt",
    "transitions": "hmm_transitions_train.npy",
}
MAX_SECONDS = float(os.environ.get("BJJ_MAX_SECONDS", "30"))
NOTICE_MD = (
    "**Out-of-domain demo.** The classifier was trained on the Ljubljana BJJ "
    "Positions Dataset (gi sparring filmed from the side by three phone cameras). "
    "On any other video, including yours, the predictions are "
    "**unvalidated**: no accuracy figure applies. The reported figures "
    "(test macro-F1 0.7691, validation 0.8151) measure held-out Ljubljana "
    "camera views only. Code: github.com/jowigutierrez/roll-replay. Weights: "
    "CC BY-NC-SA 4.0 (non-commercial). Person/pose detection: Ultralytics "
    "YOLO11 (AGPL-3.0). Athlete identity (A/B) can swap when the athletes "
    "are entangled."
)


def resolve_release() -> dict:
    """Paths of the release files: local ``release/`` first, then the Hub."""
    for folder in (os.path.join(HERE, "release"),
                   os.path.join(HERE, "..", "release")):
        paths = {k: os.path.join(folder, f) for k, f in RELEASE_FILES.items()}
        if all(os.path.exists(p) for p in paths.values()):
            return paths
    try:
        from huggingface_hub import hf_hub_download

        return {k: hf_hub_download(HF_REPO, f, revision=HF_REVISION)
                for k, f in RELEASE_FILES.items()}
    except Exception as exc:
        raise RuntimeError(
            "Release weights not found: put "
            f"{', '.join(RELEASE_FILES.values())} in release/ or publish them "
            f"to {HF_REPO}.") from exc


_RELEASE = None


def get_release() -> dict:
    global _RELEASE
    if _RELEASE is None:
        _RELEASE = resolve_release()
    return _RELEASE


def frame_at(video, start_s: float = 0.0):
    """RGB frame of ``video`` at ``start_s`` (for clicking the athletes)."""
    if not video:
        return None
    import cv2

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(start_s or 0.0)) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def draw_seeds(image, seeds):
    """The frame with numbered dots at the clicked points."""
    if image is None:
        return None
    import cv2

    img = np.ascontiguousarray(image).copy()
    for i, (x, y) in enumerate(seeds):
        cv2.circle(img, (int(x), int(y)), 9, (255, 255, 0), -1)
        cv2.putText(img, str(i + 1), (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return img


def add_seed(seeds, frame, evt: gr.SelectData):
    """Record a click (athlete 1, then athlete 2; a third click restarts)."""
    seeds = list(seeds or [])
    if len(seeds) >= 2:
        seeds = []
    x, y = evt.index
    seeds.append((float(x), float(y)))
    return seeds, draw_seeds(frame, seeds)


def timeline_rows(result) -> list:
    """Per-second timeline as table rows [t, class, family, confidence]."""
    rows = []
    for r in result["timeline_per_second"]:
        rows.append([f"{r['t_start']:.0f}-{r['t_end']:.0f} s",
                     r["class"] or "-", r["family"] or "-",
                     "" if r["confidence"] is None else f"{r['confidence']:.2f}"])
    return rows


def summary_markdown(result) -> str:
    tip = result["time_in_position"]
    d = result["diagnostics"]
    lines = [NOTICE_MD, "", "**Time in each position (athlete-agnostic)**", "",
             "| position | seconds |", "|---|---|"]
    lines += [f"| {k} | {v:.1f} |" for k, v in tip["by_family_s"].items()]
    lines += [f"| no prediction | {tip['no_prediction_s']:.1f} |", "",
              (f"Athlete selection: {d['selection']['method']}; frames with two "
               f"skeletons: {d['pose']['frames_2_skeletons']}/{d['frames']}; "
               f"entangled frames (A/B may swap): {d['pose']['entangled_frames']}. "
               f"Runtime {d['runtime_s'].get('total_s', 0):.0f} s on CPU.")]
    return "\n".join(lines)


def analyse(video, seeds, start_s=0.0, progress=None):
    """Run the frozen clip pipeline on at most ``MAX_SECONDS`` of video."""
    if not video:
        raise gr.Error("Upload a video first.")
    try:
        release = get_release()
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc
    seeds = list(seeds or [])
    if len(seeds) == 1:
        raise gr.Error("Click both athletes (or clear the clicks for the "
                       "automatic selection).")
    out_dir = tempfile.mkdtemp(prefix="rollreplay_")
    result = run_clip(
        video, out_dir, start_s=float(start_s or 0.0), duration_s=MAX_SECONDS,
        seeds=seeds or None, seed_time_s=0.0,
        pose_checkpoint=release["pose"], crop_checkpoint=release["crop"],
        transitions=release["transitions"], log=lambda *a: None)
    json_path = result["outputs"]["json"]
    return (result["outputs"].get("video"), timeline_rows(result),
            summary_markdown(result), json_path)


def build_ui():
    with gr.Blocks(title="Roll Replay: BJJ positions from video") as demo:
        gr.Markdown("# Roll Replay: BJJ position timeline from a video\n\n"
                    + NOTICE_MD)
        seeds = gr.State([])
        with gr.Row():
            with gr.Column():
                video = gr.Video(label=f"Match video (first {MAX_SECONDS:.0f} s "
                                       "from the start time are analysed)")
                start = gr.Number(value=0, label="Start time (s)")
                frame = gr.Image(label="Optional: click athlete 1, then athlete 2",
                                 interactive=False)
                with gr.Row():
                    clear = gr.Button("Clear clicks")
                    run = gr.Button("Analyse", variant="primary")
            with gr.Column():
                out_video = gr.Video(label="Annotated (out-of-domain)")
                summary = gr.Markdown()
                table = gr.Dataframe(headers=["time", "class", "position",
                                              "confidence"], label="Per second")
                out_json = gr.File(label="JSON")
        raw_frame = gr.State(None)

        def load_frame(v, s):
            img = frame_at(v, s)
            return img, img, []

        video.change(load_frame, [video, start], [frame, raw_frame, seeds])
        start.change(load_frame, [video, start], [frame, raw_frame, seeds])
        frame.select(add_seed, [seeds, raw_frame], [seeds, frame])
        clear.click(lambda f: ([], f), [raw_frame], [seeds, frame])
        run.click(analyse, [video, seeds, start],
                  [out_video, table, summary, out_json])
        gr.Markdown("Dataset: Ljubljana BJJ Positions Dataset (ViCoS Lab), "
                    "CC BY-NC-SA 4.0; Hudovernik & Skočaj, ACM MMSports'22. "
                    + DOMAIN_NOTICE["reported_numbers"])
    return demo


if __name__ == "__main__":
    print(notice_text())
    build_ui().launch(server_name="0.0.0.0", server_port=7860)
