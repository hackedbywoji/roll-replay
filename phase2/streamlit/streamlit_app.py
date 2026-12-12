"""Streamlit version of the Roll Replay clip demo (free hosting alternative).

Same frozen pipeline as the Gradio app (``phase2/app/app.py``) through
``phase2.clip_inference.run_clip``: person tracking + athlete selection,
YOLO11-pose, pose TCN + crop EfficientNet-B0 (log-linear fusion,
w = 0.75), HMM-Viterbi. Athletes are selected automatically (no clicks).

Weights come from the Hugging Face model repo ``BJJ_HF_REPO`` (default
``jowigutierrez/bjj-position-classifier``) at ``BJJ_HF_REVISION`` (pin a
commit in production), or from a local ``phase2/release/`` folder.

Deploy on Streamlit Community Cloud with main file
``phase2/streamlit/streamlit_app.py``. Community Cloud uses this folder's
``requirements.txt`` (the entrypoint folder wins over the repo root), but
reads ``packages.txt`` (apt packages) **only from the repo root**. Run locally from the repo root with
``streamlit run phase2/streamlit/streamlit_app.py``.
"""

import os
import sys
import tempfile

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "src"))

from phase2.clip_inference import prepare_window, run_clip

HF_REPO = os.environ.get("BJJ_HF_REPO", "jowigutierrez/bjj-position-classifier")
HF_REVISION = os.environ.get("BJJ_HF_REVISION") or None
RELEASE_FILES = {
    "pose": "pose_tcn_weights.pt",
    "crop": "crop_efficientnet_b0_weights.pt",
    "transitions": "hmm_transitions_train.npy",
}
# 2 shared cores on the free tier: keep the analysed window short.
MAX_SECONDS = float(os.environ.get("BJJ_MAX_SECONDS", "10"))
NOTICE = (
    "Trained on the Ljubljana BJJ Positions Dataset (gi sparring filmed from "
    "the side). On other footage, including yours, predictions are "
    "unvalidated; the reported test macro-F1 (0.7691) applies to held-out "
    "camera views of that dataset only. Weights CC BY-NC-SA 4.0 "
    "(non-commercial); person/pose detection Ultralytics YOLO11 (AGPL-3.0). "
    "Code: github.com/jowigutierrez/roll-replay"
)


@st.cache_resource(show_spinner="Downloading model weights…")
def release_paths() -> dict:
    """Local ``phase2/release/`` if complete, else the Hugging Face Hub."""
    local = {k: os.path.join(PHASE2, "release", f) for k, f in RELEASE_FILES.items()}
    if os.environ.get("BJJ_FORCE_HUB") != "1" and all(os.path.exists(p) for p in local.values()):
        return {**local, "source": "local release/"}
    from huggingface_hub import hf_hub_download

    paths = {k: hf_hub_download(HF_REPO, f, revision=HF_REVISION)
             for k, f in RELEASE_FILES.items()}
    return {**paths, "source": f"hf://{HF_REPO}" + (f"@{HF_REVISION}" if HF_REVISION else "")}


def main():
    st.set_page_config(page_title="Roll Replay: BJJ positions", layout="wide")
    st.title("Roll Replay: BJJ position timeline from a video")
    st.caption(NOTICE)

    st.info(f"Only **{MAX_SECONDS:.0f} seconds** are analysed (free CPU tier). "
            "Longer videos are trimmed automatically: pick the start time below. "
            f"Analysing {MAX_SECONDS:.0f} s takes a few minutes.")
    up = st.file_uploader("Video (mp4 / mov)", type=["mp4", "mov", "m4v"])
    start = st.number_input("Start time (s)", min_value=0.0, value=0.0, step=1.0)
    run = st.button("Analyse", type="primary", disabled=up is None)
    if up is None or not run:
        return

    work = tempfile.mkdtemp(prefix="rollreplay_st_")
    src = os.path.join(work, "upload" + (os.path.splitext(up.name)[1].lower() or ".mp4"))
    with open(src, "wb") as fh:
        fh.write(up.getbuffer())

    # Cut the analysed window first: a long / 4K / HEVC / variable-frame-rate
    # phone video otherwise makes every stage decode and hold full-size frames.
    try:
        with st.spinner(f"Cutting {MAX_SECONDS:.0f} s from your video…"):
            win = prepare_window(src, os.path.join(work, "window.mp4"),
                                 start_s=float(start), max_s=MAX_SECONDS)
    except ValueError as exc:
        st.error(f"Cannot analyse this video: {exc}.")
        return
    except Exception as exc:  # noqa: BLE001 - ffmpeg failure or timeout, shown in the UI
        st.error(f"Could not read this video: {exc}")
        return
    span = f"{win['start_s']:.1f}–{win['end_s']:.1f} s"
    if win["trimmed"]:
        st.warning(f"Your video is {win['source_duration_s']:.1f} s long. "
                   f"Only {span} is analysed; the rest is ignored. "
                   "Change the start time to analyse another part.")
    else:
        st.write(f"Analysing {span} of your {win['source_duration_s']:.1f} s video.")
    if win["reencoded"]:
        clip, clip_start = win["path"], 0.0
    else:  # no ffmpeg: run_clip's own window on the original file
        clip, clip_start = src, float(start)

    try:
        rel = release_paths()
    except Exception as exc:  # noqa: BLE001 - network or missing repo, shown in the UI
        st.error(f"Could not get the model weights from {HF_REPO}: {exc}")
        return

    status = st.status("Running the pipeline (stage 1 of 5)…", expanded=True)
    lines = []

    def log(*a):
        line = " ".join(str(x) for x in a)
        lines.append(line)
        if line.startswith("stage "):
            status.update(label=f"Running the pipeline ({line.split(':')[0]})…")
            status.write(line)

    try:
        result = run_clip(clip, os.path.join(work, "out"), start_s=clip_start,
                          duration_s=MAX_SECONDS, pose_checkpoint=rel["pose"],
                          crop_checkpoint=rel["crop"],
                          transitions=rel["transitions"], log=log)
    except Exception as exc:  # noqa: BLE001 - show any pipeline failure in the UI, not a traceback
        status.update(label="Failed", state="error")
        st.error(f"The pipeline failed: {exc}")
        return
    status.update(label="Done", state="complete")

    left, right = st.columns(2)
    with left:
        video = result["outputs"].get("video")
        if video and os.path.exists(video):
            st.video(video)
    with right:
        tip = result["time_in_position"]
        st.subheader("Time in each position")
        st.table({"position": list(tip["by_family_s"]) + ["no prediction"],
                  "seconds": [f"{v:.1f}" for v in tip["by_family_s"].values()]
                  + [f"{tip['no_prediction_s']:.1f}"]})
        d = result["diagnostics"]
        st.caption(f"Weights: {rel['source']}. Runtime "
                   f"{d['runtime_s'].get('total_s', 0):.0f} s on CPU.")
    st.subheader("Per second")
    st.dataframe([{"time": f"{r['t_start']:.0f}-{r['t_end']:.0f} s",
                   "class": r["class"] or "-", "position": r["family"] or "-",
                   "confidence": None if r["confidence"] is None else round(r["confidence"], 2)}
                  for r in result["timeline_per_second"]
                  if r["t_end"] - r["t_start"] >= 0.5],  # skip a clip's sliver of a last second
                 width="stretch")
    with open(result["outputs"]["json"]) as fh:
        st.download_button("Download JSON", fh.read(), file_name="positions.json",
                           mime="application/json")


if __name__ == "__main__":  # streamlit runs the file as __main__
    main()
