---
title: Roll Replay BJJ Positions
emoji: 🥋
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
---

# Roll Replay: BJJ position timeline from a video

Upload a short clip of two athletes grappling (the first 30 s from the
chosen start time are analysed on CPU). Optionally click athlete 1 and
athlete 2 on the first frame; otherwise the athletes are picked
automatically (the referee and the crowd are rejected by a heuristic that
can fail; see below). You get an annotated video, a per-second position
timeline with confidences, time in each position, and the full JSON.

## What runs

The frozen Roll Replay pipeline (`phase2/final-pipeline.md` in the
[roll-replay repo](https://github.com/jowigutierrez/roll-replay)):

1. person tracking (Ultralytics YOLO11s + tracker) and athlete selection;
2. YOLO11-pose on a crop around the two athletes;
3. a temporal pose TCN (16-frame windows) and a cropped-image
   EfficientNet-B0, fused log-linearly (w = 0.75 pose / 0.25 image);
4. HMM-Viterbi smoothing with transitions from the training split only.

Weights, model card and SHA-256 manifest:
[jowigutierrez/bjj-position-classifier](https://huggingface.co/jowigutierrez/bjj-position-classifier).

## Read this before trusting an output

- **Out-of-domain.** The classifier was trained on the
  [Ljubljana BJJ Positions Dataset](https://vicos.si/resources/jiujitsu/):
  gi sparring filmed from the side by three phone cameras, and the dataset's
  own curated poses. Your video differs in camera, people, setting and
  pose source. Predictions on it are **unvalidated**; no accuracy figure
  applies.
- **Reported figure.** Validation macro-F1 (present classes) 0.8151 on
  held-out Ljubljana camera views (14 of 18 classes, dataset poses), used
  to choose the settings. Test macro-F1 0.7691 (all 18 classes, accuracy
  0.8244, 43,901 frames of camera views never used in training, single
  run). Both measure viewpoint generalisation on that dataset, not new
  matches, and neither applies to your video.
- **Athlete identity.** Classes ending in 1/2 (e.g. `mount1`) refer to
  athlete A/B. A/B are kept by keypoint tracking and can swap when the
  athletes are entangled; the athlete-agnostic "position" column is more
  reliable.
- **Frame rate.** The dataset does not record its frame rate; 30 fps is
  assumed and the clip is resampled to it.

## Licences and credit

- Trained weights: **CC BY-NC-SA 4.0** (inherited from the dataset).
  Non-commercial use only.
- Dataset: Ljubljana BJJ Positions Dataset, ViCoS Lab, University of
  Ljubljana, CC BY-NC-SA 4.0. Cite Hudovernik & Skočaj, "Video-Based
  Detection of Combat Positions and Automatic Scoring in Jiu-jitsu", ACM
  MMSports'22, doi:10.1145/3552437.3555707.
- Person detection and pose estimation: Ultralytics YOLO11, **AGPL-3.0**.
