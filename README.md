# Roll Replay: a BJJ position classifier

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jll4tzgqzhopr3dram9s5l.streamlit.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Test macro-F1](https://img.shields.io/badge/test_macro--F1-0.7691-brightgreen.svg)](phase2/final-pipeline.md)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97_weights-bjj--position--classifier-yellow.svg)](https://huggingface.co/jowigutierrez/bjj-position-classifier)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Data: Ljubljana BJJ Positions](https://img.shields.io/badge/data-Ljubljana_BJJ_Positions_(CC_BY--NC--SA)-lightgrey.svg)](https://vicos.si/resources/jiujitsu/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)

> **Try it: [live demo](https://jll4tzgqzhopr3dram9s5l.streamlit.app/)** (Streamlit, free CPU tier: it analyses
> 10 s of your video in about 3 minutes; outside the dataset, labels are
> unvalidated).
>
> **I trained a model that names the position two grapplers are in,
> frame by frame: guard, mount, side control, back, turtle, takedown and
> more (18 classes).** Both of its networks were trained in PyTorch. On
> camera views held out from training (other cameras of the same sparring
> sessions in the Ljubljana BJJ Positions dataset, not new matches or
> athletes) it scores **test macro-F1 0.7691** (accuracy 0.8244, n = 43,901 frames, one run
> with frozen settings).
>
> **The data is not mine.** Training and test data is the
> [Ljubljana BJJ Positions Dataset](https://vicos.si/resources/jiujitsu/)
> (ViCoS Lab, University of Ljubljana; Hudovernik & Skočaj, ACM MMSports'22):
> 120,279 labelled frames of gi sparring filmed by 3 phone cameras, licensed
> **CC BY-NC-SA 4.0**. My trained weights inherit that licence. Only the
> code in this repo is MIT.
>
> Code, training and evaluation: **[`phase2/`](phase2/README.md)** ·
> Weights: **[Hugging Face](https://huggingface.co/jowigutierrez/bjj-position-classifier)** ·
> Spec: [`phase2/final-pipeline.md`](phase2/final-pipeline.md)

| Test set, 18 classes | Macro-F1 |
|---|---|
| Pose TCN alone (trained from scratch) | 0.7296 |
| Crop EfficientNet-B0 alone (fine-tuned) | 0.6425 |
| Fusion of both, no smoothing | 0.7485 |
| **Fusion + HMM-Viterbi (frozen pipeline)** | **0.7691** |

| | What it is | Where it comes from |
|---|---|---|
| **Trained by me** | Temporal pose network (TCN over 16-frame keypoint sequences of both athletes), trained from scratch | `phase2/` |
| **Trained by me** | EfficientNet-B0 on crops around the athletes, fine-tuned from ImageNet | `phase2/` |
| **Built by me** | Log-linear fusion of both models + HMM-Viterbi smoothing (transitions from the train split only); the evaluation | `phase2/` |
| Pretrained, off the shelf | YOLO11 person detection and tracking, YOLO11-pose keypoints | Ultralytics |

### Design decisions, and why

1. **Split by camera view, not by frame.** Consecutive frames are near
   duplicates, so a random frame split would leak. Each sparring session
   was filmed by 2–3 cameras; train, validation and test each get different
   camera views ([`split.yaml`](phase2/configs/split.yaml)). All 18 classes
   stay in train and test. This measures generalisation to a **new
   viewpoint of the same sessions**, not to new athletes or gyms.
2. **Pose network first.** A position is a configuration of two bodies, so
   the main model is a temporal convolutional network over 16-frame windows
   of both athletes' 17 COCO keypoints (centred, scaled by torso length,
   plus relative geometry and joint angles), predicting the centre frame. It is
   the strongest single model (test 0.7296).
3. **An image model on top.** EfficientNet-B0 (ImageNet weights,
   fine-tuned) sees a crop around both athletes. It is weaker alone (test
   0.6425), yet fusing it still lifts the pose model from 0.7296 to
   0.7485 on test.
4. **Log-linear fusion, weight picked on validation.**
   `log p = 0.75·log p_pose + 0.25·log p_crop`. The 0.75 came from a grid
   search on validation and sits on a flat plateau (0.65–0.75 within
   0.005), so it is not a fragile pick.
5. **HMM-Viterbi smoothing.** Positions last for seconds, so per-frame
   flicker is mostly error. An 18×18 transition matrix counted on the
   **train split only** feeds Viterbi decoding: +0.0206 on test
   (0.7485 → 0.7691). It is offline: it needs the whole segment.
6. **Final pipeline tested once.** Every setting was frozen on validation
   ([`final-pipeline.md`](phase2/final-pipeline.md)), then the pipeline was
   run on test a single time, on Kaggle. Nothing was retuned afterwards.
   One seed. Earlier image models that were dropped (ResNet18,
   EfficientNet-B0, an image+pose hybrid) had been scored on test during
   development, all at 0.41 or below. The history is in
   [`phase2/README.md`](phase2/README.md).

What it does **not** show: performance on new athletes, gyms, no-gi or
competition video, or with poses from a pose estimator instead of the
dataset's own (the evaluation uses the dataset's poses; the video pipeline
uses YOLO11-pose).

### Run it

Run the frozen pipeline on a video (person tracking, YOLO11-pose, the
trained models, smoothing; out: annotated video + per-second position
timeline as JSON):

```bash
cd phase2
PYTHONPATH=src python -m phase2.clip_inference VIDEO.mp4 --out-dir out/ --duration 30
```

**Scope.** The score measures generalisation to unseen camera views of the
same sparring sessions. On any other footage (other gyms, competition
video, no-gi) the output is out-of-domain and unvalidated. Weights are
CC BY-NC-SA 4.0 (they inherit the dataset licence).

---

## Phase 1: athlete tracker (pretrained YOLO11, built first)

Before the classifier, Roll Replay started as a tracker built in a weekend
on pretrained Ultralytics models (`src/`): point it at a training clip and
it follows both athletes, draws their trails on the mat, and turns the roll
into numbers (distance covered, time visible, where each fighter spent the
roll). One fixed camera, no wearables, no multi-camera rig, no cloud.

[![YOLO11](https://img.shields.io/badge/YOLO-11-00FFFF.svg)](https://docs.ultralytics.com/)
[![Ultralytics Tracker](https://img.shields.io/badge/tracker-Ultralytics_Tracker-orange.svg)](https://docs.ultralytics.com/modes/track/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)

![Roll Replay tracker demo: two grapplers tracked with trails on the mat](assets/demo.gif)

### Tracker demo

Input: 26 seconds of BJJ training, two athletes on a mat, one fixed camera.
Output: the same clip with both fighters tracked, labelled and trailed, plus
a 10 Hz timeline of each fighter's x/y location in the frame (pixels). The
tracker says *where* each athlete is, not which BJJ position they are in;
that is Phase 2.

| | Fighter A (white gi) | Fighter B (grey gi) |
| --- | --- | --- |
| Time visible | 25.8 s of 26.1 s | 16.5 s of 26.1 s |
| Distance covered | 1,916 px | 772 px |
| Avg. speed | 74.3 px/s | 47.0 px/s |
| Zone | 85% centre | 89% centre |

Full output for this clip: [`examples/stats_8611714.json`](examples/stats_8611714.json)
(783 frames, 29.97 fps, 1280×720 output).

Footage: [Pexels, RDNE Stock project](https://www.pexels.com/video/video-of-a-men-fighting-together-8611714/)
(free license). Two more clips from the same session work out of the box:
[8611644](https://www.pexels.com/video/two-men-doing-jiu-jitsu-8611644/)
and [8611520](https://www.pexels.com/video/men-grappling-each-other-8611520/).

### How the tracker works

| Stage | Tool | What it does |
| --- | --- | --- |
| Detection | YOLO11 (`yolo11s.pt`) | Finds every person in each frame |
| Tracking | Ultralytics Tracker (with ReID) | Keeps each athlete's identity stable frame to frame, re-finding them after brief occlusions |
| Stabilisation | Two-pass selection + smoothing | Keeps only the two longest-lived tracks, smooths the feet point, drops tracker fragments |
| Rendering | OpenCV | Boxes, trails, HUD and the annotated video |
| Stats | JSON timeline | x/y locations at 10 Hz, distance, speed and zone shares |

Why two passes: when two bodies are fully entangled, the detector sees one
person and the tracker spawns new identities. Pass 1 records everything;
pass 2 renders only the two track IDs seen in the most frames, so the labels
stay stable (Fighter A / Fighter B) for the whole clip.

The tracker config lives in [`trackers/ultralytics_tracker.yaml`](trackers/ultralytics_tracker.yaml)
(Ultralytics' own tracker, copied into the repo for reproducibility): a high
`new_track_thresh` (0.55) so weak detections don't spawn new identities, and
built-in ReID so an athlete is re-found after a brief occlusion instead of
being renamed. A tuned ByteTrack config is kept as an alternative in
[`trackers/bytetrack_grappling.yaml`](trackers/bytetrack_grappling.yaml).

Tested on three clips from the same session: average coverage 72.8% of
athlete-frames, zero tracker fragments across all three. The hardest clip
(8611644, near-constant entanglement) still only reaches ~52% coverage —
see Known limitations.

### Tracker quickstart

```bash
git clone https://github.com/jowigutierrez/roll-replay.git
cd roll-replay
python3 -m venv .venv && source .venv/bin/activate

# CPU-only torch first (the full wheel is ~540 MB and you don't need CUDA here)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

Get a clip (any fixed-camera grappling video works; the Pexels ones above are
free and ready):

```bash
python src/track.py --input footage/pexels_8611714.mp4 \
    --output out/tracked.mp4 \
    --stats out/stats.json \
    --trail-map out/trail_map.png
```

Outputs:

- `out/tracked.mp4` — annotated video: boxes, trails, HUD
- `out/stats.json` — per-fighter stats + 10 Hz x/y location timeline (pixels)
- `out/trail_map.png` — trails plotted on the mat

It should also run on Google Colab after `pip install -r requirements.txt`,
but that has not been tested.

## Project structure

```
roll-replay/
├── phase2/                       # position classifier: training, eval, clip pipeline
│   └── streamlit/                # Streamlit demo app (live, see the top)
├── src/
│   └── track.py                  # Phase 1: detection + tracking + rendering + stats
├── trackers/
│   ├── ultralytics_tracker.yaml # default tracker (ReID, stable identities)
│   └── bytetrack_grappling.yaml # ByteTrack tuned for entangled athletes
├── examples/
│   ├── stats_8611714.json       # example output for the demo clip
│   ├── stats_8611644.json       # hardest clip (near-constant entanglement)
│   └── stats_8611520.json       # cleanest separation
├── requirements.txt
├── packages.txt                  # apt packages for the Streamlit demo (Cloud reads it from the repo root only)
├── LICENSE
└── README.md
```

## Known limitations

- **Fully entangled bodies merge into one detection.** YOLO sees one person
  when the two athletes are completely wrapped up, so the second fighter
  briefly disappears. The tracker recovers when they separate.
- **Distances are in pixels, not metres.** The camera is a side view, so
  there is no real-world scale yet. A court/mat homography is on the roadmap.
- **Positions are classified in phase 2, with caveats.** The tracker in
  `src/track.py` reports *where* the athletes are. The position classifier
  and the video-to-timeline pipeline live in [`phase2/`](phase2/README.md);
  they were trained and scored on the Ljubljana BJJ dataset only, so on
  any other footage (including the Pexels clips above) their output is
  out-of-domain and unvalidated.

## Roadmap

- [x] Position classifier trained on the
  [Ljubljana BJJ Positions dataset](https://vicos.si/resources/jiujitsu/)
  (120k labelled images): 10 positions, 18 classes. Eight positions are
  split by which athlete is on top (e.g. `mount1` / `mount2`); standing and
  50/50 guard are not. [`phase2/`](phase2/README.md)
- [ ] Validate positions on footage outside the Ljubljana dataset
- [ ] Top / bottom timeline: who is on top, and for how long
- [ ] Real-world units via mat homography
- [ ] Web dashboard to browse analysed rolls

## Credits

- Training data: [Ljubljana BJJ Positions Dataset](https://vicos.si/resources/jiujitsu/) (ViCoS Lab, University of Ljubljana), CC BY-NC-SA 4.0
- Footage: RDNE Stock project, via [Pexels](https://www.pexels.com/)
- Detection & tracking: [Ultralytics YOLO](https://docs.ultralytics.com/)

## Related work

- [Baker Bruce — AI rebuilds a football playbook from TV footage](https://www.linkedin.com/posts/baker-bruce_recently-for-fun-i-built-an-algorithm-that-activity-7457577456825257985-xzo9)
  (LinkedIn, May 2026): player detection at two resolutions, vanishing-point
  perspective correction, homography to real-world yards, k-means team
  classification, and a rebuilt top-down field map. The inspiration for this
  project — and the format to beat: a short demo video with the pipeline
  explained in the post.
- [Using Computer Vision and Machine Learning to Automatically Classify NFL Game Film and Develop a Player Tracking System](https://www.sloansportsconference.com/research-papers/using-computer-vision-and-machine-learning-to-automatically-classify-nfl-game-film-and-develop-a-player-tracking-system)
  (MIT Sloan Sports Analytics Conference): automated classification of NFL
  All-22 film — formations, routes and player speeds — from wide-angle
  footage. The wider the shot, the more the tracking has to work with.

## License

MIT — see [LICENSE](LICENSE).
