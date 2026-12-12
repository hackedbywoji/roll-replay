# Roll Replay

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![YOLO11](https://img.shields.io/badge/YOLO-11-00FFFF.svg)](https://docs.ultralytics.com/)
[![Ultralytics Tracker](https://img.shields.io/badge/tracker-Ultralytics_Tracker-orange.svg)](https://docs.ultralytics.com/modes/track/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Computer vision for grappling: point it at a training clip and it tracks the two
athletes, draws their trails on the mat, and turns the roll into shareable
numbers — distance covered, time visible, and where each fighter spent the
roll. Phase 2 adds a position classifier (guard, mount, side control...)
and a clip pipeline that turns a video into a position timeline; see
[`phase2/`](phase2/README.md). On the Ljubljana BJJ Positions dataset it
scores **test macro-F1 0.7691** over 18 classes (accuracy 0.8244; camera
views never used in training, single run); on other footage its output is
out-of-domain and unvalidated.

Built in a weekend, running on a single fixed camera, with the footage and
the model under your control. No wearables, no multi-camera rig, no cloud.

![Roll Replay demo — two grapplers tracked with trails on the mat](assets/demo.gif)

## Demo

Input: 26 seconds of BJJ training, two athletes on a mat, one fixed camera.
Output: the same clip with both fighters tracked, labelled and trailed, plus
a per-second timeline of their positions.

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

## How it works

| Stage | Tool | What it does |
| --- | --- | --- |
| Detection | YOLO11 (`yolo11s.pt`) | Finds every person in each frame |
| Tracking | Ultralytics Tracker (with ReID) | Keeps each athlete's identity stable frame to frame, re-finding them after brief occlusions |
| Stabilisation | Two-pass selection + smoothing | Keeps only the two longest-lived tracks, smooths the feet point, drops tracker fragments |
| Rendering | OpenCV | Boxes, trails, HUD and the annotated video |
| Stats | JSON timeline | Positions at 10 Hz, distance, speed and zone shares |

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

## Quickstart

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
- `out/stats.json` — per-fighter stats + 10 Hz position timeline
- `out/trail_map.png` — trails plotted on the mat

On Google Colab (free GPU), the same command runs as-is after
`pip install -r requirements.txt`.

## Project structure

```
roll-replay/
├── src/
│   └── track.py                  # detection + tracking + rendering + stats
├── trackers/
│   ├── ultralytics_tracker.yaml # default tracker (ReID, stable identities)
│   └── bytetrack_grappling.yaml # ByteTrack tuned for entangled athletes
├── examples/
│   ├── stats_8611714.json       # example output for the demo clip
│   ├── stats_8611644.json       # hardest clip (near-constant entanglement)
│   └── stats_8611520.json       # cleanest separation
├── phase2/                       # position classifier + clip pipeline
├── requirements.txt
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

- [x] Position classifier (guard / mount / back / side control) trained on the
  [Ljubljana BJJ Positions dataset](https://vicos.si/resources/jiujitsu/)
  (120k labelled images, 10 positions): [`phase2/`](phase2/README.md)
- [ ] Validate positions on footage outside the Ljubljana dataset
- [ ] Top / bottom timeline: who is on top, and for how long
- [ ] Real-world units via mat homography
- [ ] Web dashboard to browse analysed rolls

## Credits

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
