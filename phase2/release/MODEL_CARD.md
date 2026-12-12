---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: video-classification
tags:
  - brazilian-jiu-jitsu
  - bjj
  - grappling
  - pose-estimation
  - sports-analytics
metrics:
  - f1
  - accuracy
---

# Roll Replay: BJJ position classifier (frozen 2026-12-12)

Weights of the frozen Roll Replay pipeline. It classifies **18 Brazilian
jiu-jitsu positions** per frame from the two athletes' poses and a crop
around them. Code, training and evaluation are at
[github.com/jowigutierrez/roll-replay](https://github.com/jowigutierrez/roll-replay)
(`phase2/final-pipeline.md` is the specification).

| File | What it is |
|---|---|
| `pose_tcn_weights.pt` | Temporal pose TCN, 16-frame windows of pose v2 features (2 × COCO-17), centre-frame label |
| `crop_efficientnet_b0_weights.pt` | EfficientNet-B0 on a 224 px crop around both athletes' keypoints (c ≥ 0.3, +20% margin) |
| `hmm_transitions_train.npy` | 18 × 18 HMM transition matrix, **train split only** (streams 00, 03, 06, 09, 11, 14), add-1 smoothed |
| `release.yaml` | Manifest: fusion, smoothing, metrics, licences, SHA-256 of every file |

**Inference:** `log p = 0.75 · log p_pose + 0.25 · log p_crop`,
renormalised, then HMM-Viterbi (max gap 5 frames). 30 fps is assumed.
The dataset does not record its frame rate.

## Results

| Split | Macro-F1 | Accuracy | Sink rate | Notes |
|---|---|---|---|---|
| **Test** (streams 02, 05, 08, 10, 13, 15; all 18 classes; n = 43,901) | **0.7691** | 0.8244 | 0.0 | Single run with the frozen settings, 2026-12-12 |
| Validation (streams 01, 04, 07, 12; 14 of 18 classes) | 0.8151 (present classes) | 0.8445 | 0.02 | The fusion weight and smoothing were chosen on it |

Test ablations, same run: fused without HMM 0.7485; pose member alone
0.7296; crop member alone 0.6425.

**Scope.** These numbers measure generalisation to **unseen camera
views of the same dataset**, using the dataset's own poses. They do not
measure new matches, new athletes or new gyms, and they do not cover
poses from a pose estimator.

## Out-of-domain use

On any other footage (competition video, other gyms or cameras, no-gi),
predictions are **unvalidated**: no accuracy figure applies. In checks by
hand on free stock clips, the model labelled a clear throw correctly as
`takedown`. It also produced absurd labels, such as "standing" for one athlete
sitting and one kneeling, and "50/50" for a leg entanglement. Running reliably on real
competition video is the project's next phase.

## Licences and credit

- **These weights: CC BY-NC-SA 4.0**, inherited from the training
  dataset. Non-commercial use only; share derivatives alike.
- **Dataset:** Ljubljana BJJ Positions Dataset, ViCoS Lab, Faculty of
  Computer and Information Science, University of Ljubljana
  ([vicos.si/resources/jiujitsu](https://vicos.si/resources/jiujitsu/)),
  CC BY-NC-SA 4.0. If you use these weights, cite the dataset:

  > M. Hudovernik and D. Skočaj, "Video-Based Detection of Combat
  > Positions and Automatic Scoring in Jiu-jitsu", *ACM MMSports '22*, 2022. doi:10.1145/3552437.3555707

- **Not included, but needed to run on raw video:** person detection and
  pose estimation use Ultralytics YOLO11 / YOLO11-pose, licensed
  **AGPL-3.0**. Their terms apply to any service you build with them.
- The project's code is MIT-licensed; the weights above are not.
