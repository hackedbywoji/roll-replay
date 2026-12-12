# Roll Replay — Phase 2: BJJ Position Classifier (PyTorch)

A PyTorch pipeline that recognises the position two athletes are in
(18 classes) from their poses and a crop of the image, smoothed over time.
It is the second half of Roll Replay: Phase 1 tracks the athletes, Phase 2
names what they are doing.

## Final pipeline (frozen 2026-12-12)

Spec, evidence and the exact test commands: [`final-pipeline.md`](final-pipeline.md).

- **Members:** temporal pose TCN (16-frame windows of normalised COCO-17
  poses of both athletes) and a cropped-image EfficientNet-B0 (square crop
  around both athletes).
- **Fusion:** log-linear, `log p = 0.75 log p_pose + 0.25 log p_crop`.
- **Smoothing:** HMM-Viterbi, transitions estimated on the train split only.

| Split | macro_f1_present | macro_f1_all18 | sink_rate | accuracy |
|---|---|---|---|---|
| **Validation** (streams 01, 04, 07, 12; 14 of 18 classes) | 0.8151 | 0.6339 | 0.0200 | 0.8445 |
| **Test** (streams 02, 05, 08, 10, 13, 15; all 18 classes; n = 43,901; run once) | **0.7691** | 0.7691 (all 18 present) | 0.0 | 0.8244 |

Test ablations (same single run, macro-F1 over 18 classes): pose TCN alone
0.7296, crop EfficientNet-B0 alone 0.6425, fused without smoothing 0.7485,
fused + HMM-Viterbi (the frozen pipeline) **0.7691**.

Caveats, every time these numbers are quoted:
- The validation figure is **validation**: the fusion weight and the
  smoothing were chosen on it, so it carries some selection optimism. The
  test figure is from a single run with the frozen settings; nothing was
  retuned after it.
- Validation covers 14 of 18 classes (no turtle, no back), so its
  macro_f1_present and test's are not directly comparable; macro_f1_all18
  is the fixed-denominator comparison.
- Held-out *camera views* of the *same* sparring sessions: this measures
  viewpoint generalisation, not new athletes, gyms or matches.
- The classifier reads the dataset's curated poses. On real video the
  poses come from YOLO11-pose instead (see below), which the numbers above
  do not cover.
- One seed. Viterbi is offline (it needs the whole segment).

### Run it on a video (out-of-domain)

[`src/phase2/clip_inference.py`](src/phase2/clip_inference.py) runs the
frozen pipeline on a match video: person tracking and athlete selection
(referee/crowd rejected by a heuristic, or two clicked seed points),
YOLO11-pose per athlete, the frozen TCN + crop fusion and HMM-Viterbi.
Output: an annotated video and a JSON with a per-second position timeline,
time in each position and diagnostics.

```bash
cd phase2
PYTHONPATH=src python -m phase2.clip_inference VIDEO.mp4 --out-dir out/ \
    [--seed X1,Y1 --seed X2,Y2 --seed-time 0] [--start 0 --duration 30]
```

The JSON and the CLI both state it, and so does this README: the weights
were trained on Ljubljana gi side-camera footage (CC BY-NC-SA 4.0), so
**predictions on any other footage are out-of-domain and unvalidated**.
The clip is resampled to 30 fps, an assumption because the dataset does not
record its frame rate. Athlete identity (the 1/2 in `mount1`/`mount2`)
can swap when the athletes are entangled. Ultralytics YOLO11 is AGPL-3.0.
Release artifacts (weights-only checkpoints, the transition matrix,
`release.yaml`): `python -m phase2.release` writes them to `release/`.

**Scope:** supervised learning by classification · object identification ·
tracking · activity recognition and understanding — the ACM index terms of
the paper behind the dataset.

## Dataset

[Ljubljana BJJ Positions Dataset](https://vicos.si/resources/jiujitsu/)
(ViCoS Lab, University of Ljubljana): 120,279 labelled images of two
athletes sparring, 10 positions / 18 classes, 3 phone cameras, 6 sparring
sequences, COCO-format poses. Licence **CC BY-NC-SA 4.0** (non-commercial,
ShareAlike) — portfolio and demo use is fine, commercial use is not.
Trained weights inherit the ShareAlike terms and are published under
CC BY-NC-SA 4.0.

Paper to cite: Hudovernik & Skočaj, "Video-Based Detection of Combat
Positions and Automatic Scoring in Jiu-jitsu", ACM MMSports'22,
DOI: [10.1145/3552437.3555707](https://doi.org/10.1145/3552437.3555707)

## Split (leakage-proof)

Split by **camera stream**, never by frame — consecutive frames are
near-duplicates. See [`configs/split.yaml`](configs/split.yaml):

| Split | Streams | Images |
|---|---|---|
| Train | 00, 03, 06, 09, 11, 14 | 46,247 |
| Validation | 01, 04, 07, 12 | 30,131 |
| Test | 02, 05, 08, 10, 13, 15 | 43,901 |
| **Total** | 16 streams | **120,279** |

Validation covers only 14 of 18 classes (no turtle, no back). The split
measures **viewpoint generalisation**, not new-match generalisation — say
so whenever the numbers are quoted.

## How to train

Where the reported runs happened:

- **Image models** (ResNet18, the EfficientNet-B0 variants, the hybrids and
  the final crop EfficientNet-B0) were trained on **Kaggle** (T4 GPUs), with
  the `phase2.train` / `phase2.ensemble` commands below. The single test run
  of the frozen pipeline was also on Kaggle. They need the ~10 GB image set,
  which was never downloaded locally.
- **Pose models** (pose-MLP baseline, pose-MLP v2, temporal pose TCN) need
  no images and were trained on CPU.

[`colab_train.ipynb`](colab_train.ipynb) is an alternative notebook for a
free Colab T4: it downloads and verifies the images (120,279 files),
checkpoints to Drive every epoch, and supports `--resume`. None of the
reported numbers come from it.

The pose-MLP baseline needs no images and runs on CPU in minutes:

```bash
cd phase2
PYTHONPATH=src python -m phase2.pose_baseline \
  --annotations /path/to/annotations.json \
  --split-config configs/split.yaml --out-dir runs/pose_baseline
```

Training a model directly (same commands the notebook runs):

```bash
PYTHONPATH=src python -m phase2.train --config configs/train_resnet18.yaml \
  --annotations /path/to/annotations.json --images-root /path/to/images \
  --checkpoint-dir /path/to/checkpoints
PYTHONPATH=src python -m phase2.evaluate --checkpoint <best.pt> \
  --annotations /path/to/annotations.json --images-root /path/to/images \
  --split test --out-dir runs/eval
```

Every run is seeded and logged to MLflow (SQLite store at
`./mlruns/mlflow.db` by default; MLflow 3.x no longer supports the plain
file store without an opt-out):
`python -m phase2.train --config configs/train_efficientnet_b0.yaml --seed 42`
is re-runnable from its config alone.

Ensemble evaluation (no training — averages the softmax probabilities of
already-trained checkpoints, see `configs/ensemble_v1_v2_v3.yaml`):

```bash
PYTHONPATH=src python -m phase2.ensemble --config configs/ensemble_v1_v2_v3.yaml \
  --annotations /path/to/annotations.json --images-root /path/to/images \
  --split validation --out-dir runs/ensemble_v1_v2_v3
```

This ensemble scored below hybrid v1 on validation, so it was never run on
test. That line of models is closed. The test split has since been used
for the frozen final pipeline (once), and no further test runs are
planned.

## Results

Primary metric: **macro-F1** on the test split (18 classes, imbalanced).
The paper's honest single-view reference is **78.7%** accuracy (two
poses, one view). Apart from the pose-MLP baseline, the history models in the table below
used raw pixels, not poses, so they are not directly comparable with it;
the frozen pipeline uses both poses plus a crop, on a different split. Every number below is on the by-stream split, i.e.
**viewpoint generalisation** (validation/test are cameras the model never
trained on), not new-match generalisation. Target set 2026-12-11:
macro-F1 **0.70**. The frozen final pipeline (top of this README) reaches
**0.7691 on test**; the tables below are the history of earlier models
(V2 was the best of them on test, 0.4034).

| Model | Val macro-F1 | Val acc | Test macro-F1 | Test acc |
|---|---|---|---|---|
| Pose-MLP baseline (CPU) | 0.4941 | 0.6651 | — | — |
| ResNet18 | 0.2732 | 0.3685 | 0.3424 | 0.4754 |
| EfficientNet-B0 (v1) | 0.2455 | 0.3164 | — | — |
| EfficientNet-B0 (v2) | 0.2861 | 0.3395 | 0.4034 | 0.5187 |
| Hybrid EfficientNet-B0 + pose (v1) | 0.3466 | 0.4249 | 0.3845 | 0.4639 |
| Hybrid v3 (focal + relative pose) | 0.3460 | 0.4656 | — | — |
| Ensemble V2 + hybrid v1 + hybrid v3 | 0.3447 (vote 0.3473) | — | — | — |

Image-model details (Kaggle T4 x2, 2026-12-11): ResNet18 best epoch 3 of
12, early stop epoch 6; EfficientNet-B0 v1 best epoch 4 of 12, early stop
epoch 7; V2 (20 epochs, freeze 1, patience 5) best epoch 2 of 20, early
stop epoch 7. Each model's test evaluation ran once, on its own best
checkpoint. 6-frame majority vote on test: ResNet18 macro-F1 **0.3471**
(acc 0.4837), V2 **0.4067** (acc 0.5257). Test per-stream accuracy varies
widely (V2: stream 05: 0.069, stream 10: 0.945): the models are strongly
view-dependent.

Hybrid details (Kaggle T4 x2, 2026-12-11): the v1 hybrid (image +
102-dim pose, same schedule as V2) peaked at epoch 2 (val macro-F1
0.3466) and memorised after that (down to 0.1716 by epoch 7); on test it
scores 0.3845 / 0.4639 (vote 0.3906 / 0.4747) — better val than V2 but
worse test, i.e. it overfits the validation viewpoints. Per-class val
(best checkpoint): open_guard2 0.867, open_guard1 0.769, standing 0.767;
side control almost never predicted (F1 0.071–0.080, recall ~0.04). The
v3 hybrid (focal loss gamma 2.0, dropout 0.5, lr_backbone 2e-5, freeze 2,
153-dim relative pose features) peaked at
epoch 5 (val macro-F1 0.3460, only 0.0006 below v1), early stop epoch 10;
it was NOT test-evaluated (condition: beat v1's 0.3466 on val). Focal
loss helped its targets — 5050_guard 0.703 (v1: 0.530), side control
0.177/0.146 (v1: 0.080/0.071) — but destroyed takedowns (0.081/0.025 vs
v1 0.303/0.144) and mount2 (0.333 vs 0.548). The two hybrids have
complementary per-class strengths, so an ensemble was tried next:
`configs/ensemble_v1_v2_v3.yaml` averages the softmax probabilities of
V2 + hybrid v1 + hybrid v3 (equal weights) with `phase2/ensemble.py`. It
scored 0.3447 on validation, below hybrid v1, so it was never run on test
and this line of models was dropped for the v4 pose-first pipeline.

Pose-MLP details (run 2026-12-11, CPU, ~4 min, best epoch 20 of 30,
early stopping patience 5): val macro-F1 **0.4941**, val accuracy
**0.6651** on 30,131 held-out-view frames. On Kaggle the same baseline
reached 0.5010 (best epoch 23). Per-class report in
`runs/pose_baseline/val_classification_report.txt` (not committed).
Strongest classes: standing F1 0.859, 5050_guard 0.831, open_guard 0.83;
weakest: takedown2 0.380, half_guard1 0.413, side_control2 0.426.
This legacy macro-F1 averages over the union of true and predicted
labels, which here covers all 18 classes (it equals `macro_f1_all18`;
over the 14 classes present in val, `macro_f1_present` is 0.6353,
`runs/pose_baseline_v4metric/report.json`). For reference, the paper's pose classifier
scores 78.7% accuracy single-view with both poses — our raw-coordinate MLP
is a floor, not the target; the image models must beat it.

### v4: corrected metric and normalised pose (2026-12-11)

**Metric correction.** The val macro-F1 in the table above is sklearn's
default macro average. It averages over the *union* of the true and the
predicted labels. Validation contains only 14 classes (no turtle, no
back), so every prediction that falls into those absent classes adds a 0
to the average, and the denominator changes from model to model. From v4
on, the official selection metric is **`macro_f1_present`**: the mean F1
over the 14 classes present in val. It is reported next to
`macro_f1_all18` (fixed 18-class denominator) and `sink_rate` (the share
of predictions in classes absent from the split). The 0.70 target is
defined on val `macro_f1_present`. The legacy numbers above are kept
unchanged for comparability.

| Model | Val macro-F1 (legacy) | Val `macro_f1_present` (14 classes) | Val acc | Val sink rate |
|---|---|---|---|---|
| Hybrid EfficientNet-B0 + pose (v1) | 0.3466 | 0.4457 | 0.4249 | — |
| Ensemble V2 + hybrid v1 + hybrid v3 | 0.3447 (vote 0.3473) | 0.4431 | — | — |
| **Pose-MLP v2** (v4 step 1, CPU) | — | **0.7548** | 0.7772 | 0.054 |
| Temporal pose TCN (v4 step 2, CPU) | — | **0.7708** (HMM smoothing: 0.8028) | 0.7981 | 0.030 |

The ensemble is below the v1 hybrid on val, so it adds nothing.

**Pose-MLP v2** (`configs/train_pose_mlp_v2.yaml`, `python -m phase2.pose_v2`)
is pose-only and needs no images; best epoch 48 of 60.
- **Features:** keypoints with c ≥ 0.3, centred on both athletes and
  scaled by the median torso length, floored at 0.1 × the joint-box
  diagonal. Presence flags for each athlete, relative geometry and joint
  angles.
- **Augmentation (train only):** athlete swap with X1↔X2 labels, COCO
  flip, view affine, jitter, keypoint dropout and athlete dropout.
- **Model and training:** 175 → 512 → 512 → 256 → 18 with LayerNorm,
  GELU and dropout 0.3. Weighted CE with label smoothing 0.1, AdamW,
  cosine schedule.

Val `macro_f1_all18` is 0.5871.

**Temporal pose TCN** (`configs/train_pose_temporal.yaml`,
`python -m phase2.pose_temporal`; best epoch 20 of 30): a 16-frame window
of the same features, within one stream and segment, predicting the centre
frame. Without post-processing it scores 0.7708. With post-processing
chosen on val among 3 variants, it scores 0.7879 (15-frame moving
average) and 0.8028 (HMM-Viterbi with train transitions). The takedowns
gain the most.

Caveats: a single seed; val has 1–6 episodes per class. In v4, test was
run once, at the end, on the frozen fusion pipeline only (0.7691; see the
top of this README). Every v4 setting was chosen on validation. The
earlier image models (ResNet18, EfficientNet-B0 v2, hybrid v1) had their
own single test evaluations during development, listed in the history
table above; all scored 0.41 or less and none of them is part of the
final pipeline. The full spec is [`final-pipeline.md`](final-pipeline.md).

## Inference and demo

Single image, single checkpoint (image models only):

```bash
PYTHONPATH=src python -m phase2.infer --checkpoint weights/best.pt \
  --image frame.jpg --top-k 3
```

Video in, timeline out: `phase2.clip_inference` (see "Run it on a video"
above). Two front ends run that clip path, both with the out-of-domain
caveats in the UI:

- [`streamlit/`](streamlit/): the demo meant for Streamlit Community
  Cloud (free tier). It analyses 10 s of video on CPU and downloads the
  weights from the
  [Hugging Face model repo](https://huggingface.co/jowigutierrez/bjj-position-classifier).
  Live at [jll4tzgqzhopr3dram9s5l.streamlit.app](https://jll4tzgqzhopr3dram9s5l.streamlit.app/) (about 3 minutes per
  run on the free CPU tier). Run it locally with
  `streamlit run phase2/streamlit/streamlit_app.py` from the repo root.
- [`app/`](app/): a Gradio app (video upload, optional clicks on the two
  athletes, at most 30 s on CPU), used by the Docker image below.
  `python app/build_space.py --out DIR` assembles a Space folder locally;
  nothing is published by it.

CPU Docker image (inference only — training ran on Kaggle (images) and CPU (poses)):

```bash
docker build -t bjj-clip-demo .
docker run -p 7860:7860 -v "$PWD/release:/app/release" bjj-clip-demo
```

## How Phase 2 connects to Roll Replay

Phase 1 (`src/track.py`) tracks the people in a clip. The clip pipeline
reuses its detector (YOLO11s) and tracker config, selects the two athletes,
estimates their poses and runs the frozen classifier on them. Domain gap,
stated honestly: the Ljubljana footage is gi sparring filmed from the side
by three phone cameras; competition footage and the Pexels clips differ in
camera, setting and pose source, so the timeline there is unvalidated.

## Tests

```bash
pytest phase2/tests -q   # CPU-only, no images, no GPU; runs in CI too
```
