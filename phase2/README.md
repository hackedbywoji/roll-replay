# Roll Replay — Phase 2: BJJ Position Classifier (PyTorch)

A PyTorch image classifier that recognises the position two athletes are in
(18 classes) from a single frame. It is the second half of Roll Replay:
Phase 1 tracks the athletes, Phase 2 names what they are doing.

**Scope:** supervised learning by classification · object identification ·
tracking · activity recognition and understanding — the ACM index terms of
the paper behind the dataset.

Full training plan (dataset, split, models, evaluation): [`../phase2-plan.md`](../phase2-plan.md)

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
| Train | 00, 03, 06, 09, 11, 14 | ~46,000 |
| Validation | 01, 04, 07, 12 | ~30,000 |
| Test | 02, 05, 08, 10, 13, 15 | ~44,000 |

Validation covers only 14 of 18 classes (no turtle, no back). The split
measures **viewpoint generalisation**, not new-match generalisation — say
so whenever the numbers are quoted.

## How to train

Image models need the ~10 GB `images.zip`, which is downloaded inside
Google Colab at training time (never locally):

1. Open [`colab_train.ipynb`](colab_train.ipynb) in Colab, Runtime → T4 GPU.
2. Run the cells top to bottom: it downloads and verifies the data
   (expect 120,279 files; confirms the image extension), mounts Drive,
   smoke-tests the loader, then trains.
3. Checkpoints go to Drive every epoch; training supports `--resume` if a
   session dies.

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

Val first; test once, only if the val ensemble macro-F1 beats the best
single model's val macro-F1.

## Results

Primary metric: **macro-F1** on the test split (18 classes, imbalanced).
The paper's honest single-view reference is **78.7%** (two poses, one
view); our classifier uses raw pixels, not poses, so the numbers are not
directly comparable. Every number below is on the by-stream split, i.e.
**viewpoint generalisation** (validation/test are cameras the model never
trained on), not new-match generalisation. Target set 2026-12-11:
macro-F1 **0.70**; the best model on test so far is V2 at 0.4034.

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
153-dim relative pose features — see `retrain-v3-plan.md`) peaked at
epoch 5 (val macro-F1 0.3460, only 0.0006 below v1), early stop epoch 10;
it was NOT test-evaluated (condition: beat v1's 0.3466 on val). Focal
loss helped its targets — 5050_guard 0.703 (v1: 0.530), side control
0.177/0.146 (v1: 0.080/0.071) — but destroyed takedowns (0.081/0.025 vs
v1 0.303/0.144) and mount2 (0.333 vs 0.548). The two hybrids have
complementary per-class strengths, so the next step is an ensemble, not
another retrain: `configs/ensemble_v1_v2_v3.yaml` averages the softmax
probabilities of V2 + hybrid v1 + hybrid v3 (equal weights) with
`phase2/ensemble.py`. Val first; test once, only if the val ensemble
beats 0.3466.

Pose-MLP details (run 2026-12-11, CPU, ~4 min, best epoch 20 of 30,
early stopping patience 5): val macro-F1 **0.4941**, val accuracy
**0.6651** on 30,131 held-out-view frames. On Kaggle the same baseline
reached 0.5010 (best epoch 23). Per-class report in
`runs/pose_baseline/val_classification_report.txt` (not committed).
Strongest classes: standing F1 0.859, 5050_guard 0.831, open_guard 0.83;
weakest: takedown2 0.380, half_guard1 0.413, side_control2 0.426.
Validation covers only 14 of 18 classes (no turtle, no back), so the
macro-F1 is over 14 classes. For reference, the paper's pose classifier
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
unchanged for comparability. See `claude-review-v3.md`, which is in
Spanish.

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

Caveats: a single seed; val has 1–6
episodes per class; test has not been evaluated yet (it will be, once, at
the end of v4). Steps 2–4 (temporal pose model, cropped-image branch,
late fusion) are documented in `claude-v4-step01.md` and
`claude-full-project.md`, both in Spanish.

## Inference and demo

```bash
PYTHONPATH=src python -m phase2.infer --checkpoint weights/best.pt \
  --image frame.jpg --top-k 3
```

CPU Docker image (inference only — training runs in Colab):

```bash
docker build -t bjj-classifier .
docker run -p 7860:7860 bjj-classifier   # Gradio demo on :7860
```

The Gradio demo lives in [`app/`](app/) for Hugging Face Spaces
(`jowigutierrez/bjj-position-classifier`, free CPU tier).

## How Phase 2 connects to Roll Replay

For each tracked frame (sampled at ~1 Hz), take the union bounding box of
the two athletes, expand by 10%, crop, classify with `infer.py`, and smooth
with a 6-frame majority vote. Output: a position timeline appended to the
existing `stats_*.json` format. Domain gap, stated honestly: the Ljubljana
footage is multi-view gym sparring; the Pexels clips in Roll Replay are
single side-view technique demonstrations — expect an accuracy drop there.

## Tests

```bash
pytest phase2/tests -q   # CPU-only, no images, no GPU; runs in CI too
```
