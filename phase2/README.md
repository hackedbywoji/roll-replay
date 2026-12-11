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

## Results

Primary metric: **macro-F1** on the test split (18 classes, imbalanced).
The paper's honest single-view reference is **78.7%** (two poses, one
view); our classifier uses raw pixels, not poses, so the numbers are not
directly comparable.

| Model | Val macro-F1 | Val acc | Test macro-F1 | Test acc |
|---|---|---|---|---|
| Pose-MLP baseline (CPU) | 0.4941 | 0.6651 | — | — |
| ResNet18 | 0.2732 | 0.3685 | 0.3424 | 0.4754 |
| EfficientNet-B0 | 0.2455 | 0.3164 | — | — |

Image-model details (Kaggle T4 x2, 2026-12-11): ResNet18 best epoch 3 of
12, early stop epoch 6; EfficientNet-B0 best epoch 4 of 12, early stop
epoch 7. Test evaluation ran once, on ResNet18 (the better image model by
val macro-F1); EfficientNet-B0 was not test-evaluated. ResNet18 test
6-frame majority vote: macro-F1 **0.3471**, accuracy 0.4837 (7,314
windows). Both image models stall well below the pose-MLP baseline
(0.5010 on Kaggle, best epoch 23) — single-frame ground positions (half
guard, side control, 50-50) are nearly never predicted. Test per-stream
accuracy varies widely (stream 05: 0.032, stream 10: 0.826): the model is
strongly view-dependent. Fix direction: longer unfrozen training +
6-frame vote (see `retrain-v2-plan.md`), then an image+pose hybrid
(config `train_hybrid_efficientnet_b0.yaml`, already in the repo).

Pose-MLP details (run 2026-12-11, CPU, ~4 min, best epoch 20 of 30,
early stopping patience 5): val macro-F1 **0.4941**, val accuracy
**0.6651** on 30,131 held-out-view frames. Per-class report in
`runs/pose_baseline/val_classification_report.txt` (not committed).
Strongest classes: standing F1 0.859, 5050_guard 0.831, open_guard 0.83;
weakest: takedown2 0.380, half_guard1 0.413, side_control2 0.426.
Validation covers only 14 of 18 classes (no turtle, no back), so the
macro-F1 is over 14 classes. For reference, the paper's pose classifier
scores 78.7% accuracy single-view with both poses — our raw-coordinate MLP
is a floor, not the target; the image models must beat it.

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
