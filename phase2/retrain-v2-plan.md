# Roll Replay Phase 2 — retrain v2 plan (written 2026-12-11, before the first EfficientNet-B0 run finished)

## Diagnosis (from the verified ResNet18 snapshot + EfficientNet-B0 epochs 1–6)
- ResNet18: best val macro-F1 **0.2732** (epoch 3), early stop epoch 6. Train loss kept
  falling (1.85 → 0.73) while val F1 plateaued ~0.26 → overfitting, and it only got
  **4 unfrozen epochs** before early stopping (patience 3, freeze 2 of 12).
- EfficientNet-B0: best **0.2455** (epoch 4); epoch 5 dipped to 0.1946, epoch 6 0.2135 —
  noisy plateau, same shape as ResNet18.
- Per-class (ResNet18 best checkpoint): standing F1 0.90, open guards 0.64–0.76, mount1 0.63 —
  but half guard 0.04–0.10, side control 0.02–0.04, 50-50 0.03 (recall 0.01–0.06).
  Single-frame ground positions look alike; the model almost never predicts them.
- Pose-MLP baseline is **0.5010** — the signal is in the poses, not only in the pixels.

## What changes in v2 (config only, no code changes — train.py/evaluate.py already support it)
1. **Longer unfrozen training:** epochs 12 → 20, freeze_epochs 2 → 1, patience 3 → 5.
   Same LRs, same split, same seed 42. ~3 h on a T4.
2. **6-frame majority vote at evaluation** (evaluate.py already reports it — the paper's
   trick, worth ~4 points in the paper). Judge v2 on the vote number as well as single-frame.
3. Backbone stays EfficientNet-B0 (stronger architecture; headline model).

## Order of work
1. Current run finishes → test eval once on the better image model by val macro-F1.
2. Push results + v2 config to GitHub (owner jowigutierrez).
3. Retrain v2 on Kaggle, same snapshot discipline (intermediate + final downloaded copies).
4. If v2 is still clearly below the 0.50 pose baseline, next lever is the hybrid:
   image + pose features in one model (pose-MLP already proves 0.50 is reachable).

## Target
- Minimum: beat the pose-MLP baseline, macro-F1 **0.50**.
- Good: **0.60–0.65** (val accuracy ~75%).
- Paper reference: 78.7% accuracy single-view with ground-truth poses (ceiling, not target).
