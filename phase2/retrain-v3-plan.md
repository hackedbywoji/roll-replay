# Roll Replay Phase 2 — retrain v3 plan (written 2026-12-11, after the hybrid v1 run)

## Diagnosis (hybrid v1, Kaggle T4, config train_hybrid_efficientnet_b0.yaml)
- Best val macro-F1 **0.3466** (epoch 2, backbone just unfrozen), then
  0.2891 → 0.2271 → 0.2320 → 0.2155 — the validation curve peaks early and
  falls while train loss keeps falling (1.42 → 0.72). Classic memorisation:
  the model fits the training cameras and stops generalising to the held-out
  cameras. Same shape as V2 (peak 0.2861 at epoch 2).
- Per-class (same pattern as ResNet18/V2): standing and open guards are
  learned, but half guard, side control and 50-50 sit at F1 ~0.02–0.10 —
  the model almost never predicts them. Macro-F1 averages all 18 classes,
  so those classes drag the number most.
- Pose-MLP alone is **0.5010** — the pose signal is the strongest one we
  have; v1's pose branch only sees raw coordinates.

## What changes in v3 (code + config; same split, seed 42, 18 classes)
1. **Focal loss** (`train.py`, `FocalLoss`, gamma 2.0, config flag
   `training.focal_loss.enabled`). Down-weights easy examples so the loss
   is dominated by the examples the model gets wrong — the hard classes.
   Reuses the inverse-frequency weights as alpha. Label smoothing must be
   0.0 on the focal path (it pulls the opposite way on easy examples).
2. **Anti-memorisation:** pose dropout 0.3 → 0.5, head dropout 0.0 → 0.5
   (functional dropout before the classifier, so v1 checkpoints still
   load), weight decay 1e-4 → 5e-4, backbone LR 1e-4 → 2e-5, freeze 1 → 2
   epochs. All configurable in `model:` / `training:`; v1/v2 configs keep
   their old values and behave exactly as before.
3. **Relative pose features** (`data.py`, flag `data.relative_pose_features`):
   51 extra numbers — per keypoint, the displacement (dx, dy) between the
   two athletes plus its length. Pose vector goes 102 → 153. The geometry
   between the two bodies is what separates half guard from side control
   from 50-50, which look alike in pixels. Zero-filled when either pose is
   missing. Scaler, dataset, model and evaluation all take the flag from
   the checkpoint config, so v1 checkpoints evaluate unchanged.
4. MLflow param logging now JSON-encodes nested dicts (the focal-loss block
   would otherwise crash `log_params` on Kaggle).

## Order of work
1. Hybrid v1 finishes → test eval once on the v1 best checkpoint (0.3466
   beats V2's 0.2861, so the eval is due).
2. Push v3 code + config to GitHub (owner jowigutierrez).
3. Retrain v3 on Kaggle, same snapshot discipline (intermediate + final
   downloaded copies). Judge on val macro-F1, then test once if it beats
   v1's 0.3466 (single-frame AND 6-frame vote).
4. If v3 lands ~0.50-0.55, next levers towards 0.70: 6-frame vote + ensemble
   (pose-MLP + hybrid + V2), then bigger pose features. Multi-view is the
   last resort — it changes the task and does not match the single-camera
   Roll Replay demo.

## Target
- Minimum: beat the pose-MLP baseline, macro-F1 **0.50**.
- Good: **0.60–0.65**.
- Stretch (user's goal, 2026-12-11): **0.70**. Honest note: 0.70 needs
  several of the above to stack; single-frame ground positions genuinely
  look alike, and the paper's 78.7% is accuracy (not macro-F1) on a
  single view with ground-truth poses.
