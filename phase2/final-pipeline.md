# Final pipeline: FROZEN 2026-12-12 (validation only, test untouched)

This spec is frozen. Everything below was chosen on **validation** (streams
01, 04, 07, 12). The **test** split (streams 02, 05, 08, 10, 13, 15) is run
**once**, on Kaggle, with exactly these settings. Nothing is retuned after
that run.

## Test result (single run, 2026-12-12)

Run once on Kaggle with exactly the settings below; nothing was changed
afterwards. Test = streams 02, 05, 08, 10, 13, 15 (all 18 classes,
n = 43,901 frames).

| Variant (TEST) | macro-F1 (18 classes) | accuracy | sink_rate |
|---|---|---|---|
| Pose TCN alone (member0) | 0.7296 | — | — |
| Crop EfficientNet-B0 alone (member1) | 0.6425 | — | — |
| Fused raw (secondary ablation) | 0.7485 | — | — |
| **Fused + HMM-Viterbi (headline)** | **0.7691** | **0.8244** | **0.0** |

Validation figures below are **validation** (14 of 18 classes; w and the
smoothing were chosen on it). They are not directly comparable with the
test figure above (18 classes).

## Members

| # | Member | Checkpoint | Val macro_f1_present (raw) | Val sink_rate |
|---|---|---|---|---|
| member0 | Temporal pose TCN (step 2, best epoch 20) | `runs/pose_temporal/best.pt` | 0.7708 | 0.0300 |
| member1 | Cropped-image EfficientNet-B0 (step 3, best epoch 2) | `runs/crop_efficientnet_b0/checkpoints/best.pt` | 0.5259 | 0.1082 |

Member order follows `configs/fusion_pose_crop.yaml`, and the
`member<i>` arrays in `<split>_member_probs.npz` use the same order.

## Fusion

- Log-linear: `log p = w·log p_pose + (1 − w)·log p_crop`, renormalised.
- **w = 0.75** (pose) / 0.25 (crop), from the step-4 grid search on
  validation (`runs/fusion_pose_crop/validation_weight_search.json`).
  These weights are now written into `configs/fusion_pose_crop.yaml`.

## Temporal smoothing: **HMM-Viterbi** (frozen)

- Segments are the same as step 2: entries sorted by (stream, frame); a
  new stream or a frame gap > `max_gap = 5` starts a new segment. Nothing
  crosses a segment.
- Emissions are the fused per-frame posteriors. Transitions are an 18×18
  matrix of consecutive-frame label counts, add-1 smoothed, estimated on
  the **train split only** (streams 00, 03, 06, 09, 11, 14).
- Code: `phase2.fused_smoothing` (reuses `pose_temporal.segment_ids`,
  `smooth_probabilities`, `transition_matrix` and `viterbi_decode`).
  Tests: `tests/test_fused_smoothing.py`.

### Evidence (validation, n = 30,131 frames)

| Variant | macro_f1_present | macro_f1_all18 | sink_rate | accuracy |
|---|---|---|---|---|
| Fused raw (sanity: step 4 gave 0.7847) | 0.7847 | 0.6103 | 0.0249 | 0.8165 |
| Fused + moving average k=9 | 0.7901 | 0.6145 | 0.0243 | 0.8212 |
| Fused + moving average k=15 | 0.7985 | 0.6211 | 0.0234 | 0.8282 |
| **Fused + HMM-Viterbi** | **0.8151** | **0.6339** | **0.0200** | **0.8445** |
| *Reference: pose alone + HMM (step 2)* | *0.8028* | *0.6244* | *0.0253* | — |

- **Fused + HMM beats pose + HMM, by +0.0123 macro_f1_present**
  (0.8151 vs 0.8028), and it has the lowest sink rate of any variant
  (0.0200). HMM also adds +0.0304 over fused raw.
- **Fidelity check:** the same code run on member0 alone reproduces
  step 2 exactly (raw 0.7708, MA9 0.7775, MA15 0.7879, HMM 0.8028). The
  segments and transition matrix are therefore identical to step 2.
- **w sensitivity under HMM** (informational only, w not retuned):
  0.60 → 0.8109, 0.65 → 0.8195, 0.70 → 0.8185, **0.75 → 0.8151**,
  0.80 → 0.8053, 0.85 → 0.8075, 0.90 → 0.8027. w = 0.75 sits on a flat
  plateau. Moving it to 0.65 would gain about 0.004 on validation, which
  is within selection noise, so w stays 0.75 as frozen in step 4.
- **Caveat:** the smoothing variant and w were both picked on validation,
  so the validation numbers carry a small selection optimism. Validation
  also covers only 14 of 18 classes (no turtle, no back), so how HMM
  transitions behave on those classes is first seen on test.

## Exact commands for the single test run (Kaggle)

Run from `phase2/`. `$ANN` is annotations.json and `$IMAGES` is the image
folder (Kaggle input paths). Both checkpoints must be present at the
paths in `configs/fusion_pose_crop.yaml`.

```bash
# 1) Export per-member test probabilities (no --search-weight on test).
#    This also writes the fused-raw test metrics as a by-product; they are
#    a secondary ablation number, NOT the headline.
PYTHONPATH=src python -m phase2.ensemble \
  --config configs/fusion_pose_crop.yaml \
  --annotations $ANN --images-root $IMAGES \
  --split test --out-dir runs/fusion_pose_crop

# 2) Frozen post-processing. On test only the --final variant is computed.
PYTHONPATH=src python -m phase2.fused_smoothing \
  --member-probs runs/fusion_pose_crop/test_member_probs.npz \
  --annotations $ANN --split-config configs/split.yaml --split test \
  --weights 0.75 0.25 --fusion log_linear --max-gap 5 \
  --final hmm_viterbi --out-dir runs/fusion_pose_crop_smoothed
```

Outputs: `runs/fusion_pose_crop_smoothed/test_smoothed_metrics.json` (the
**headline**: macro_f1_present over 18 classes on test, macro_f1_all18,
sink_rate, accuracy) and `test_final_predictions.npz` (names, labels,
preds, pred_classes).

To reproduce the validation table above:

```bash
PYTHONPATH=src python -m phase2.fused_smoothing \
  --member-probs runs/fusion_pose_crop/validation_member_probs.npz \
  --annotations $ANN --split validation --weights 0.75 0.25 \
  --out-dir runs/fusion_pose_crop_smoothed
```

## Rules for the test run

- Run it once. Do not change w, the variant, max_gap or the transition
  source after seeing test numbers.
- Report test macro_f1_present (18 classes), macro_f1_all18, sink_rate
  and accuracy next to the validation numbers above. Validation's
  macro_f1_present is over 14 classes and test's over 18, so the two are
  not directly comparable. macro_f1_all18 is the fixed-denominator
  comparison.
- Inference cost: Viterbi is offline, needing the whole segment (or a
  fixed-lag window), so the live demo's per-frame path is not the same
  pipeline. Label demo output accordingly.
