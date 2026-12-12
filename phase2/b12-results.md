# B12 - verify real image size per stream and colour-augmentation identity loss

Roll Replay Phase 2, GitHub issue #7 (jowigutierrez/roll-replay). Run on Kaggle notebook
notebook6471c2e88e, account jowigutierrez, 2026-12-12 (session started 2026-12-11 23:44 CET).
No ensemble test evaluation was run (permanently skipped) and no training run was started.

## Session verification - WARNING: the previous session was dead

When the notebook was reopened the session showed "Draft Session off" and /content/data was
gone, so the session was restarted and the dataset re-downloaded from scratch: images.zip
10,043,058,772 bytes (~10.0 GB, 418 s), annotations.json 208,848,730 bytes, unzipped to
120,279 JPG files, 9.7 GB, in /content/data/images (132 s).
GPU: 2x Tesla T4, 15,360 MiB each (torch.cuda.is_available() True, device count 2).
Annotations: 120,279 entries; splits train 46,247 / validation 30,131 / test 43,901.
Repo re-cloned fresh (git pull: Already up to date) to /content/roll-replay/phase2.

Side note: the previous session's /kaggle/working contents were also gone (80 KiB left), so all
checkpoints and MLflow runs from the earlier session (pose-MLP, ResNet18, EfficientNet-B0
v1/v2, hybrid v3, ensemble validation) are no longer on disk. Only the notebook code and the
GitHub repo survive. The B12 checks below do not need those checkpoints.

Annotation quirks found while running the checks: 20,538 entries have no pose1 key, 23,398
have no pose2 key, 0 lack both. Check 2 skips absent poses; check 3 only uses entries with
both poses present.

## Check 1 - real image size per stream (200-image sample, seed 7)

Stream is the first two digits of the 7-digit image name. Sizes read with PIL (header only).

| stream | split | annotations | distinct sizes in sample | modal size (of 200) | W range | H range |
|---|---|---|---|---|---|---|
| 00 | train | 8594 | 200 | 1052x577 (1) | 902-1236 | 546-822 |
| 01 | validation | 8609 | 200 | 907x538 (1) | 853-1143 | 512-775 |
| 02 | test | 8609 | 196 | 362x242 (2) | 305-551 | 190-349 |
| 03 | train | 6399 | 198 | 1011x585 (2) | 887-1340 | 510-799 |
| 04 | validation | 6269 | 200 | 1007x546 (1) | 850-1042 | 497-708 |
| 05 | test | 6422 | 197 | 374x216 (2) | 311-466 | 184-255 |
| 06 | train | 7577 | 200 | 1061x619 (1) | 879-1297 | 527-676 |
| 07 | validation | 7562 | 197 | 992x544 (2) | 867-1173 | 492-644 |
| 08 | test | 7633 | 192 | 378x198 (2) | 307-544 | 184-332 |
| 09 | train | 7998 | 199 | 1192x608 (2) | 877-1231 | 550-875 |
| 10 | test | 8243 | 198 | 406x225 (2) | 331-536 | 177-328 |
| 11 | train | 7705 | 199 | 1151x779 (2) | 1047-1569 | 561-876 |
| 12 | validation | 7691 | 200 | 1091x884 (1) | 868-1432 | 556-963 |
| 13 | test | 7749 | 191 | 372x279 (2) | 309-582 | 184-301 |
| 14 | train | 7974 | 199 | 1043x580 (2) | 882-1284 | 529-912 |
| 15 | test | 5245 | 193 | 409x217 (3) | 284-526 | 184-291 |

Full distribution (all 120,279 images, exact sizes):

| stream | split | images | distinct sizes | modal size (share) | W min-max | H min-max |
|---|---|---|---|---|---|---|
| 00 | train | 8594 | 7364 | 943x635 (18/8594) | 866-1245 | 519-845 |
| 01 | validation | 8609 | 7148 | 983x698 (39/8609) | 833-1324 | 506-843 |
| 02 | test | 8609 | 6139 | 418x293 (57/8609) | 298-551 | 177-352 |
| 03 | train | 6399 | 4934 | 1007x582 (6/6399) | 865-1340 | 500-800 |
| 04 | validation | 6269 | 4444 | 946x537 (8/6269) | 850-1208 | 492-752 |
| 05 | test | 6422 | 3612 | 370x220 (12/6422) | 307-478 | 176-332 |
| 06 | train | 7577 | 6125 | 1073x565 (7/7577) | 872-1337 | 505-781 |
| 07 | validation | 7562 | 5664 | 965x545 (8/7562) | 856-1184 | 490-648 |
| 08 | test | 7633 | 4414 | 401x199 (10/7633) | 262-568 | 173-336 |
| 09 | train | 7998 | 6831 | 980x654 (7/7998) | 872-1285 | 532-877 |
| 10 | test | 8243 | 4648 | 380x216 (13/8243) | 312-546 | 177-328 |
| 11 | train | 7705 | 6787 | 1133x852 (5/7705) | 1047-1678 | 559-893 |
| 12 | validation | 7691 | 7205 | 1023x868 (4/7691) | 866-1692 | 527-975 |
| 13 | test | 7749 | 3245 | 392x285 (19/7749) | 297-640 | 175-301 |
| 14 | train | 7974 | 6778 | 1045x580 (8/7974) | 872-1332 | 513-913 |
| 15 | test | 5245 | 3292 | 383x291 (19/5245) | 242-536 | 181-294 |

**Finding: there is no single real image size per stream.** Almost every image has its own
size (e.g. stream 00: 7,364 distinct sizes in 8,594 images; the most common size covers only
18 images). The B3 pose-coordinate ranges are therefore a resolution/zoom effect, not a
per-stream frame size. Test streams are still clearly smaller on average than train/val
streams (test W roughly 240-640, H roughly 175-336; train/val W roughly 860-1690,
H roughly 505-975), consistent with the smaller test torsos in B3. Any pixel-space crop
branch (step 3) must use each image's own size, never a per-stream constant.

## Check 2 - confident keypoints outside the image bounds, per stream

All 120,279 annotations, both poses; a keypoint is counted against its own image's exact
W x H (from check 1 full). "Confident" is shown for two thresholds: confidence >= 0.5
(primary) and confidence > 0. Outside means x < 0, x >= W, y < 0 or y >= H.

| stream | split | confident (>=0.5) | outside | % | confident (>0) | outside | % |
|---|---|---|---|---|---|---|---|
| 00 | train | 226068 | 0 | 0.000% | 253470 | 0 | 0.000% |
| 01 | validation | 221252 | 0 | 0.000% | 248421 | 0 | 0.000% |
| 02 | test | 221822 | 0 | 0.000% | 249101 | 0 | 0.000% |
| 03 | train | 144591 | 0 | 0.000% | 160480 | 0 | 0.000% |
| 04 | validation | 153288 | 0 | 0.000% | 174828 | 0 | 0.000% |
| 05 | test | 147181 | 0 | 0.000% | 171088 | 0 | 0.000% |
| 06 | train | 183585 | 0 | 0.000% | 211208 | 0 | 0.000% |
| 07 | validation | 174045 | 0 | 0.000% | 199444 | 0 | 0.000% |
| 08 | test | 181810 | 0 | 0.000% | 205717 | 0 | 0.000% |
| 09 | train | 182671 | 0 | 0.000% | 208267 | 0 | 0.000% |
| 10 | test | 192945 | 0 | 0.000% | 219300 | 0 | 0.000% |
| 11 | train | 207888 | 5 | 0.002% | 223924 | 17 | 0.008% |
| 12 | validation | 223598 | 0 | 0.000% | 233580 | 0 | 0.000% |
| 13 | test | 238186 | 895 | 0.376% | 248523 | 1204 | 0.484% |
| 14 | train | 182446 | 0 | 0.000% | 202181 | 0 | 0.000% |
| 15 | test | 116961 | 2 | 0.002% | 133042 | 13 | 0.010% |
| **total** | | **2998337** | **902** | **0.030%** | | | |

**Result: PASS.** Overall 902/2998337 = 0.030% of confident
(>= 0.5) keypoints fall outside their image, far below the 1% expectation in issue #7, and
every stream is below 1% (worst is stream 13, test, 0.376%). Only streams 11, 13 and 15
have any out-of-bounds confident keypoints at all. Note: using one modal size per stream
instead of exact per-image sizes gives a misleading 2.51% for stream 13 - the exact-size
numbers above are the correct ones.

## Check 3 - colour-augmentation identity loss

Method: 20 frames with two poses (10 train, 10 validation; seed 11), each athlete cropped to
its keypoint box (confident keypoints, confidence >= 0.5, padded 15%, clipped to the image).
Mean hue (circular mean, degrees) and mean saturation (HSV, matplotlib) per athlete. Frames
were required to have an original circular hue difference >= 10 deg so a "flip" is meaningful.
Each crop was then augmented 100 times with (a) the current train augmentation from
phase2/data.py: build_transforms(224, train=True) - RandomResizedCrop(224, scale 0.7-1.0),
RandomHorizontalFlip, RandomRotation(10), ColorJitter(brightness=0.2, contrast=0.2,
saturation=0.2), RandAugment(num_ops=2, magnitude=9), ToTensor, Normalize - and (b) the step-3
augmentation ColorJitter(0.2, 0.2, 0.0) with no RandAugment, applied to the crop and read
back as RGB. Note the positional arguments: ColorJitter(0.2, 0.2, 0.0) is brightness=0.2,
contrast=0.2, saturation=0.0, hue=0.0 - it never touches saturation or hue.
A draw counts as identity loss if the sign of (hue A - hue B) flips vs the original, or the
absolute circular hue difference drops below the 10 deg threshold set for this check.

### Original colours (before augmentation)

| image | split | position | hue A (deg) | sat A | hue B (deg) | sat B | hue diff (deg) |
|---|---|---|---|---|---|---|---|
| 1106652 | train | standing | 293.6 | 0.44 | 67.3 | 0.40 | -133.7 |
| 1407367 | train | back2 | 266.6 | 0.61 | 331.5 | 0.60 | -65.0 |
| 0903974 | train | turtle2 | 280.2 | 0.60 | 266.8 | 0.63 | +13.4 |
| 0301653 | train | half_guard1 | 62.9 | 0.59 | 85.7 | 0.61 | -22.8 |
| 0605767 | train | mount1 | 90.9 | 0.60 | 52.1 | 0.58 | +38.8 |
| 0303787 | train | half_guard2 | 146.0 | 0.52 | 53.3 | 0.50 | +92.7 |
| 1100834 | train | standing | 322.4 | 0.47 | 29.4 | 0.42 | -67.0 |
| 0602925 | train | side_control1 | 151.1 | 0.53 | 96.4 | 0.51 | +54.7 |
| 0608073 | train | mount2 | 121.7 | 0.54 | 157.7 | 0.54 | -36.0 |
| 0902724 | train | turtle2 | 333.7 | 0.63 | 306.2 | 0.66 | +27.5 |
| 1210464 | validation | takedown1 | 242.3 | 0.72 | 258.0 | 0.62 | -15.8 |
| 1207824 | validation | standing | 285.7 | 0.56 | 303.6 | 0.61 | -17.9 |
| 1208504 | validation | standing | 304.1 | 0.62 | 324.9 | 0.56 | -20.8 |
| 1200921 | validation | takedown2 | 275.8 | 0.57 | 240.8 | 0.67 | +35.0 |
| 0108369 | validation | closed_guard2 | 171.8 | 0.70 | 35.4 | 0.66 | +136.4 |
| 1205397 | validation | standing | 296.8 | 0.52 | 268.0 | 0.58 | +28.9 |
| 0705290 | validation | mount1 | 16.2 | 0.76 | 203.3 | 0.69 | +172.9 |
| 0101762 | validation | open_guard1 | 196.7 | 0.63 | 98.9 | 0.57 | +97.8 |
| 0405960 | validation | 5050_guard | 24.7 | 0.70 | 13.5 | 0.75 | +11.3 |
| 0703900 | validation | side_control1 | 26.6 | 0.69 | 224.8 | 0.76 | +161.8 |

### Identity loss over 100 draws per frame

| image | split | current: flip % | current: near <10 deg % | current: loss % | step-3: flip % | step-3: near % | step-3: loss % |
|---|---|---|---|---|---|---|---|
| 1106652 | train | 64 | 2 | 64 | 0 | 0 | 0 |
| 1407367 | train | 38 | 13 | 46 | 0 | 0 | 0 |
| 0903974 | train | 35 | 14 | 44 | 0 | 2 | 2 |
| 0301653 | train | 39 | 25 | 51 | 17 | 12 | 22 |
| 0605767 | train | 47 | 36 | 61 | 21 | 8 | 22 |
| 0303787 | train | 27 | 9 | 34 | 0 | 0 | 0 |
| 1100834 | train | 60 | 1 | 60 | 0 | 0 | 0 |
| 0602925 | train | 24 | 5 | 29 | 0 | 0 | 0 |
| 0608073 | train | 73 | 6 | 74 | 0 | 0 | 0 |
| 0902724 | train | 33 | 20 | 44 | 0 | 0 | 0 |
| 1210464 | validation | 35 | 31 | 51 | 0 | 8 | 8 |
| 1207824 | validation | 45 | 21 | 59 | 0 | 10 | 10 |
| 1208504 | validation | 33 | 19 | 47 | 0 | 5 | 5 |
| 1200921 | validation | 26 | 4 | 28 | 0 | 0 | 0 |
| 0108369 | validation | 20 | 16 | 32 | 16 | 0 | 16 |
| 1205397 | validation | 17 | 7 | 21 | 0 | 0 | 0 |
| 0705290 | validation | 82 | 8 | 88 | 0 | 0 | 0 |
| 0101762 | validation | 54 | 10 | 61 | 0 | 0 | 0 |
| 0405960 | validation | 46 | 21 | 55 | 0 | 28 | 28 |
| 0703900 | validation | 67 | 6 | 68 | 0 | 0 | 0 |

**Pooled Current train augmentation: 20 frames x 100 draws = 2000 draws - flip 43.2%, near (<10 deg) 13.7%, identity loss (flip or near) 50.9%.**
**Pooled Step-3 augmentation: 20 frames x 100 draws = 2000 draws - flip 2.7%, near (<10 deg) 3.6%, identity loss (flip or near) 5.7%.**

**Result: the current train augmentation destroys the colour identity cue in about half of all
draws (50.9% identity loss; 43.2% of draws flip the two athletes' hue order outright).**
That is expected: RandAugment(2, 9) can apply Color/Solarize/Posterize/Equalize and the
RandomResizedCrop resamples which pixels are in the box, so the hue order the model sees is
often not the hue order in the frame. Since the X1/X2 classes depend on which athlete
dominates and appearance (gi colour) is the only identity cue, this is a real risk for step 3.
The step-3 augmentation preserves identity: 5.7% loss (2.7% flip, 3.6% near), because it only
changes brightness/contrast and never touches saturation or hue. Recommendation: use the
step-3 colour augmentation (or the current pipeline without RandAugment and without the
saturation jitter) for any crop/identity branch; keep the current augmentation only where
identity does not matter.

Grid of augmented samples: b12_grid.png (4 frames x [orig A, orig B, current-aug A,
current-aug B, step-3-aug A, step-3-aug B], one draw each, hue/saturation annotated).
Raw numbers: b12_check12.json, b12_check3.json.

## Verdict

- Check 1: done - no fixed per-stream size; sizes vary per image; test streams are smaller.
- Check 2: PASS - 0.030% of confident keypoints out of bounds overall, every stream < 1%.
- Check 3: FAIL for the current augmentation (50.9% identity loss) / PASS for the step-3
  augmentation (5.7% identity loss). Do not use the current RandAugment pipeline on the
  identity/crop branch.

