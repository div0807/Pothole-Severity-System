# Pothole Severity System: measured results

Generated 2026-12-03 16:04:44. Python 3.13.7, NVIDIA GeForce RTX 3050 Ti Laptop GPU, CPU: 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz.

## 1. Model on the clean test split (314 images)

| task | class | AP@50 | AP@50-95 | precision | recall |
|---|---|---|---|---|---|
| box | Pothole | 0.853 | 0.62 | 0.631 | 0.881 |
| box | Unmarked Bump | 0.279 | 0.23 | 0.283 | 0.588 |
| mask | Pothole | 0.851 | 0.575 | 0.63 | 0.879 |
| mask | Unmarked Bump | 0.279 | 0.203 | 0.283 | 0.588 |

Overall (all classes, standard protocol): box mAP@50 0.566, mAP@50-95 0.425; mask mAP@50 0.565, mAP@50-95 0.389. Rare classes pull the overall mAP down; quote the Pothole row.

**At the app's confidence 0.25** (box IoU >= 0.5):

| class | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Manhole | 0.0 | 0.0 | 0.0 | 0 | 2 | 0 |
| Pothole | 0.657 | 0.874 | 0.75 | 397 | 207 | 57 |
| Unmarked Bump | 0.214 | 0.176 | 0.194 | 3 | 11 | 14 |

**Speed per image (batch size 1, 640 px):**

| device | preprocess ms | inference ms | postprocess ms | total ms | FPS |
|---|---|---|---|---|---|
| GPU | 1.0 | 9.8 | 2.1 | 12.9 | 77.8 |
| CPU | 1.9 | 51.1 | 4.3 | 57.2 | 17.5 |

## 2. Severity (green / yellow / red) against my own labels

Rule used: severity.py.

| rule | images | no detection | accuracy | accuracy (detected only) | macro-F1 | mean error (levels) | weighted kappa |
|---|---|---|---|---|---|---|---|
| current rule on area_mask | 143 | 2 | 0.594 | 0.603 | 0.601 | 0.447 | 0.486 |
| current rule on area_box | 143 | 2 | 0.517 | 0.525 | 0.488 | 0.553 | 0.333 |

Hold-out macro-F1 over 200 random half-splits (141 images):

| variant | macro-F1 | sd | gain vs box area | win rate | Spearman |
|---|---|---|---|---|---|
| area_mask | 0.549 | 0.056 | 0.048 | 0.835 | 0.431 |
| rho_zoom | 0.518 | 0.05 | 0.017 | 0.575 | 0.287 |
| area_box | 0.501 | 0.062 | 0.0 | 0.0 | 0.405 |
| old_contrast | 0.488 | 0.05 | -0.013 | 0.415 | 0.397 |
| area x rho_t0 | 0.466 | 0.052 | -0.034 | 0.32 | 0.132 |
| rho_shift | 0.432 | 0.052 | -0.068 | 0.19 | 0.319 |
| rho_t0 | 0.374 | 0.05 | -0.126 | 0.065 | 0.039 |

A gain smaller than about one sd is noise. Labels come from two people (Cohen kappa 0.20), so they are subjective.

## 3. Video tracking against hand-marked ground truth

| clip | tracks_scored | real_potholes | tracks | found | recall | precision | fragmentation | count_error | missed_ids | false_track_ids |
|---|---|---|---|---|---|---|---|---|---|---|
| cityRoad_potHoles-side | confirmed | 5 | 4 | 4 | 0.8 | 1.0 | 1.0 | -1 | 1 | - |
| cityRoad_potHoles-side | all | 5 | 6 | 4 | 0.8 | 0.67 | 1.0 | 1 | 1 | 1 3 |

Overall: confirmed tracks: recall 0.8, precision 1.0 (4/5 found); all tracks: recall 0.8, precision 0.67 (4/5 found).

### Video runs found

| video | folder | frames | processing_fps | confirmed | dropped | conf | min_hits | depth | area_stat |
|---|---|---|---|---|---|---|---|---|---|
| 1795091533514_cityRoad_potHoles-side.mp4 | video | 608 | 58.76 | 3 | 3 |  | 3 | False |  |
| 1795337918_cityRoad_potHoles-side.mp4 | app_1795337918 | 608 | 45.41 | 4 | 2 | 0.25 | 3 | False | max |
| 1795338053_cityRoad_potHoles-side.mp4 | app_1795338053 | 608 | 79.15 | 3 | 2 | 0.25 | 3 | False | max |
| 1795338105_cityRoad_potHoles-side.mp4 | app_1795338105 | 608 | 46.21 | 4 | 2 | 0.25 | 5 | False | max |
| 1795338134_cityRoad_potHoles-side.mp4 | app_1795338134 | 608 | 41.61 | 4 | 2 | 0.25 | 5 | True | max |
| 1795454452_cityRoad_potHoles-side.mp4 | app_1795454452 | 608 | 45.22 | 5 | 2 | 0.25 | 3 | False | max |
| 1795454518_cityRoad_potHoles-side.mp4 | app_1795454518 | 608 | 47.52 | 0 | 0 | 0.9 | 3 | False | max |
| 1795542350_cityRoad_potHoles-side.mp4 | app_1795542350 | 608 | 8.51 | 5 | 2 | 0.25 | 3 | False | max |
| 1795675499_cityRoad_potHoles-side.mp4 | app_1795675499 | 608 | 10.56 | 5 | 2 | 0.05 | 3 | False | max |
| 1795675609_cityRoad_potHoles-side.mp4 | app_1795675609 | 608 | 6.91 | 5 | 2 | 0.05 | 3 | False | max |
| 1795675622_13834838_1920_1080_30fps.mp4 | app_1795675622 | 675 | 3.52 | 78 | 13 | 0.25 | 3 | False | max |
| 1795677996_13834838_1920_1080_30fps.mp4 | app_1795677996 | 675 | 18.44 | 16 | 12 | 0.6 | 3 | False | max |
| 1795678121_13834838_1920_1080_30fps.mp4 | app_1795678121 | 675 | 12.15 | 78 | 13 | 0.25 | 3 | False | max |
| cityRoad_potHoles-side.mp4 | video | 608 | 8.66 | 4 | 2 | 0.25 | 3 | True | max |

## 4. Dataset and training

| split | images | instances | classes |
|---|---|---|---|
| train | 2690 | 10338 | Pothole: 10272, Manhole: 40, Unmarked Bump: 26 |
| valid | 300 | 566 | Manhole: 5, Pothole: 560, Unmarked Bump: 1 |
| test | 354 | 579 | Pothole: 561, Unmarked Bump: 17, Manhole: 1 |

- valid clean images: 249
- test clean images: 314

```
Near-duplicate check (dHash 16x16, threshold <= 12 of 256 bits)

valid: 51 of 300 images (17.0%) have a near-duplicate in train
    distance to nearest train image: median 84, <=6: 35, <=12: 51, <=20: 56
test: 40 of 354 images (11.3%) have a near-duplicate in train
    distance to nearest train image: median 89, <=6: 30, <=12: 40, <=20: 45
test: 15 of 354 images have a near-duplicate in valid
severity_eval: 4 of 103 images have a near-duplicate in train (if high, do not use these images to test a model trained on this dataset)
train: 129 of 2690 images have a near-duplicate elsewhere in train (expected when augmented copies were exported)
```

**Training:** model = runs/segment/runs/seg/seg-n-s0/weights/best.pt, epochs = 25, batch = 8, imgsz = 640, seed = 0, optimizer = auto, pretrained = True; 25 epochs in 31.3 min; best epoch 25.

## 5. Automated tests

23 passed, 0 failed.

## Notes

- mAP uses the standard protocol (default confidence); precision/recall at 0.25 come from raw predictions.
- Tracking numbers come from the clips listed above; a handful of potholes per clip means one pothole moves recall by many points.
- Severity labels come from two people; the depth residual is experimental and not validated against real depth.
