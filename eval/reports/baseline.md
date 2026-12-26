# Baseline detector report

Human class: public behavioral datasets. Synthetic class: dataset-matched naive generators.
Detector: HistGradientBoostingClassifier on session-level features; split by persona; positive = synthetic.
Metrics are computed on the held-out persona split; TPR@1%FPR uses the empirical ROC threshold.

## Keyboard

- Dataset: Killourhy & Maxion (CMU) fixed-password keystrokes
- Synthetic generator: constant-keyboard (dwell=30 ms, flight=60 ms)
- Split: train 3040H/3040S, test 1040H/1040S; test personas: s002, s007, s012, s017, s021, s026, s030, s034, s038, s042, s047, s051, s055

| AUC | TPR@1%FPR | EER |
|---|---|---|
| 1.0000 | 1.0000 | 0.0000 |

Top features by KS distance (test split):

| Feature | KS | Wasserstein | Human mean | Synthetic mean |
|---|---|---|---|---|
| `total_duration_ms` | 1.000 | 1815 | 2745 | 930 |
| `keys_per_second` | 1.000 | 7.439 | 4.389 | 11.83 |
| `dwell_mean_ms` | 1.000 | 55.77 | 85.77 | 30 |
| `dwell_std_ms` | 1.000 | 17.92 | 17.92 | 0 |
| `dwell_cv` | 1.000 | 0.2092 | 0.2092 | 0 |
| `dwell_max_ms` | 1.000 | 90.13 | 120.1 | 30 |
| `dwell_near_constant` | 1.000 | 0.9497 | 0.05026 | 1 |
| `flight_std_ms` | 1.000 | 164.3 | 164.3 | 0 |
| `flight_cv` | 1.000 | 0.9219 | 0.9219 | 0 |
| `flight_max_ms` | 1.000 | 489.3 | 549.3 | 60 |

## Pointer

- Dataset: Balabit Mouse Dynamics Challenge (pointer strokes)
- Synthetic generator: linear-pointer (paired timestamps, straight line, constant velocity)
- Split: train 1058H/1058S, test 446H/446S; test personas: user12, user21, user7

| AUC | TPR@1%FPR | EER |
|---|---|---|
| 0.9997 | 0.9888 | 0.0101 |

Top features by KS distance (test split):

| Feature | KS | Wasserstein | Human mean | Synthetic mean |
|---|---|---|---|---|
| `speed_std_px_s` | 0.955 | 4567 | 4567 | 3.392e-12 |
| `speed_cv` | 0.955 | 1.44 | 1.44 | 6.83e-14 |
| `mean_abs_turning_deg` | 0.933 | 34.76 | 34.76 | 1.948e-07 |
| `path_efficiency` | 0.930 | 0.3393 | 0.6204 | 0.9596 |
| `turning_std_deg` | 0.917 | 30.65 | 30.65 | 2.488e-07 |
| `mean_abs_accel_px_s2` | 0.906 | 5.808e+04 | 5.808e+04 | 4.544e-11 |
| `mean_speed_px_s` | 0.323 | 1678 | 1970 | 292.1 |
| `path_length_px` | 0.249 | 405.4 | 673.6 | 268.2 |
| `displacement_px` | 0.007 | 1.827 | 270 | 268.2 |
| `n_pointer_samples` | 0.000 | 0 | 18.76 | 18.76 |

