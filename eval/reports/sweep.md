# Behavior-model robustness sweep

For each modality, human sessions are split by persona (every 4th persona held out).
Synthetic sessions for each model version are generated from parameters calibrated on the training personas only.
Detector: HistGradientBoostingClassifier, trained per version on human-train + synthetic-train and evaluated on held-out human-test + synthetic-test.
Positive class = synthetic. Persona identifiability: can a classifier recover the persona id from session features? Chance = 1 / number of test personas.

## Keyboard

- Dataset: Killourhy & Maxion (CMU) fixed-password keystrokes
- Human train/test sessions: 3040/1040 across 38/13 personas
- Chance persona accuracy: 0.077; human persona accuracy: 0.839

| Model | AUC | TPR@1%FPR | EER | Best single-feature AUC | Synthetic persona acc |
|---|---|---|---|---|---|
| naive | 1.0000 | 1.0000 | 0.0000 | 1.0000 (`total_duration_ms`) | 0.077 |
| v1 | 0.9940 | 0.9154 | 0.0394 | 0.8664 (`dwell_cv`) | 0.087 |
| v2 | 0.9624 | 0.6442 | 0.1139 | 0.8715 (`dwell_cv`) | 0.058 |
| v3 | 0.9140 | 0.3981 | 0.1707 | 0.7515 (`flight_std_ms`) | 0.430 |

Top features by KS distance, held-out test split:

| Model | Top features (KS) |
|---|---|
| naive | `total_duration_ms` (1.000), `keys_per_second` (1.000), `dwell_mean_ms` (1.000), `dwell_std_ms` (1.000), `dwell_cv` (1.000), `dwell_max_ms` (1.000) |
| v1 | `dwell_cv` (0.582), `dwell_std_ms` (0.562), `down_down_ms_pos7` (0.531), `down_down_ms_pos5` (0.522), `down_down_ms_pos2` (0.483), `down_down_ms_pos3` (0.436) |
| v2 | `dwell_cv` (0.606), `dwell_std_ms` (0.555), `dwell_max_ms` (0.383), `down_down_mean_ms` (0.370), `total_duration_ms` (0.366), `keys_per_second` (0.366) |
| v3 | `flight_std_ms` (0.384), `down_down_std_ms` (0.375), `down_down_mean_ms` (0.365), `keys_per_second` (0.363), `total_duration_ms` (0.363), `flight_mean_ms` (0.342) |

## Pointer

- Dataset: Balabit Mouse Dynamics Challenge (pointer strokes)
- Human train/test sessions: 1058/446 across 7/3 personas
- Chance persona accuracy: 0.333; human persona accuracy: 0.622

| Model | AUC | TPR@1%FPR | EER | Best single-feature AUC | Synthetic persona acc |
|---|---|---|---|---|---|
| naive | 0.9997 | 0.9888 | 0.0101 | 0.9565 (`speed_std_px_s`) | 0.406 |
| v1 | 0.9967 | 0.9686 | 0.0179 | 0.9505 (`path_efficiency`) | 0.394 |
| v2 | 0.9823 | 0.7848 | 0.0695 | 0.9037 (`mean_abs_turning_deg`) | 0.383 |
| v3 | 0.9730 | 0.6300 | 0.0807 | 0.8368 (`mean_abs_turning_deg`) | 0.428 |

Top features by KS distance, held-out test split:

| Model | Top features (KS) |
|---|---|
| naive | `speed_std_px_s` (0.955), `speed_cv` (0.955), `mean_abs_turning_deg` (0.933), `path_efficiency` (0.930), `turning_std_deg` (0.917), `mean_abs_accel_px_s2` (0.906) |
| v1 | `path_efficiency` (0.937), `mean_abs_turning_deg` (0.933), `turning_std_deg` (0.917), `speed_cv` (0.767), `speed_std_px_s` (0.482), `mean_abs_accel_px_s2` (0.462) |
| v2 | `mean_abs_turning_deg` (0.688), `speed_cv` (0.484), `turning_std_deg` (0.345), `path_efficiency` (0.314), `path_length_px` (0.152), `mean_speed_px_s` (0.150) |
| v3 | `mean_abs_turning_deg` (0.556), `speed_cv` (0.522), `turning_std_deg` (0.287), `speed_std_px_s` (0.193), `path_efficiency` (0.148), `mean_abs_accel_px_s2` (0.141) |

