# Findings — behavioral models vs. behavioral detectors

## Question

Which behavioral signals separate human interaction from synthetic interaction on researcher-owned
surfaces, and how does detector performance degrade as synthetic behavior models improve? We also
tested whether population-level (persona) diversity remains discriminative.

## Setup

- **Human data (public only):**
  - Knockout: none. Two datasets, both collected for behavioral-authentication research:
    - Killourhy & Maxion (CMU) fixed-password keystrokes: 51 subjects, 8 sessions, 400 reps each.
    - Balabit Mouse Dynamics Challenge: 10 training users, RDP pointer streams; training sessions
      split into pointer strokes at pauses > 300 ms, strokes with at least 4 samples.
  - Human sessions are split by persona: every 4th persona held out (13 test keyboard subjects;
    3 test mouse users).
- **Synthetic classes:**
  - `naive`: constant keyboard dwell/flight (30/60 ms) or paired straight-line constant-velocity
    pointer movement.
  - `v1`: independent lognormal keyboard timing; pointer minimum-jerk straight movement.
  - `v2`: adds keyboard per-position key and down-down means plus dwell/down-down residual
    correlation; pointer adds sampled curvature, jitter, and movement oscillation.
  - `v3`: adds persona-level parameter diversity sampled from training-subject statistics
    (keyboard mean/std of log dwell and down-down timing; pointer curvature/jitter/oscillation
    scaling), shared within synthetic personas.
  - All models are calibrated on training personas only. Pointer models are paired to template
    stroke timestamps and endpoints so macro timing and displacement cannot drive the comparison;
    keyboard models generate timing independently.
- **Detectors:** HistGradientBoostingClassifier on session-level features, retrained per model
  version on human-train + synthetic-train, evaluated on held-out human-test + synthetic-test.
  Positive class = synthetic.

## Results

### Naive baseline

| Modality | Dataset | AUC | TPR@1%FPR | EER |
|---|---|---|---|---|
| Keyboard | Killourhy & Maxion | 1.0000 | 1.0000 | 0.0000 |
| Pointer | Balabit (strokes) | 0.9997 | 0.9888 | 0.0101 |

Naive synthetic behavior is separated almost perfectly. Keyboard naive timing also differs
trivially on duration, rate, and variability metrics; pointer naive differs on path efficiency,
turning angle, speed variation, and acceleration while matching timestamps and endpoints.

### Model sweep

Keyboard (held-out test: 1040 human / 1040 synthetic sessions; 13 personas):

| Model | AUC | TPR@1%FPR | EER | Best single-feature AUC | Synthetic persona acc |
|---|---|---|---|---|---|
| naive | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.077 (chance) |
| v1 | 0.9940 | 0.9154 | 0.0394 | 0.8664 | 0.087 |
| v2 | 0.9624 | 0.6442 | 0.1139 | 0.8715 | 0.058 |
| v3 | 0.9140 | 0.3981 | 0.1707 | 0.7515 | 0.430 |

Pointer (held-out test: 446 human / 446 synthetic strokes; 3 personas):

| Model | AUC | TPR@1%FPR | EER | Best single-feature AUC | Synthetic persona acc |
|---|---|---|---|---|---|
| naive | 0.9997 | 0.9888 | 0.0101 | 0.9565 | 0.406 (chance 0.333) |
| v1 | 0.9967 | 0.9686 | 0.0179 | 0.9505 | 0.394 |
| v2 | 0.9823 | 0.7848 | 0.0695 | 0.9037 | 0.383 |
| v3 | 0.9730 | 0.6300 | 0.0807 | 0.8368 | 0.428 |

Full feature distances and counts: `eval/reports/baseline.json`, `eval/reports/sweep.json`.

## What the numbers say

1. **Model quality degrades the detector, but does not defeat it.** AUC falls monotonically with
   model grade (keyboard 1.000 → 0.914; pointer 0.9997 → 0.973). The best model in this sweep
   still leaves substantial separation.
2. **Low-FPR detection is much stronger than AUC suggests.** At the 1% false-positive operating
   point that practical systems care about, v3 keyboard is still caught 39.8% of the time and v3
   pointer 63.0% of the time. AUC alone understates what a detector can do at its useful threshold.
3. **Joint features beat every single feature.** In every model version, detector AUC exceeds the
   best single-feature AUC (keyboard v3: 0.914 vs 0.752; pointer v3: 0.973 vs 0.837). Signals that
   are individually near-human still disagree with each other; cross-signal consistency remains
   discriminative.
4. **Population diversity is a separate signal.** Human personas are recoverable from session
   features well above chance (keyboard 0.839 vs 0.077 chance; pointer 0.622 vs 0.333 chance).
   Homogeneous v1/v2 models sit at chance, so pooling sessions exposes them even when individual
   sessions are harder to classify. v3 adds persona structure (0.430 keyboard, 0.428 pointer) but
   still below human; the persona distribution is not fully reproduced.
5. **"Uncrackable" is not supported by this evidence.** A model calibrated only to training
   distributions still misses tail shape, timing coherence, per-key structure, and between-person
   variation. The result supports the framing that detection is population- and consistency-level,
   not a single-trajectory contest.

## Limitations

- Public datasets come from user-authentication studies, not bot-vs-human tasks. They supply
  human reference distributions, not real bot labels.
- Balabit data is RDP-sourced, truncated to the first 1000 pointer events per session, and
  segmented into strokes pragmatically (pause > 300 ms); stroke-level pointer results do not test
  full-session macro timing or sampling cadence because pointer models are paired to template
  timestamps/endpoints.
- Killourhy & Maxion contains one fixed password and a constrained typing task.
- Pointer test split has only 3 personas; its persona-accuracy estimates are coarse.
- Models are first-pass statistical generators (lognormal/correlation for keyboard; min-jerk +
  curvature/jitter/oscillation for pointer). No sequence or neural generative model is included
  yet, and scroll/wheel behavior has no public human counterpart in this repo.
- Detectors are feature-based GBMs; the planned sequence detector is not implemented yet.

## Next steps

- Add a sequence detector (1D-CNN/transformer) over raw canonical event streams.
- Calibrate pointer generators on multi-stroke sessions, Fitts-style durations, and sampling
  cadence; compare against paired and unpaired evaluation.
- Add the additional public mouse datasets (SapiMouse, Bogazici) and a sampled Aalto keystroke
  corpus for cross-dataset generalization tests.
- Collect human sessions on the owned harness page for scroll/wheel behavior if the data-protocol
  is approved later; currently the harness records synthetic sessions end-to-end and public
  datasets provide the human class.
- Expand the Medium writeup around these measured results, keeping the scope statement from
  `README.md` and leaving production bypass / fingerprint copying out of the work.
