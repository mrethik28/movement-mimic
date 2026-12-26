# Plan — Defensive Behavioral Bot-Detection Research

## Research question

Which behavioral signals (pointer, keyboard, scroll, timing) separate human interaction from synthetic interaction on pages the researcher controls, and how does detector performance degrade as synthetic behavior models improve?

Corollary: does population-level diversity (per-persona parameter variation) stay discriminative even when a single session looks human?

## Scope and non-goals

In scope: harness, public human datasets, feature/sequence detectors, parametric behavior models, robustness evaluation, writeup.

Non-goals (must stay stated in README and writeup): no third-party/production bot-verification bypass, no browser-fingerprint or session/cookie cloning, no network/TLS spoofing, no stealth layer. All test surfaces (page + detector) are owned by the researcher.

## Repo layout

```
schema/session.schema.json      # canonical session contract (TS + Python)
harness/
  page/                         # owned test page (article + scroll + form + targets)
  recorder.js                   # in-page DOM event capture
  server.ts                     # static server for harness/page
  driver.ts                     # Playwright runner: start/stop, write session JSON
  tasks.ts                      # scripted task definitions
  validate.ts                   # JSON Schema validation (TS side)
  inspect.ts                    # validate + summarize a recorded session
agents/
  naive/                        # Playwright baseline (teleport + linear modes)
  model/                        # parametric generators (later)
datasets/
  download.py                   # fetch + checksum; raw data gitignored
  adapters/                     # balabit.py, killourhy.py, aalto.py, ...
detectors/
  features.py                   # pointer/keyboard/scroll/timing features
  gbm.py                        # session-level GBM
  sequence.py                   # sequence model (1D-CNN/transformer)
eval/
  metrics.py                    # AUC, TPR@1%FPR, EER, KS, Wasserstein
  run.py                        # reproducible experiments
  reports/
docs/
  findings.md
```

## Canonical session schema (frozen first)

One JSON Schema consumed by the TS recorder and Python loaders. Session metadata: `schema_version`, `id`, `label` (human/synthetic), `source`, `persona_id`, `task_id`, `created_at`, `viewport`, `sampling_rate_hz`, `metadata`, `events[]`.

Event kinds (`t_ms` monotonic from session start; `target_id` optional):

| kind | fields |
|---|---|
| `pointer` | `x`, `y`, `buttons` |
| `key` | `key`, `phase` (`down`/`up`) |
| `wheel` | `dx`, `dy` |
| `scroll` | `scroll_x`, `scroll_y` |
| `click` | `x`, `y` |
| `focus` | — |

## Phases

| Phase | Work | Done when |
|---|---|---|
| P0 Scaffold | git init, package.json (TS/Playwright/vitest), pyproject (uv, pytest), lint/typecheck/test scripts, schema + TS types + Python models | Schema validates a sample session in both TS and Python; scripts green |
| P1 Harness | test page; recorder captures pointermove (coalesced), pointerdown/up, click, keydown/up, wheel, scroll, focus; driver runs a task and writes session JSON; inspect tool | a scripted run produces a schema-valid session; Python loads it |
| P2 Naive agent | teleport mode (instant click/fill/scroll) + linear mode (straight-line constant-velocity pointer, constant-delay typing, fixed wheel increments) | recorded sessions with obvious bot signatures |
| P3 Public corpus | download/checksum + adapters → canonical schema (Balabit, Killourhy & Maxion, Aalto sample, optional SapiMouse/Bogazici); provenance + license notes | per-dataset canonical sessions + feature sanity tables |
| P4 Baseline detector | feature extractor; GBM on session-level features; session-grouped split; metrics | baseline report: human vs naive AUC / TPR@1%FPR / EER + per-feature KS/Wasserstein |
| P5 Behavior models | pointer (min-jerk + submovements + Fitts + tremor/overshoot + pauses), keyboard (digraph dwell/flight, bursts, typos), scroll (quantization, momentum, reading dwell), cognitive timing; persona sampling | generators emit canonical sessions |
| P6 Robustness sweep | grade models naive → v1 → v2 → v3 (persona-diverse); rerun detector; sequence detector; diversity test; consistency test; document surviving separability | result tables + findings incl. "uncrackable" negative result |
| P7 Writeup | README + findings; Medium post later, framed defensively | draft ready |

## Experiment matrix

Rows: naive bot, model v1/v2/v3 (persona-diverse). Columns: feature GBM, sequence model. Human class: held-out human sessions from the same dataset.

Metrics: ROC-AUC, TPR@1%FPR, EER, per-feature KS + Wasserstein-1.
- **Diversity test**: pooled variance of per-session features for one fixed generator vs human variance across sessions.
- **Consistency test**: joint feature model vs marginal-only model (cross-signal mismatch detection).

## Key method guardrail

Public datasets are task/device-specific. A naive bot on *our* page vs humans from *another* dataset would let the detector learn task mismatch instead of bot-ness. Primary comparison is **within-dataset**: synthetic sessions calibrated to a dataset's own task/device statistics vs held-out human sessions from that dataset. The harness page is for end-to-end pipeline validation, the naive baseline demo, and consistency tests.

## Milestones

- **M1** = P0–P2 (harness records a real synthetic session end-to-end, schema frozen, naive agent measured)
- **M2** = P3–P4 (public human corpus + baseline detector + first report)
- **M3** = P5–P6 (behavior models + robustness sweep + findings)
- **M4** = P7 (writeup)
