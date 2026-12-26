# Browser Behavior Research

Defensive research harness for behavioral bot detection: a schema, an instrumented test page, synthetic agents, and detectors, used to measure how behavioral signals separate humans from automation.

## Scope

In scope: harness, public human datasets, feature/sequence detectors, parametric behavior models, evaluation, writeup.

**Out of scope:** third-party/production bot-verification bypass, browser-fingerprint or session cookie cloning, network/TLS spoofing, any stealth layer. All test surfaces are owned by the researcher (test page + detector).

## Quick start

```bash
npm install
uv sync
npm run test           # typecheck + TS tests + Python tests
npm run harness:naive  # record teleport + linear naive sessions into runs/
npm run inspect -- runs/<id>/session.json
uv run python datasets/download.py  # fetch + verify public datasets (gitignored)
uv run python -m eval.run           # baseline report -> eval/reports/baseline.md
uv run python -m eval.sweep         # behavior-model sweep -> eval/reports/sweep.md
```

Datasets and licenses: [datasets/README.md](./datasets/README.md).

## Results

Baseline and robustness-sweep reports are in `eval/reports/`; analysis and limitations are in
[docs/findings.md](./docs/findings.md). Summary: behavioral models degrade detector performance
monotonically (keyboard AUC 1.000 -> 0.914; pointer AUC 0.9997 -> 0.973) but none of the tested
models defeats the detector at the 1% false-positive operating point; joint features and
population-level persona diversity both remain informative.

Plan: see [PLAN.md](./PLAN.md). Context: [CONTEXT.md](./CONTEXT.md).
