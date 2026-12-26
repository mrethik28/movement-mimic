from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from agents.naive_synthetic import constant_keyboard_session, linear_pointer_session
from datasets.adapters.balabit import iter_balabit_strokes
from datasets.adapters.killourhy import iter_killourhy_sessions
from detectors.features import (
    KEYBOARD_FEATURE_NAMES,
    POINTER_FEATURE_NAMES,
    keyboard_features,
    pointer_features,
)
from detectors.gbm import fit_predict
from eval.metrics import (
    compute_auc,
    equal_error_rate,
    ks_distance,
    tpr_at_fpr,
    wasserstein_distance,
)
from schema.models import Session

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
REPORTS = ROOT / "eval" / "reports"

FeatureFn = Callable[[Session], dict[str, float]]


def _feature_rows(sessions: list[Session], feature_fn: FeatureFn, label: int) -> list[dict]:
    rows: list[dict] = []
    for session in sessions:
        row: dict = {
            "session_id": session.id,
            "persona_id": session.persona_id or "",
            "label": label,
        }
        row.update(feature_fn(session))
        rows.append(row)
    return rows


def build_keyboard_data(limit_per_subject: int = 80) -> pd.DataFrame:
    csv_path = RAW / "DSL-StrongPasswordData.csv"
    humans = list(iter_killourhy_sessions(csv_path, limit_per_subject=limit_per_subject))
    synthetics = [constant_keyboard_session(session, session_id=f"naive-{session.id}") for session in humans]
    rows = _feature_rows(humans, keyboard_features, 0) + _feature_rows(synthetics, keyboard_features, 1)
    return pd.DataFrame(rows)


def build_pointer_data(per_user: int = 3, max_events: int = 1000) -> pd.DataFrame:
    dataset_root = RAW / "balabit-mouse-dynamics"
    humans = list(
        iter_balabit_strokes(
            dataset_root,
            split="training",
            per_user=per_user,
            max_events=max_events,
            pause_ms=300.0,
            min_points=4,
        )
    )
    synthetics = [linear_pointer_session(session, session_id=f"naive-{session.id}") for session in humans]
    rows = _feature_rows(humans, pointer_features, 0) + _feature_rows(synthetics, pointer_features, 1)
    return pd.DataFrame(rows)


def holdout_personas(personas: pd.Series, every: int) -> set[str]:
    ordered = sorted(set(personas))
    return {persona for index, persona in enumerate(ordered) if index % every == 0}


def evaluate(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    holdout_every: int,
) -> dict:
    test_personas = holdout_personas(frame["persona_id"], holdout_every)
    test_mask = frame["persona_id"].isin(test_personas)
    train = frame.loc[~test_mask]
    test = frame.loc[test_mask]

    columns = list(feature_names)
    train_y = train["label"].to_numpy(dtype=int)
    test_y = test["label"].to_numpy(dtype=int)
    scores = fit_predict(train[columns], train_y, test[columns])

    human_test = test.loc[test["label"] == 0]
    synthetic_test = test.loc[test["label"] == 1]
    feature_rows: list[dict] = []
    for name in columns:
        human_values = human_test[name].dropna().to_numpy()
        synthetic_values = synthetic_test[name].dropna().to_numpy()
        if human_values.size == 0 or synthetic_values.size == 0:
            continue
        feature_rows.append(
            {
                "feature": name,
                "ks": ks_distance(human_values, synthetic_values),
                "wasserstein": wasserstein_distance(human_values, synthetic_values),
                "human_mean": float(np.mean(human_values)),
                "synthetic_mean": float(np.mean(synthetic_values)),
            }
        )
    feature_rows.sort(key=lambda row: row["ks"], reverse=True)

    return {
        "counts": {
            "train_human": int((train["label"] == 0).sum()),
            "train_synthetic": int((train["label"] == 1).sum()),
            "test_human": int((test["label"] == 0).sum()),
            "test_synthetic": int((test["label"] == 1).sum()),
            "test_personas": sorted(test_personas),
        },
        "metrics": {
            "auc": compute_auc(test_y, scores),
            "tpr_at_1pct_fpr": tpr_at_fpr(test_y, scores, 0.01),
            "eer": equal_error_rate(test_y, scores),
        },
        "features": feature_rows,
    }


def render_markdown(results: dict[str, dict]) -> str:
    lines = [
        "# Baseline detector report",
        "",
        "Human class: public behavioral datasets. Synthetic class: dataset-matched naive generators.",
        "Detector: HistGradientBoostingClassifier on session-level features; split by persona; positive = synthetic.",
        "Metrics are computed on the held-out persona split; TPR@1%FPR uses the empirical ROC threshold.",
        "",
    ]

    for modality, result in results.items():
        counts = result["counts"]
        metrics = result["metrics"]
        lines.extend(
            [
                f"## {modality.capitalize()}",
                "",
                f"- Dataset: {result['dataset']}",
                f"- Synthetic generator: {result['naive']}",
                (
                    f"- Split: train {counts['train_human']}H/{counts['train_synthetic']}S, "
                    f"test {counts['test_human']}H/{counts['test_synthetic']}S; "
                    f"test personas: {', '.join(counts['test_personas'])}"
                ),
                "",
                "| AUC | TPR@1%FPR | EER |",
                "|---|---|---|",
                (
                    f"| {metrics['auc']:.4f} | {metrics['tpr_at_1pct_fpr']:.4f} | "
                    f"{metrics['eer']:.4f} |"
                ),
                "",
                "Top features by KS distance (test split):",
                "",
                "| Feature | KS | Wasserstein | Human mean | Synthetic mean |",
                "|---|---|---|---|---|",
            ]
        )
        for row in result["features"][:10]:
            lines.append(
                f"| `{row['feature']}` | {row['ks']:.3f} | {row['wasserstein']:.4g} | "
                f"{row['human_mean']:.4g} | {row['synthetic_mean']:.4g} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    results = {
        "keyboard": evaluate(build_keyboard_data(), KEYBOARD_FEATURE_NAMES, holdout_every=4),
        "pointer": evaluate(build_pointer_data(), POINTER_FEATURE_NAMES, holdout_every=4),
    }
    results["keyboard"]["dataset"] = "Killourhy & Maxion (CMU) fixed-password keystrokes"
    results["keyboard"]["naive"] = "constant-keyboard (dwell=30 ms, flight=60 ms)"
    results["pointer"]["dataset"] = "Balabit Mouse Dynamics Challenge (pointer strokes)"
    results["pointer"]["naive"] = "linear-pointer (paired timestamps, straight line, constant velocity)"

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "baseline.json").write_text(json.dumps(results, indent=2) + "\n")
    (REPORTS / "baseline.md").write_text(render_markdown(results))

    for modality, result in results.items():
        metrics = result["metrics"]
        print(
            f"{modality}: AUC={metrics['auc']:.4f} "
            f"TPR@1%FPR={metrics['tpr_at_1pct_fpr']:.4f} "
            f"EER={metrics['eer']:.4f}"
        )
    print(f"report: {REPORTS / 'baseline.md'}")


if __name__ == "__main__":
    main()
