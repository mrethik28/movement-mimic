from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from agents.model.keyboard import calibrate_keyboard, generate_keyboard_sessions
from agents.model.keyboard import KeyboardCalibration
from agents.model.pointer import (
    PointerCalibration,
    calibrate_pointer,
    generate_pointer_session,
    sample_pointer_persona,
)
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

VERSIONS = ("naive", "v1", "v2", "v3")
HOLDOUT_EVERY = 4
KEYBOARD_LIMIT_PER_SUBJECT = 80
POINTER_PER_USER = 3
POINTER_MAX_EVENTS = 1000
POINTER_PAUSE_MS = 300.0
POINTER_MIN_POINTS = 4


def _feature_rows(sessions: list[Session], feature_fn, label: int) -> list[dict]:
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


def _split_by_persona(sessions: list[Session]) -> tuple[list[Session], list[Session]]:
    personas = sorted({session.persona_id for session in sessions if session.persona_id})
    holdout = {persona for index, persona in enumerate(personas) if index % HOLDOUT_EVERY == 0}
    train = [session for session in sessions if session.persona_id not in holdout]
    test = [session for session in sessions if session.persona_id in holdout]
    return train, test


def _synthetic_persona_map(sessions: list[Session]) -> dict[str, str]:
    personas = sorted({session.persona_id for session in sessions if session.persona_id})
    return {persona: f"syn-{index}" for index, persona in enumerate(personas)}


def _keyboard_groups(
    sessions: list[Session],
    mapping: dict[str, str],
) -> list[tuple[str, int]]:
    ordered = sorted({session.persona_id for session in sessions if session.persona_id})
    counts = Counter(session.persona_id for session in sessions)
    return [(mapping[persona], counts[persona]) for persona in ordered]


def _build_keyboard_synthetic(
    split: list[Session],
    mapping: dict[str, str],
    version: str,
    calibration: KeyboardCalibration,
    rng: np.random.Generator,
    prefix: str,
) -> list[Session]:
    if version == "naive":
        return [
            constant_keyboard_session(
                session,
                session_id=f"{prefix}-naive-{session.id}",
            ).model_copy(update={"persona_id": mapping[session.persona_id]})
            for session in split
        ]
    groups = _keyboard_groups(split, mapping)
    return generate_keyboard_sessions(version, calibration, groups, rng, prefix=prefix)


def _pointer_persona_assignments(
    split: list[Session],
    prefix: str,
) -> dict[str, str]:
    persona_count = max(1, len({session.persona_id for session in split if session.persona_id}))
    ordered = sorted(split, key=lambda session: session.id)
    return {
        session.id: f"{prefix}-syn-{index % persona_count}"
        for index, session in enumerate(ordered)
    }


def _build_pointer_synthetic(
    split: list[Session],
    assignments: dict[str, str],
    version: str,
    calibration: PointerCalibration,
    rng: np.random.Generator,
    prefix: str,
) -> list[Session]:
    if version == "naive":
        return [
            linear_pointer_session(
                session,
                session_id=f"{prefix}-naive-{session.id}",
            ).model_copy(update={"persona_id": assignments[session.id]})
            for session in split
        ]

    scales_by_persona: dict[str, dict[str, float]] = {}
    if version == "v3":
        for syn_persona in sorted(set(assignments.values())):
            scales_by_persona[syn_persona] = sample_pointer_persona(calibration, rng)

    sessions: list[Session] = []
    for session in split:
        syn_persona = assignments[session.id]
        sessions.append(
            generate_pointer_session(
                session,
                version,
                calibration,
                rng,
                session_id=f"{prefix}-{version}-{session.id}",
                persona_id=syn_persona,
                persona_scales=scales_by_persona.get(syn_persona),
            )
        )
    return sessions


def _persona_identifiability(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> float:
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in frame.groupby("persona_id"):
        ordered = group.sort_values("session_id").reset_index(drop=True)
        if len(ordered) < 2:
            continue
        cut = max(1, int(len(ordered) * 0.6))
        train_parts.append(ordered.iloc[:cut])
        test_parts.append(ordered.iloc[cut:])
    if not train_parts or not test_parts:
        return float("nan")

    train = pd.concat(train_parts)
    test = pd.concat(test_parts)
    if test["persona_id"].nunique() < 2:
        return float("nan")

    model = HistGradientBoostingClassifier(random_state=0, max_iter=100, early_stopping=False)
    model.fit(train[list(feature_names)], train["persona_id"])
    prediction = model.predict(test[list(feature_names)])
    return float((prediction == test["persona_id"].to_numpy()).mean())


def _evaluate_version(
    human_train: list[Session],
    human_test: list[Session],
    synthetic_train: list[Session],
    synthetic_test: list[Session],
    feature_fn,
    feature_names: tuple[str, ...],
) -> dict:
    train_frame = pd.DataFrame(
        _feature_rows(human_train, feature_fn, 0)
        + _feature_rows(synthetic_train, feature_fn, 1)
    )
    test_frame = pd.DataFrame(
        _feature_rows(human_test, feature_fn, 0) + _feature_rows(synthetic_test, feature_fn, 1)
    )
    columns = list(feature_names)
    train_y = train_frame["label"].to_numpy(dtype=int)
    test_y = test_frame["label"].to_numpy(dtype=int)
    scores = fit_predict(train_frame[columns], train_y, test_frame[columns])

    human_rows = test_frame.loc[test_frame["label"] == 0]
    synthetic_rows = test_frame.loc[test_frame["label"] == 1]

    best_single = {"feature": "", "auc": 0.0}
    distances: list[dict] = []
    for name in columns:
        human_values = human_rows[name].dropna().to_numpy()
        synthetic_values = synthetic_rows[name].dropna().to_numpy()
        if human_values.size == 0 or synthetic_values.size == 0:
            continue
        single_y = np.concatenate([np.zeros(human_values.size), np.ones(synthetic_values.size)])
        single_scores = np.concatenate([human_values, synthetic_values])
        single_auc = compute_auc(single_y, single_scores)
        single_auc = max(single_auc, 1.0 - single_auc)
        if single_auc > best_single["auc"]:
            best_single = {"feature": name, "auc": float(single_auc)}

        distances.append(
            {
                "feature": name,
                "ks": ks_distance(human_values, synthetic_values),
                "wasserstein": wasserstein_distance(human_values, synthetic_values),
                "human_mean": float(np.mean(human_values)),
                "synthetic_mean": float(np.mean(synthetic_values)),
            }
        )
    distances.sort(key=lambda row: row["ks"], reverse=True)

    return {
        "metrics": {
            "auc": compute_auc(test_y, scores),
            "tpr_at_1pct_fpr": tpr_at_fpr(test_y, scores, 0.01),
            "eer": equal_error_rate(test_y, scores),
        },
        "counts": {
            "train_human": int((train_frame["label"] == 0).sum()),
            "train_synthetic": int((train_frame["label"] == 1).sum()),
            "test_human": int((test_frame["label"] == 0).sum()),
            "test_synthetic": int((test_frame["label"] == 1).sum()),
        },
        "best_single_feature": best_single,
        "synthetic_persona_accuracy": _persona_identifiability(synthetic_rows, feature_names),
        "top_features": distances[:12],
    }


def run_keyboard(rng: np.random.Generator) -> dict:
    humans = list(
        iter_killourhy_sessions(
            RAW / "DSL-StrongPasswordData.csv",
            limit_per_subject=KEYBOARD_LIMIT_PER_SUBJECT,
        )
    )
    train, test = _split_by_persona(humans)
    calibration = calibrate_keyboard(train)
    map_train = _synthetic_persona_map(train)
    map_test = _synthetic_persona_map(test)

    human_test_frame = pd.DataFrame(_feature_rows(test, keyboard_features, 0))
    versions: dict[str, dict] = {}
    for version in VERSIONS:
        synthetic_train = _build_keyboard_synthetic(
            train, map_train, version, calibration, rng, "train"
        )
        synthetic_test = _build_keyboard_synthetic(
            test, map_test, version, calibration, rng, "test"
        )
        versions[version] = _evaluate_version(
            train,
            test,
            synthetic_train,
            synthetic_test,
            keyboard_features,
            KEYBOARD_FEATURE_NAMES,
        )

    test_persona_count = len({session.persona_id for session in test if session.persona_id})
    return {
        "dataset": "Killourhy & Maxion (CMU) fixed-password keystrokes",
        "n_human_train": len(train),
        "n_human_test": len(test),
        "personas_train": len({session.persona_id for session in train}),
        "personas_test": test_persona_count,
        "chance_persona_accuracy": 1.0 / test_persona_count,
        "human_persona_accuracy": _persona_identifiability(
            human_test_frame, KEYBOARD_FEATURE_NAMES
        ),
        "versions": versions,
    }


def run_pointer(rng: np.random.Generator) -> dict:
    humans = list(
        iter_balabit_strokes(
            RAW / "balabit-mouse-dynamics",
            split="training",
            per_user=POINTER_PER_USER,
            max_events=POINTER_MAX_EVENTS,
            pause_ms=POINTER_PAUSE_MS,
            min_points=POINTER_MIN_POINTS,
        )
    )
    train, test = _split_by_persona(humans)
    calibration = calibrate_pointer(train)
    map_train = _pointer_persona_assignments(train, "train")
    map_test = _pointer_persona_assignments(test, "test")

    human_test_frame = pd.DataFrame(_feature_rows(test, pointer_features, 0))
    versions: dict[str, dict] = {}
    for version in VERSIONS:
        synthetic_train = _build_pointer_synthetic(
            train, map_train, version, calibration, rng, "train"
        )
        synthetic_test = _build_pointer_synthetic(
            test, map_test, version, calibration, rng, "test"
        )
        versions[version] = _evaluate_version(
            train,
            test,
            synthetic_train,
            synthetic_test,
            pointer_features,
            POINTER_FEATURE_NAMES,
        )

    test_persona_count = len({session.persona_id for session in test if session.persona_id})
    return {
        "dataset": "Balabit Mouse Dynamics Challenge (pointer strokes)",
        "n_human_train": len(train),
        "n_human_test": len(test),
        "personas_train": len({session.persona_id for session in train}),
        "personas_test": test_persona_count,
        "chance_persona_accuracy": 1.0 / test_persona_count if test_persona_count else float("nan"),
        "human_persona_accuracy": _persona_identifiability(
            human_test_frame, POINTER_FEATURE_NAMES
        ),
        "versions": versions,
    }


def render_markdown(results: dict[str, dict]) -> str:
    lines = [
        "# Behavior-model robustness sweep",
        "",
        "For each modality, human sessions are split by persona (every 4th persona held out).",
        "Synthetic sessions for each model version are generated from parameters calibrated on the training personas only.",
        "Detector: HistGradientBoostingClassifier, trained per version on human-train + synthetic-train and evaluated on held-out human-test + synthetic-test.",
        "Positive class = synthetic. Persona identifiability: can a classifier recover the persona id from session features? Chance = 1 / number of test personas.",
        "",
    ]

    for modality, result in results.items():
        lines.extend(
            [
                f"## {modality.capitalize()}",
                "",
                f"- Dataset: {result['dataset']}",
                (
                    f"- Human train/test sessions: {result['n_human_train']}/{result['n_human_test']} "
                    f"across {result['personas_train']}/{result['personas_test']} personas"
                ),
                (
                    f"- Chance persona accuracy: {result['chance_persona_accuracy']:.3f}; "
                    f"human persona accuracy: {result['human_persona_accuracy']:.3f}"
                ),
                "",
                "| Model | AUC | TPR@1%FPR | EER | Best single-feature AUC | Synthetic persona acc |",
                "|---|---|---|---|---|---|",
            ]
        )
        for version in VERSIONS:
            item = result["versions"][version]
            metrics = item["metrics"]
            best = item["best_single_feature"]
            lines.append(
                f"| {version} | {metrics['auc']:.4f} | {metrics['tpr_at_1pct_fpr']:.4f} | "
                f"{metrics['eer']:.4f} | {best['auc']:.4f} (`{best['feature']}`) | "
                f"{item['synthetic_persona_accuracy']:.3f} |"
            )
        lines.extend(
            [
                "",
                "Top features by KS distance, held-out test split:",
                "",
                "| Model | Top features (KS) |",
                "|---|---|",
            ]
        )
        for version in VERSIONS:
            top = result["versions"][version]["top_features"][:6]
            cells = ", ".join(f"`{row['feature']}` ({row['ks']:.3f})" for row in top)
            lines.append(f"| {version} | {cells} |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    rng = np.random.default_rng(20261226)
    results = {"keyboard": run_keyboard(rng), "pointer": run_pointer(rng)}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
    (REPORTS / "sweep.md").write_text(render_markdown(results))
    for modality, result in results.items():
        summary = " ".join(
            f"{version}:AUC={result['versions'][version]['metrics']['auc']:.3f}"
            for version in VERSIONS
        )
        print(f"{modality}: {summary}")
    print(f"report: {REPORTS / 'sweep.md'}")


if __name__ == "__main__":
    main()
