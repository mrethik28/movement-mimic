from __future__ import annotations

import math

import numpy as np

from agents.model.keyboard import calibrate_keyboard, generate_keyboard_sessions
from agents.model.pointer import (
    calibrate_pointer,
    generate_pointer_session,
    minimum_jerk,
    sample_pointer_persona,
)
from detectors.features import keyboard_features, pointer_features
from schema.models import KeyEvent, PointerEvent, Session


def _keyboard_session(index: int) -> Session:
    rng = np.random.default_rng(index)
    keys = ["a", "b", "c", "d"]
    cursor = 0.0
    events = []
    for key in keys:
        dwell = float(rng.uniform(50.0, 120.0))
        dd = float(rng.uniform(150.0, 320.0))
        events.append(KeyEvent(t_ms=cursor, kind="key", key=key, phase="down"))
        events.append(KeyEvent(t_ms=cursor + dwell, kind="key", key=key, phase="up"))
        cursor += dd
    events.sort(key=lambda event: event.t_ms)
    return Session(
        schema_version="0.1.0",
        id=f"kb-{index}",
        label="human",
        source="test",
        persona_id=f"p{index % 3}",
        task_id="fixed-password",
        created_at="2026-01-01T00:00:00.000Z",
        events=events,
    )


def _pointer_stroke(index: int) -> Session:
    rng = np.random.default_rng(index + 100)
    t = np.linspace(0.0, 300.0, 8)
    progress = minimum_jerk(t / 300.0)
    lateral = rng.uniform(5.0, 25.0)
    x = progress * 200.0 + np.sin(progress * math.pi) * lateral + rng.normal(0.0, 2.0, 8)
    y = progress * 100.0 + rng.normal(0.0, 2.0, 8)
    events = [
        PointerEvent(t_ms=float(ti), kind="pointer", x=float(xi), y=float(yi), buttons=0)
        for ti, xi, yi in zip(t, x, y)
    ]
    return Session(
        schema_version="0.1.0",
        id=f"stroke-{index}",
        label="human",
        source="test",
        persona_id=f"p{index % 3}",
        task_id="stroke",
        created_at="2026-01-01T00:00:00.000Z",
        events=events,
    )


def test_minimum_jerk_endpoints_and_monotonicity():
    fractions = np.linspace(0.0, 1.0, 21)
    progress = minimum_jerk(fractions)
    assert progress[0] == 0.0
    assert math.isclose(progress[-1], 1.0)
    assert np.all(np.diff(progress) >= -1e-12)


def test_keyboard_models_generate_structured_sessions():
    training = [_keyboard_session(index) for index in range(9)]
    calibration = calibrate_keyboard(training)
    assert calibration.keys == ("a", "b", "c", "d")

    rng = np.random.default_rng(7)
    for version in ("v1", "v2", "v3"):
        sessions = generate_keyboard_sessions(
            version, calibration, [("syn-0", 2), ("syn-1", 2)], rng, prefix="test"
        )
        assert len(sessions) == 4
        for session in sessions:
            assert session.label == "synthetic"
            assert len(session.events) == 8
            features = keyboard_features(session)
            assert features["n_keys"] == 4.0
            assert math.isfinite(features["dwell_mean_ms"])
            assert math.isfinite(features["down_down_mean_ms"])


def test_pointer_models_get_closer_to_human_strokes():
    training = [_pointer_stroke(index) for index in range(6)]
    calibration = calibrate_pointer(training)
    template = _pointer_stroke(99)
    rng = np.random.default_rng(11)

    v1 = generate_pointer_session(
        template, "v1", calibration, rng, session_id="v1", persona_id="syn-0"
    )
    v1_features = pointer_features(v1)
    assert v1.label == "synthetic"
    assert len(v1.events) == len(template.events)
    assert v1_features["path_efficiency"] == 1.0
    assert math.isclose(v1_features["mean_abs_turning_deg"], 0.0, abs_tol=1e-5)

    scales = sample_pointer_persona(calibration, rng)
    v3 = generate_pointer_session(
        template,
        "v3",
        calibration,
        rng,
        session_id="v3",
        persona_id="syn-0",
        persona_scales=scales,
    )
    v3_features = pointer_features(v3)
    assert v3_features["mean_abs_turning_deg"] > 0.0
    assert v3_features["path_efficiency"] < 1.0
