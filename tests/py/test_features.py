from __future__ import annotations

import math

from agents.naive_synthetic import constant_keyboard_session, linear_pointer_session
from detectors.features import keyboard_features, pointer_features
from schema.models import KeyEvent, PointerEvent, Session


def _pointer_session(points: list[tuple[float, float, float]]) -> Session:
    events = [
        PointerEvent(t_ms=t_ms, kind="pointer", x=x, y=y, buttons=0)
        for t_ms, x, y in points
    ]
    return Session(
        schema_version="0.1.0",
        id="pointer-test",
        label="human",
        source="test",
        persona_id="p1",
        task_id="t1",
        created_at="2026-01-01T00:00:00.000Z",
        events=events,
    )


def _keyboard_session(timings: list[tuple[float, float]]) -> Session:
    events = []
    for key, (down_ms, up_ms) in zip(["a", "b", "c", "d"], timings):
        events.append(KeyEvent(t_ms=down_ms, kind="key", key=key, phase="down"))
        events.append(KeyEvent(t_ms=up_ms, kind="key", key=key, phase="up"))
    return Session(
        schema_version="0.1.0",
        id="keyboard-test",
        label="human",
        source="test",
        persona_id="p1",
        task_id="t1",
        created_at="2026-01-01T00:00:00.000Z",
        events=events,
    )


def test_pointer_features_separate_straight_and_curved_paths():
    straight = _pointer_session([(0, 0, 0), (16, 10, 0), (32, 20, 0), (48, 30, 0)])
    curved = _pointer_session([(0, 0, 0), (16, 30, 0), (32, 0, 30), (48, 30, 60)])

    straight_features = pointer_features(straight)
    curved_features = pointer_features(curved)

    assert straight_features["path_efficiency"] == 1.0
    assert straight_features["mean_abs_turning_deg"] == 0.0
    assert straight_features["speed_cv"] == 0.0
    assert curved_features["path_efficiency"] < 1.0
    assert curved_features["mean_abs_turning_deg"] > 0.0
    assert curved_features["speed_std_px_s"] > 0.0


def test_keyboard_features_separate_constant_and_variable_timing():
    constant_timings = [(0, 30), (90, 120), (180, 210), (270, 300)]
    variable_timings = [(0, 20), (55, 135), (220, 240), (355, 410)]

    constant_features = keyboard_features(_keyboard_session(constant_timings))
    variable_features = keyboard_features(_keyboard_session(variable_timings))

    assert constant_features["dwell_cv"] == 0.0
    assert constant_features["flight_cv"] == 0.0
    assert constant_features["dwell_near_constant"] == 1.0
    assert constant_features["flight_near_constant"] == 1.0
    assert variable_features["dwell_std_ms"] > 0.0
    assert variable_features["flight_cv"] > 0.0
    assert variable_features["flight_near_constant"] < 1.0


def test_naive_generators_are_straight_and_constant():
    template_pointer = _pointer_session(
        [(0, 0, 0), (10, 50, 10), (20, 60, 30), (30, 20, 20), (40, 100, 0)]
    )
    naive_pointer = linear_pointer_session(template_pointer)
    features = pointer_features(naive_pointer)
    assert naive_pointer.label == "synthetic"
    assert features["path_efficiency"] == 1.0
    assert features["mean_abs_turning_deg"] == 0.0
    assert math.isclose(features["speed_cv"], 0.0, abs_tol=1e-9)
    assert math.isclose(features["displacement_px"], math.hypot(100, 0))

    template_keyboard = _keyboard_session([(0, 20), (55, 135), (220, 240), (355, 410)])
    naive_keyboard = constant_keyboard_session(template_keyboard)
    naive_features = keyboard_features(naive_keyboard)
    assert naive_keyboard.label == "synthetic"
    assert naive_features["dwell_cv"] == 0.0
    assert naive_features["flight_cv"] == 0.0
    assert naive_features["n_keys"] == 4.0
