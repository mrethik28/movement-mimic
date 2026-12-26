from __future__ import annotations

import math

import numpy as np

from schema.models import Session

POINTER_FEATURE_NAMES = (
    "n_pointer_samples",
    "duration_ms",
    "path_length_px",
    "displacement_px",
    "path_efficiency",
    "mean_speed_px_s",
    "speed_std_px_s",
    "speed_cv",
    "mean_abs_turning_deg",
    "turning_std_deg",
    "mean_abs_accel_px_s2",
    "pause_fraction",
    "max_pause_ms",
    "interval_mean_ms",
    "interval_cv",
)

KEYBOARD_MAX_KEYS = 11

KEYBOARD_AGGREGATE_FEATURE_NAMES = (
    "n_keys",
    "total_duration_ms",
    "keys_per_second",
    "dwell_mean_ms",
    "dwell_std_ms",
    "dwell_cv",
    "dwell_min_ms",
    "dwell_max_ms",
    "dwell_near_constant",
    "flight_mean_ms",
    "flight_std_ms",
    "flight_cv",
    "flight_min_ms",
    "flight_max_ms",
    "flight_near_constant",
    "down_down_mean_ms",
    "down_down_std_ms",
    "down_down_cv",
    "dwell_flight_corr",
)

KEYBOARD_POSITION_FEATURE_NAMES = tuple(
    [f"dwell_ms_pos{index}" for index in range(KEYBOARD_MAX_KEYS)]
    + [f"down_down_ms_pos{index}" for index in range(1, KEYBOARD_MAX_KEYS)]
)

KEYBOARD_FEATURE_NAMES = (
    *KEYBOARD_AGGREGATE_FEATURE_NAMES,
    *KEYBOARD_POSITION_FEATURE_NAMES,
)


def pointer_features(session: Session) -> dict[str, float]:
    points = [event for event in session.events if event.kind == "pointer"]
    if len(points) < 2:
        return {name: float("nan") for name in POINTER_FEATURE_NAMES}

    t = np.array([event.t_ms for event in points], dtype=float)
    x = np.array([event.x for event in points], dtype=float)
    y = np.array([event.y for event in points], dtype=float)

    dt_ms = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)
    step = np.hypot(dx, dy)

    duration_ms = float(t[-1] - t[0])
    path_length = float(step.sum())
    displacement = float(math.hypot(x[-1] - x[0], y[-1] - y[0]))
    path_efficiency = float(min(1.0, displacement / path_length)) if path_length > 0 else 0.0

    valid = dt_ms > 0
    speeds = step[valid] / (dt_ms[valid] / 1000.0)
    mean_speed = float(speeds.mean()) if speeds.size else 0.0
    speed_std = float(speeds.std()) if speeds.size else 0.0
    speed_cv = speed_std / mean_speed if mean_speed > 0 else 0.0

    turning: list[float] = []
    for i in range(1, len(step)):
        if step[i - 1] > 1e-9 and step[i] > 1e-9:
            cosine = (dx[i - 1] * dx[i] + dy[i - 1] * dy[i]) / (step[i - 1] * step[i])
            turning.append(math.degrees(math.acos(max(-1.0, min(1.0, float(cosine))))))
    turning_arr = np.asarray(turning, dtype=float)
    mean_turn = float(turning_arr.mean()) if turning_arr.size else 0.0
    turn_std = float(turning_arr.std()) if turning_arr.size else 0.0

    accel: list[float] = []
    for i in range(1, len(step)):
        if dt_ms[i - 1] > 0 and dt_ms[i] > 0:
            previous_speed = step[i - 1] / (dt_ms[i - 1] / 1000.0)
            current_speed = step[i] / (dt_ms[i] / 1000.0)
            midpoint_dt_s = (dt_ms[i - 1] + dt_ms[i]) / 2000.0
            accel.append(abs(current_speed - previous_speed) / midpoint_dt_s)
    accel_arr = np.asarray(accel, dtype=float)
    mean_abs_accel = float(accel_arr.mean()) if accel_arr.size else 0.0

    interval_mean = float(dt_ms.mean()) if dt_ms.size else 0.0
    interval_std = float(dt_ms.std()) if dt_ms.size else 0.0
    interval_cv = interval_std / interval_mean if interval_mean > 0 else 0.0

    return {
        "n_pointer_samples": float(len(points)),
        "duration_ms": duration_ms,
        "path_length_px": path_length,
        "displacement_px": displacement,
        "path_efficiency": path_efficiency,
        "mean_speed_px_s": mean_speed,
        "speed_std_px_s": speed_std,
        "speed_cv": speed_cv,
        "mean_abs_turning_deg": mean_turn,
        "turning_std_deg": turn_std,
        "mean_abs_accel_px_s2": mean_abs_accel,
        "pause_fraction": float((dt_ms > 250).mean()) if dt_ms.size else 0.0,
        "max_pause_ms": float(dt_ms.max()) if dt_ms.size else 0.0,
        "interval_mean_ms": interval_mean,
        "interval_cv": interval_cv,
    }


def collect_key_presses(session: Session) -> list[tuple[str, float, float]]:
    active: dict[str, float] = {}
    presses: list[tuple[str, float, float]] = []
    for event in session.events:
        if event.kind != "key":
            continue
        if event.phase == "down":
            active[event.key] = event.t_ms
        else:
            down_ms = active.pop(event.key, None)
            if down_ms is not None and event.t_ms >= down_ms:
                presses.append((event.key, down_ms, event.t_ms))
    presses.sort(key=lambda press: press[1])
    return presses


def _summary(values: np.ndarray) -> tuple[float, float, float, float, float]:
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    mean = float(values.mean())
    std = float(values.std())
    cv = std / mean if mean != 0 else float("nan")
    return mean, std, cv, float(values.min()), float(values.max())


def _near_constant(values: np.ndarray, tolerance_ms: float = 1.0) -> float:
    if values.size == 0:
        return float("nan")
    return float((np.abs(values - values.mean()) <= tolerance_ms).mean())


def keyboard_features(session: Session) -> dict[str, float]:
    presses = collect_key_presses(session)
    if not presses:
        return {name: float("nan") for name in KEYBOARD_FEATURE_NAMES}

    downs = np.array([down for _, down, _ in presses], dtype=float)
    ups = np.array([up for _, _, up in presses], dtype=float)
    dwell = ups - downs
    flight = downs[1:] - ups[:-1]
    down_down = np.diff(downs)
    total_ms = float(ups[-1] - downs[0])

    d_mean, d_std, d_cv, d_min, d_max = _summary(dwell)
    f_mean, f_std, f_cv, f_min, f_max = _summary(flight)
    dd_mean, dd_std, dd_cv, _, _ = _summary(down_down)

    corr = float("nan")
    if dwell.size >= 2 and flight.size >= 1 and dwell[:-1].std() > 0 and flight.std() > 0:
        corr = float(np.corrcoef(dwell[:-1], flight)[0, 1])

    features: dict[str, float] = {
        "n_keys": float(len(presses)),
        "total_duration_ms": total_ms,
        "keys_per_second": len(presses) / (total_ms / 1000.0) if total_ms > 0 else float("nan"),
        "dwell_mean_ms": d_mean,
        "dwell_std_ms": d_std,
        "dwell_cv": d_cv,
        "dwell_min_ms": d_min,
        "dwell_max_ms": d_max,
        "dwell_near_constant": _near_constant(dwell),
        "flight_mean_ms": f_mean,
        "flight_std_ms": f_std,
        "flight_cv": f_cv,
        "flight_min_ms": f_min,
        "flight_max_ms": f_max,
        "flight_near_constant": _near_constant(flight),
        "down_down_mean_ms": dd_mean,
        "down_down_std_ms": dd_std,
        "down_down_cv": dd_cv,
        "dwell_flight_corr": corr,
    }

    for index in range(KEYBOARD_MAX_KEYS):
        features[f"dwell_ms_pos{index}"] = (
            float(dwell[index]) if index < dwell.size else float("nan")
        )
    for index in range(1, KEYBOARD_MAX_KEYS):
        features[f"down_down_ms_pos{index}"] = (
            float(down_down[index - 1]) if index - 1 < down_down.size else float("nan")
        )

    return features
