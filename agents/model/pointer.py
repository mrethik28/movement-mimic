from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from schema.models import PointerEvent, Session, SessionEvent

MODEL_CREATED_AT = "2026-12-26T00:00:00.000Z"
TASK_ID = "rdp-pointer-stroke"


@dataclass
class PointerCalibration:
    lateral_ratios: np.ndarray
    jitter_rms: np.ndarray
    backtrack_ratios: np.ndarray
    persona_lateral_log_mu: float
    persona_lateral_log_sd: float
    persona_jitter_log_mu: float
    persona_jitter_log_sd: float
    persona_backtrack_log_mu: float
    persona_backtrack_log_sd: float


def minimum_jerk(fraction: np.ndarray) -> np.ndarray:
    clipped = np.clip(fraction, 0.0, 1.0)
    return 10.0 * clipped**3 - 15.0 * clipped**4 + 6.0 * clipped**5


def _stroke_stats(points: list[PointerEvent]) -> dict[str, float] | None:
    if len(points) < 3:
        return None
    x = np.array([point.x for point in points], dtype=float)
    y = np.array([point.y for point in points], dtype=float)
    displacement = math.hypot(x[-1] - x[0], y[-1] - y[0])
    if displacement <= 1.0:
        return None

    ux = (x[-1] - x[0]) / displacement
    uy = (y[-1] - y[0]) / displacement
    perpendicular = np.abs((x - x[0]) * (-uy) + (y - y[0]) * ux)
    lateral_ratio = float(perpendicular.max() / displacement)

    rx = x[1:-1] - (x[:-2] + x[2:]) / 2.0
    ry = y[1:-1] - (y[:-2] + y[2:]) / 2.0
    jitter_rms = float(np.sqrt(np.mean(rx * rx + ry * ry)))

    projection = ((x - x[0]) * ux + (y - y[0]) * uy) / displacement
    backward = float(np.maximum(0.0, -np.diff(projection)).sum())
    backtrack_ratio = float(min(backward, 0.5))

    return {"lateral": lateral_ratio, "jitter": jitter_rms, "backtrack": backtrack_ratio}


def calibrate_pointer(training: Sequence[Session]) -> PointerCalibration:
    laterals: list[float] = []
    jitters: list[float] = []
    backtracks: list[float] = []
    persona_laterals: dict[str, list[float]] = {}
    persona_jitters: dict[str, list[float]] = {}
    persona_backtracks: dict[str, list[float]] = {}

    for session in training:
        points = [event for event in session.events if event.kind == "pointer"]
        stats = _stroke_stats(points)
        if stats is None:
            continue
        laterals.append(stats["lateral"])
        jitters.append(stats["jitter"])
        backtracks.append(stats["backtrack"])
        persona = session.persona_id or "unknown"
        persona_laterals.setdefault(persona, []).append(stats["lateral"])
        persona_jitters.setdefault(persona, []).append(stats["jitter"])
        persona_backtracks.setdefault(persona, []).append(stats["backtrack"])

    if not laterals:
        raise ValueError("no usable training strokes for pointer calibration")

    lateral_arr = np.asarray(laterals, dtype=float)
    jitter_arr = np.asarray(jitters, dtype=float)
    backtrack_arr = np.asarray(backtracks, dtype=float)

    def _persona_log_stats(
        groups: dict[str, list[float]],
        reference: float,
    ) -> tuple[float, float]:
        values: list[float] = []
        for items in groups.values():
            if len(items) < 2:
                continue
            median = max(float(np.median(items)), 1e-6)
            values.append(math.log(median / reference))
        if len(values) < 2:
            return 0.0, 0.25
        return float(np.mean(values)), max(float(np.std(values)), 0.05)

    lateral_ref = max(float(np.median(lateral_arr)), 1e-6)
    jitter_ref = max(float(np.median(jitter_arr)), 1e-6)
    backtrack_ref = max(float(np.median(backtrack_arr)), 1e-6)

    lateral_mu, lateral_sd = _persona_log_stats(persona_laterals, lateral_ref)
    jitter_mu, jitter_sd = _persona_log_stats(persona_jitters, jitter_ref)
    backtrack_mu, backtrack_sd = _persona_log_stats(persona_backtracks, backtrack_ref)

    return PointerCalibration(
        lateral_ratios=lateral_arr,
        jitter_rms=jitter_arr,
        backtrack_ratios=backtrack_arr,
        persona_lateral_log_mu=lateral_mu,
        persona_lateral_log_sd=lateral_sd,
        persona_jitter_log_mu=jitter_mu,
        persona_jitter_log_sd=jitter_sd,
        persona_backtrack_log_mu=backtrack_mu,
        persona_backtrack_log_sd=backtrack_sd,
    )


def sample_pointer_persona(
    calibration: PointerCalibration,
    rng: np.random.Generator,
) -> dict[str, float]:
    def _multiplier(mu: float, sd: float) -> float:
        return float(np.clip(math.exp(float(rng.normal(mu, sd))), 0.25, 4.0))

    return {
        "lateral": _multiplier(
            calibration.persona_lateral_log_mu, calibration.persona_lateral_log_sd
        ),
        "jitter": _multiplier(calibration.persona_jitter_log_mu, calibration.persona_jitter_log_sd),
        "backtrack": _multiplier(
            calibration.persona_backtrack_log_mu, calibration.persona_backtrack_log_sd
        ),
    }


def generate_pointer_session(
    template: Session,
    version: str,
    calibration: PointerCalibration,
    rng: np.random.Generator,
    *,
    session_id: str,
    persona_id: str | None = None,
    persona_scales: dict[str, float] | None = None,
) -> Session:
    if version not in ("v1", "v2", "v3"):
        raise ValueError(f"unknown pointer model version: {version}")

    pointers = [event for event in template.events if event.kind == "pointer"]
    if len(pointers) < 2:
        raise ValueError(f"template {template.id} has fewer than two pointer events")

    x0, y0 = pointers[0].x, pointers[0].y
    x1, y1 = pointers[-1].x, pointers[-1].y
    t = np.array([point.t_ms for point in pointers], dtype=float)
    span = float(t[-1] - t[0])
    if span > 0:
        fractions = (t - t[0]) / span
    else:
        fractions = np.linspace(0.0, 1.0, len(pointers))
    progress = minimum_jerk(fractions)

    lateral_ratio = 0.0
    jitter_sigma = 0.0
    backtrack_ratio = 0.0
    if version in ("v2", "v3"):
        lateral_ratio = float(calibration.lateral_ratios[rng.integers(len(calibration.lateral_ratios))])
        jitter_rms = float(calibration.jitter_rms[rng.integers(len(calibration.jitter_rms))])
        backtrack_ratio = float(
            calibration.backtrack_ratios[rng.integers(len(calibration.backtrack_ratios))]
        )
        if version == "v3" and persona_scales is not None:
            lateral_ratio *= persona_scales.get("lateral", 1.0)
            jitter_rms *= persona_scales.get("jitter", 1.0)
            backtrack_ratio *= persona_scales.get("backtrack", 1.0)
        lateral_ratio = float(np.clip(lateral_ratio, 0.0, 2.0))
        backtrack_ratio = float(np.clip(backtrack_ratio, 0.0, 0.5))
        jitter_rms = float(max(jitter_rms, 0.0))
        jitter_sigma = jitter_rms / math.sqrt(1.5)

    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length > 0.0:
        ux = dx / length
        uy = dy / length
        effective = progress + backtrack_ratio * np.sin(2.0 * np.pi * progress)
        lateral_shape = lateral_ratio * length * np.sin(np.pi * progress)
        xs = x0 + effective * dx + lateral_shape * (-uy)
        ys = y0 + effective * dy + lateral_shape * ux
    else:
        xs = np.full(len(pointers), x0, dtype=float)
        ys = np.full(len(pointers), y0, dtype=float)

    if jitter_sigma > 0.0 and len(pointers) > 2:
        noise_x = rng.normal(0.0, jitter_sigma, len(pointers))
        noise_y = rng.normal(0.0, jitter_sigma, len(pointers))
        noise_x[0] = 0.0
        noise_x[-1] = 0.0
        noise_y[0] = 0.0
        noise_y[-1] = 0.0
        xs = xs + noise_x
        ys = ys + noise_y

    events: list[SessionEvent] = [
        PointerEvent(
            t_ms=float(point.t_ms),
            kind="pointer",
            x=float(x),
            y=float(y),
            buttons=0,
        )
        for point, x, y in zip(pointers, xs, ys)
    ]

    return Session(
        schema_version="0.1.0",
        id=session_id,
        label="synthetic",
        source=f"model-pointer-{version}",
        persona_id=persona_id if persona_id is not None else template.persona_id,
        task_id=TASK_ID,
        created_at=MODEL_CREATED_AT,
        viewport=None,
        metadata={
            "model": version,
            "modality": "pointer",
            "template_session_id": template.id,
            "lateral_ratio": lateral_ratio,
            "jitter_sigma": jitter_sigma,
            "backtrack_ratio": backtrack_ratio,
        },
        events=events,
    )
