from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from detectors.features import collect_key_presses
from schema.models import KeyEvent, Session, SessionEvent

MODEL_CREATED_AT = "2026-12-26T00:00:00.000Z"
TASK_ID = "fixed-password-tie5Roanl"


@dataclass
class KeyboardCalibration:
    keys: tuple[str, ...]
    dwell_log_mu: float
    dwell_log_sigma: float
    dd_log_mu: float
    dd_log_sigma: float
    dwell_pos_mu: np.ndarray
    dwell_pos_sigma: np.ndarray
    dd_pos_mu: np.ndarray
    dd_pos_sigma: np.ndarray
    dwell_pos_offset: np.ndarray
    dd_pos_offset: np.ndarray
    residual_corr: float
    persona_dwell_mu: tuple[float, float]
    persona_dwell_sigma: tuple[float, float]
    persona_dd_mu: tuple[float, float]
    persona_dd_sigma: tuple[float, float]
    dwell_clip: tuple[float, float]
    dd_clip: tuple[float, float]


def calibrate_keyboard(training: Sequence[Session]) -> KeyboardCalibration:
    dwell_rows: list[np.ndarray] = []
    dd_rows: list[np.ndarray] = []
    keys_ref: list[str] | None = None
    persona_dwell: dict[str, list[np.ndarray]] = {}
    persona_dd: dict[str, list[np.ndarray]] = {}

    for session in training:
        presses = collect_key_presses(session)
        if len(presses) < 2:
            continue
        keys = [key for key, _, _ in presses]
        if keys_ref is None:
            keys_ref = keys
        if keys != keys_ref:
            continue
        dwell = np.array([up - down for _, down, up in presses], dtype=float)
        downs = np.array([down for _, down, _ in presses], dtype=float)
        dd = np.diff(downs)
        dwell_rows.append(dwell)
        dd_rows.append(dd)
        persona = session.persona_id or "unknown"
        persona_dwell.setdefault(persona, []).append(dwell)
        persona_dd.setdefault(persona, []).append(dd)

    if keys_ref is None or not dwell_rows:
        raise ValueError("no usable training sessions for keyboard calibration")

    dwell_matrix = np.stack(dwell_rows)
    dd_matrix = np.stack(dd_rows)
    dwell_log = np.log(np.clip(dwell_matrix, 1e-3, None))
    dd_log = np.log(np.clip(dd_matrix, 1e-3, None))

    dwell_log_mu = float(dwell_log.mean())
    dwell_log_sigma = max(float(dwell_log.std()), 1e-3)
    dd_log_mu = float(dd_log.mean())
    dd_log_sigma = max(float(dd_log.std()), 1e-3)
    dwell_pos_mu = dwell_log.mean(axis=0)
    dwell_pos_sigma = np.maximum(dwell_log.std(axis=0), 1e-3)
    dd_pos_mu = dd_log.mean(axis=0)
    dd_pos_sigma = np.maximum(dd_log.std(axis=0), 1e-3)

    dwell_residual = dwell_log - dwell_pos_mu
    dd_residual = dd_log - dd_pos_mu
    paired = min(dwell_residual.shape[1] - 1, dd_residual.shape[1])
    rho = 0.0
    if paired > 0:
        rho = float(
            np.corrcoef(
                dwell_residual[:, :paired].ravel(),
                dd_residual[:, :paired].ravel(),
            )[0, 1]
        )
    if not np.isfinite(rho):
        rho = 0.0
    rho = float(np.clip(rho, -0.95, 0.95))

    def _persona_stats(
        groups: dict[str, list[np.ndarray]],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        means: list[float] = []
        sigmas: list[float] = []
        for rows in groups.values():
            if not rows:
                continue
            logged = np.log(np.clip(np.stack(rows), 1e-3, None))
            means.append(float(logged.mean()))
            sigmas.append(max(float(logged.std()), 1e-3))
        if not means:
            return (0.0, 1.0), (0.0, 1.0)
        mu_mean = float(np.mean(means))
        mu_sd = max(float(np.std(means)), 1e-3)
        sigma_mean = float(np.mean(sigmas))
        sigma_sd = max(float(np.std(sigmas)), 1e-3)
        return (mu_mean, mu_sd), (sigma_mean, sigma_sd)

    persona_dwell_mu, persona_dwell_sigma = _persona_stats(persona_dwell)
    persona_dd_mu, persona_dd_sigma = _persona_stats(persona_dd)

    return KeyboardCalibration(
        keys=tuple(keys_ref),
        dwell_log_mu=dwell_log_mu,
        dwell_log_sigma=dwell_log_sigma,
        dd_log_mu=dd_log_mu,
        dd_log_sigma=dd_log_sigma,
        dwell_pos_mu=dwell_pos_mu,
        dwell_pos_sigma=dwell_pos_sigma,
        dd_pos_mu=dd_pos_mu,
        dd_pos_sigma=dd_pos_sigma,
        dwell_pos_offset=dwell_pos_mu - dwell_log_mu,
        dd_pos_offset=dd_pos_mu - dd_log_mu,
        residual_corr=rho,
        persona_dwell_mu=persona_dwell_mu,
        persona_dwell_sigma=persona_dwell_sigma,
        persona_dd_mu=persona_dd_mu,
        persona_dd_sigma=persona_dd_sigma,
        dwell_clip=(1.0, max(1000.0, float(dwell_matrix.max()) * 1.5)),
        dd_clip=(1.0, max(30000.0, float(dd_matrix.max()) * 1.5)),
    )


def sample_keyboard_persona(
    calibration: KeyboardCalibration,
    rng: np.random.Generator,
) -> dict[str, float]:
    dwell_mu = float(rng.normal(*calibration.persona_dwell_mu))
    dwell_sigma = max(float(rng.normal(*calibration.persona_dwell_sigma)), 0.05)
    dd_mu = float(rng.normal(*calibration.persona_dd_mu))
    dd_sigma = max(float(rng.normal(*calibration.persona_dd_sigma)), 0.05)
    return {
        "dwell_mu": dwell_mu,
        "dwell_sigma": dwell_sigma,
        "dd_mu": dd_mu,
        "dd_sigma": dd_sigma,
    }


def _correlated_residuals(
    rng: np.random.Generator,
    rho: float,
    count: int,
    n_keys: int,
) -> tuple[np.ndarray, np.ndarray]:
    z_dwell = rng.standard_normal((count, n_keys))
    if n_keys <= 1:
        return z_dwell, np.empty((count, 0))
    independent = rng.standard_normal((count, n_keys - 1))
    z_dd = rho * z_dwell[:, : n_keys - 1] + np.sqrt(max(1.0 - rho * rho, 0.0)) * independent
    return z_dwell, z_dd


def _sample_timings(
    calibration: KeyboardCalibration,
    rng: np.random.Generator,
    count: int,
    version: str,
    persona: dict[str, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    n_keys = len(calibration.keys)
    if version == "v1":
        log_dwell = calibration.dwell_log_mu + calibration.dwell_log_sigma * rng.standard_normal(
            (count, n_keys)
        )
        log_dd = calibration.dd_log_mu + calibration.dd_log_sigma * rng.standard_normal(
            (count, n_keys - 1)
        )
    elif version == "v2":
        z_dwell, z_dd = _correlated_residuals(rng, calibration.residual_corr, count, n_keys)
        log_dwell = calibration.dwell_pos_mu + calibration.dwell_pos_sigma * z_dwell
        log_dd = calibration.dd_pos_mu + calibration.dd_pos_sigma * z_dd
    elif version == "v3":
        if persona is None:
            raise ValueError("v3 keyboard generation requires persona parameters")
        z_dwell, z_dd = _correlated_residuals(rng, calibration.residual_corr, count, n_keys)
        log_dwell = (
            persona["dwell_mu"] + calibration.dwell_pos_offset + persona["dwell_sigma"] * z_dwell
        )
        log_dd = persona["dd_mu"] + calibration.dd_pos_offset + persona["dd_sigma"] * z_dd
    else:
        raise ValueError(f"unknown keyboard model version: {version}")

    dwell = np.clip(np.exp(log_dwell), *calibration.dwell_clip)
    dd = np.clip(np.exp(log_dd), *calibration.dd_clip)
    return dwell, dd


def _build_session(
    keys: tuple[str, ...],
    dwell: np.ndarray,
    dd: np.ndarray,
    *,
    session_id: str,
    persona_id: str,
    version: str,
) -> Session:
    events: list[SessionEvent] = []
    cursor = 0.0
    for index, key in enumerate(keys):
        if index > 0:
            cursor += float(dd[index - 1])
        down = cursor
        up = cursor + float(dwell[index])
        events.append(KeyEvent(t_ms=round(down, 3), kind="key", key=key, phase="down"))
        events.append(KeyEvent(t_ms=round(up, 3), kind="key", key=key, phase="up"))
    events.sort(key=lambda event: event.t_ms)

    return Session(
        schema_version="0.1.0",
        id=session_id,
        label="synthetic",
        source=f"model-keyboard-{version}",
        persona_id=persona_id,
        task_id=TASK_ID,
        created_at=MODEL_CREATED_AT,
        metadata={"model": version, "modality": "keyboard"},
        events=events,
    )


def generate_keyboard_sessions(
    version: str,
    calibration: KeyboardCalibration,
    groups: Sequence[tuple[str, int]],
    rng: np.random.Generator,
    *,
    prefix: str,
) -> list[Session]:
    sessions: list[Session] = []
    for persona_id, count in groups:
        persona = sample_keyboard_persona(calibration, rng) if version == "v3" else None
        dwell, dd = _sample_timings(calibration, rng, count, version, persona)
        for index in range(count):
            sessions.append(
                _build_session(
                    calibration.keys,
                    dwell[index],
                    dd[index],
                    session_id=f"{prefix}-{version}-{persona_id}-{index}",
                    persona_id=persona_id,
                    version=version,
                )
            )
    return sessions
