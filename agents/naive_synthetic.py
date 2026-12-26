from __future__ import annotations

from schema.models import KeyEvent, PointerEvent, Session, SessionEvent


def linear_pointer_session(
    template: Session,
    *,
    session_id: str | None = None,
) -> Session:
    pointers = [event for event in template.events if event.kind == "pointer"]
    if len(pointers) < 2:
        raise ValueError(f"template {template.id} has fewer than two pointer events")

    x0, y0 = pointers[0].x, pointers[0].y
    x1, y1 = pointers[-1].x, pointers[-1].y
    t0 = pointers[0].t_ms
    span = pointers[-1].t_ms - t0

    events: list[SessionEvent] = []
    for event in pointers:
        fraction = 0.0 if span <= 0 else (event.t_ms - t0) / span
        events.append(
            PointerEvent(
                t_ms=event.t_ms,
                kind="pointer",
                x=x0 + (x1 - x0) * fraction,
                y=y0 + (y1 - y0) * fraction,
                buttons=0,
            )
        )

    return Session(
        schema_version="0.1.0",
        id=session_id or f"naive-linear-{template.id}",
        label="synthetic",
        source="naive-synthetic",
        persona_id=template.persona_id,
        task_id=template.task_id,
        created_at=template.created_at,
        viewport=template.viewport,
        metadata={
            "naive_mode": "linear-pointer",
            "template_session_id": template.id,
            "timing": "template",
        },
        events=events,
    )


def constant_keyboard_session(
    template: Session,
    *,
    session_id: str | None = None,
    dwell_ms: float = 30.0,
    flight_ms: float = 60.0,
) -> Session:
    keys = [event.key for event in template.events if event.kind == "key" and event.phase == "down"]
    if not keys:
        raise ValueError(f"template {template.id} has no key-down events")

    events: list[SessionEvent] = []
    cursor_ms = 0.0
    for key in keys:
        events.append(KeyEvent(t_ms=round(cursor_ms, 3), kind="key", key=key, phase="down"))
        events.append(KeyEvent(t_ms=round(cursor_ms + dwell_ms, 3), kind="key", key=key, phase="up"))
        cursor_ms += dwell_ms + flight_ms

    return Session(
        schema_version="0.1.0",
        id=session_id or f"naive-constant-{template.id}",
        label="synthetic",
        source="naive-synthetic",
        persona_id=template.persona_id,
        task_id=template.task_id,
        created_at=template.created_at,
        viewport=template.viewport,
        metadata={
            "naive_mode": "constant-keyboard",
            "template_session_id": template.id,
            "dwell_ms": dwell_ms,
            "flight_ms": flight_ms,
        },
        events=events,
    )
