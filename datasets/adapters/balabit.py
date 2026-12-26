from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from schema.models import PointerEvent, Session, SessionEvent

BALABIT_CREATED_AT = "2016-08-01T00:00:00.000Z"
TASK_ID = "rdp-admin-session"
BUTTON_BITS = {
    "NoButton": 0,
    "Left": 1,
    "Right": 2,
    "Scroll": 4,
    "XButton": 8,
    "XButton1": 8,
    "XButton2": 16,
}


def session_from_file(file_path: Path, *, split: str, max_events: int | None = None) -> Session:
    frame = pd.read_csv(file_path, nrows=max_events)
    events: list[SessionEvent] = []
    previous_ms = -1.0
    for t_s, x, y, button in zip(
        frame["record timestamp"].to_numpy(),
        frame["x"].to_numpy(),
        frame["y"].to_numpy(),
        frame["button"].to_numpy(),
    ):
        t_ms = round(float(t_s) * 1000.0, 3)
        if t_ms < previous_ms:
            raise ValueError(f"non-monotonic record timestamp in {file_path}")
        bits = BUTTON_BITS.get(str(button))
        if bits is None:
            raise ValueError(f"unknown button {button!r} in {file_path}")
        events.append(PointerEvent(t_ms=t_ms, kind="pointer", x=float(x), y=float(y), buttons=bits))
        previous_ms = t_ms

    persona_id = file_path.parent.name
    return Session(
        schema_version="0.1.0",
        id=f"balabit-{split}-{persona_id}-{file_path.name}",
        label="human",
        source="balabit-mouse-dynamics",
        persona_id=persona_id,
        task_id=TASK_ID,
        created_at=BALABIT_CREATED_AT,
        metadata={"split": split, "file": file_path.name},
        events=events,
    )


def iter_balabit_sessions(
    root: str | Path,
    *,
    split: str = "training",
    per_user: int | None = None,
    max_events: int | None = None,
    users: Iterable[str] | None = None,
) -> Iterator[Session]:
    base = Path(root) / f"{split}_files"
    user_filter = set(users) if users is not None else None
    for user_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        if user_filter is not None and user_dir.name not in user_filter:
            continue
        files = sorted(path for path in user_dir.iterdir() if path.is_file())
        if per_user is not None:
            files = files[:per_user]
        for file_path in files:
            yield session_from_file(file_path, split=split, max_events=max_events)

def _stroke_session(
    parent: Session,
    points: list[PointerEvent],
    index: int,
    pause_ms: float,
) -> Session:
    origin = points[0].t_ms
    events: list[SessionEvent] = [
        PointerEvent(
            t_ms=round(point.t_ms - origin, 3),
            kind="pointer",
            x=point.x,
            y=point.y,
            buttons=point.buttons,
        )
        for point in points
    ]
    return Session(
        schema_version="0.1.0",
        id=f"{parent.id}-stroke{index}",
        label="human",
        source=parent.source,
        persona_id=parent.persona_id,
        task_id="rdp-pointer-stroke",
        created_at=parent.created_at,
        viewport=parent.viewport,
        metadata={**(parent.metadata or {}), "stroke_index": index, "pause_ms": pause_ms},
        events=events,
    )


def iter_balabit_strokes(
    root: str | Path,
    *,
    split: str = "training",
    per_user: int | None = None,
    max_events: int | None = None,
    pause_ms: float = 300.0,
    min_points: int = 4,
) -> Iterator[Session]:
    for session in iter_balabit_sessions(
        root,
        split=split,
        per_user=per_user,
        max_events=max_events,
    ):
        points = [event for event in session.events if event.kind == "pointer"]
        current: list[PointerEvent] = []
        stroke_index = 0
        for point in points:
            if current and point.t_ms - current[-1].t_ms > pause_ms:
                if len(current) >= min_points:
                    yield _stroke_session(session, current, stroke_index, pause_ms)
                    stroke_index += 1
                current = []
            current.append(point)
        if len(current) >= min_points:
            yield _stroke_session(session, current, stroke_index, pause_ms)
