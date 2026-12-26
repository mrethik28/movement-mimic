from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from schema.models import KeyEvent, Session, SessionEvent

KILLOURHY_CREATED_AT = "2012-04-02T00:00:00.000Z"
TASK_ID = "fixed-password-tie5Roanl"

# The dataset's columns follow the typed password "tie5Roanl" followed by Return.
# The first key carries only a hold column; every later key adds DD.<prev>.<key>
# (down-to-down) and UD.<prev>.<key> (up-to-down) columns.
KEY_SEQUENCE = ("period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return")
KEY_LABELS = {
    "period": ".",
    "five": "5",
    "Shift.r": "R",
    "Return": "Enter",
}


def _display_key(corpus_key: str) -> str:
    return KEY_LABELS.get(corpus_key, corpus_key)


def session_from_row(row: Mapping[str, Any]) -> Session:
    subject = str(row["subject"])
    session_index = int(row["sessionIndex"])
    rep = int(row["rep"])

    events: list[SessionEvent] = []
    previous_down_ms = 0.0
    for index, corpus_key in enumerate(KEY_SEQUENCE):
        if index == 0:
            down_ms = 0.0
        else:
            dd_column = f"DD.{KEY_SEQUENCE[index - 1]}.{corpus_key}"
            down_ms = previous_down_ms + float(row[dd_column]) * 1000.0
        hold_ms = float(row[f"H.{corpus_key}"]) * 1000.0

        key = _display_key(corpus_key)
        events.append(KeyEvent(t_ms=round(down_ms, 3), kind="key", key=key, phase="down"))
        events.append(KeyEvent(t_ms=round(down_ms + hold_ms, 3), kind="key", key=key, phase="up"))
        previous_down_ms = down_ms

    events.sort(key=lambda event: event.t_ms)

    return Session(
        schema_version="0.1.0",
        id=f"killourhy-{subject}-s{session_index}-r{rep}",
        label="human",
        source="killourhy-maxion",
        persona_id=subject,
        task_id=TASK_ID,
        created_at=KILLOURHY_CREATED_AT,
        viewport=None,
        metadata={"rep": rep, "session_index": session_index, "subject": subject},
        events=events,
    )


def iter_killourhy_sessions(
    path: str | Path,
    *,
    subjects: set[str] | None = None,
    limit_per_subject: int | None = None,
) -> Iterator[Session]:
    frame = pd.read_csv(path)
    taken: dict[str, int] = {}
    for row in frame.to_dict("records"):
        subject = str(row["subject"])
        if subjects is not None and subject not in subjects:
            continue
        used = taken.get(subject, 0)
        if limit_per_subject is not None and used >= limit_per_subject:
            continue
        taken[subject] = used + 1
        yield session_from_row(row)
