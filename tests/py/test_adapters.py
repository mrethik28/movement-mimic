from __future__ import annotations

import csv
from pathlib import Path

from datasets.adapters.balabit import iter_balabit_sessions, iter_balabit_strokes
from datasets.adapters.killourhy import iter_killourhy_sessions

KEY_SEQUENCE = ("period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return")


def test_killourhy_reconstructs_down_up_timings(tmp_path: Path):
    columns = ["subject", "sessionIndex", "rep"]
    for key in KEY_SEQUENCE:
        columns.append(f"H.{key}")
    for previous, key in zip(KEY_SEQUENCE, KEY_SEQUENCE[1:]):
        columns.extend([f"DD.{previous}.{key}", f"UD.{previous}.{key}"])

    row = {"subject": "s001", "sessionIndex": "1", "rep": "1"}
    for key in KEY_SEQUENCE:
        row[f"H.{key}"] = "0.1"
    for previous, key in zip(KEY_SEQUENCE, KEY_SEQUENCE[1:]):
        row[f"DD.{previous}.{key}"] = "0.25"
        row[f"UD.{previous}.{key}"] = "0.15"

    csv_path = tmp_path / "keystrokes.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(row)

    sessions = list(iter_killourhy_sessions(csv_path))
    assert len(sessions) == 1
    session = sessions[0]
    assert session.label == "human"
    assert session.persona_id == "s001"
    assert session.viewport is None
    assert len(session.events) == 22

    first_down, first_up = session.events[0], session.events[1]
    second_down, second_up = session.events[2], session.events[3]
    assert (first_down.key, first_down.phase, first_down.t_ms) == (".", "down", 0.0)
    assert (first_up.phase, first_up.t_ms) == ("up", 100.0)
    assert (second_down.key, second_down.t_ms) == ("t", 250.0)
    assert (second_up.t_ms) == 350.0

    last_up = session.events[-1]
    assert last_up.key == "Enter"
    assert last_up.phase == "up"
    assert last_up.t_ms == 2600.0


def test_balabit_maps_rows_to_pointer_events(tmp_path: Path):
    session_dir = tmp_path / "training_files" / "user01"
    session_dir.mkdir(parents=True)
    session_file = session_dir / "session_1"
    session_file.write_text(
        "record timestamp,client timestamp,button,state,x,y\n"
        "0.0,0.0,NoButton,Move,10,20\n"
        "0.1,0.1,Left,Down,15,25\n"
        "0.2,0.2,NoButton,Up,25,30\n"
    )

    sessions = list(
        iter_balabit_sessions(tmp_path, split="training", per_user=1, max_events=10)
    )
    assert len(sessions) == 1
    session = sessions[0]
    assert session.label == "human"
    assert session.persona_id == "user01"
    assert [event.t_ms for event in session.events] == [0.0, 100.0, 200.0]
    assert [event.buttons for event in session.events] == [0, 1, 0]
    assert [(event.x, event.y) for event in session.events] == [(10.0, 20.0), (15.0, 25.0), (25.0, 30.0)]


def test_balabit_strokes_split_on_pause(tmp_path: Path):
    session_dir = tmp_path / "training_files" / "user01"
    session_dir.mkdir(parents=True)
    session_file = session_dir / "session_1"
    rows = ["record timestamp,client timestamp,button,state,x,y"]
    rows += [
        "0.00,0.00,NoButton,Move,0,0",
        "0.05,0.05,NoButton,Move,5,0",
        "0.10,0.10,NoButton,Move,10,0",
        "0.15,0.15,NoButton,Move,15,0",
        "0.50,0.50,NoButton,Move,50,50",
        "0.55,0.55,NoButton,Move,60,50",
        "0.60,0.60,NoButton,Move,70,50",
        "0.65,0.65,NoButton,Move,80,50",
    ]
    session_file.write_text("\n".join(rows) + "\n")

    strokes = list(
        iter_balabit_strokes(
            tmp_path,
            split="training",
            per_user=1,
            max_events=100,
            pause_ms=300.0,
            min_points=4,
        )
    )
    assert len(strokes) == 2
    assert [event.t_ms for event in strokes[0].events] == [0.0, 50.0, 100.0, 150.0]
    assert [event.t_ms for event in strokes[1].events] == [0.0, 50.0, 100.0, 150.0]
    assert strokes[0].task_id == "rdp-pointer-stroke"
    assert strokes[0].persona_id == "user01"
