from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class Viewport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=1)
    height: int = Field(ge=1)


class _EventBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_ms: float = Field(ge=0)
    target_id: str | None = None


class PointerEvent(_EventBase):
    kind: Literal["pointer"]
    x: float
    y: float
    buttons: int = Field(ge=0, le=31)


class KeyEvent(_EventBase):
    kind: Literal["key"]
    key: str
    phase: Literal["down", "up"]


class WheelEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_ms: float = Field(ge=0)
    kind: Literal["wheel"]
    dx: float
    dy: float


class ScrollEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_ms: float = Field(ge=0)
    kind: Literal["scroll"]
    scroll_x: float
    scroll_y: float


class ClickEvent(_EventBase):
    kind: Literal["click"]
    x: float
    y: float


class FocusEvent(_EventBase):
    kind: Literal["focus"]


SessionEvent = Annotated[
    Union[PointerEvent, KeyEvent, WheelEvent, ScrollEvent, ClickEvent, FocusEvent],
    Field(discriminator="kind"),
]


class Session(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1.0"]
    id: str = Field(min_length=1)
    label: Literal["human", "synthetic"]
    source: str = Field(min_length=1)
    persona_id: str | None = None
    task_id: str | None = None
    created_at: datetime
    viewport: Viewport | None = None
    sampling_rate_hz: float | None = Field(default=None, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    events: list[SessionEvent] = Field(default_factory=list)


def load_session(path: str | Path) -> Session:
    return Session.model_validate_json(Path(path).read_text())
