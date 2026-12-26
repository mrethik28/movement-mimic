export type SessionLabel = "human" | "synthetic";

export interface Viewport {
  width: number;
  height: number;
}

export interface PointerEvent {
  t_ms: number;
  kind: "pointer";
  x: number;
  y: number;
  buttons: number;
  target_id?: string | null;
}

export interface KeyEvent {
  t_ms: number;
  kind: "key";
  key: string;
  phase: "down" | "up";
  target_id?: string | null;
}

export interface WheelEvent {
  t_ms: number;
  kind: "wheel";
  dx: number;
  dy: number;
}

export interface ScrollEvent {
  t_ms: number;
  kind: "scroll";
  scroll_x: number;
  scroll_y: number;
}

export interface ClickEvent {
  t_ms: number;
  kind: "click";
  x: number;
  y: number;
  target_id?: string | null;
}

export interface FocusEvent {
  t_ms: number;
  kind: "focus";
  target_id?: string | null;
}

export type SessionEvent =
  | PointerEvent
  | KeyEvent
  | WheelEvent
  | ScrollEvent
  | ClickEvent
  | FocusEvent;

export interface Session {
  schema_version: "0.1.0";
  id: string;
  label: SessionLabel;
  source: string;
  persona_id?: string | null;
  task_id?: string | null;
  created_at: string;
  viewport?: Viewport;
  sampling_rate_hz?: number | null;
  metadata?: Record<string, unknown>;
  events: SessionEvent[];
}
