import type { Session } from "../schema/types.ts";

export interface RecorderStartMeta {
  id: string;
  label: "human" | "synthetic";
  source: string;
  persona_id?: string | null;
  task_id?: string | null;
  created_at?: string;
  sampling_rate_hz?: number | null;
  metadata?: Record<string, unknown>;
}

export interface RecorderApi {
  start(meta: RecorderStartMeta): void;
  stop(): number;
  isRecording(): boolean;
  dump(): Session;
}

declare global {
  interface Window {
    __recorder: RecorderApi;
  }
}
