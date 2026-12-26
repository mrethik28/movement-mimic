import { readFile } from "node:fs/promises";
import type { Session } from "../schema/types.ts";
import { validateSession } from "./validate.ts";

const target = process.argv[2];
if (!target) {
  console.error("usage: tsx harness/inspect.ts <session.json>");
  process.exit(2);
}

const raw: unknown = JSON.parse(await readFile(target, "utf8"));
const { valid, errors } = await validateSession(raw);
if (!valid) {
  console.error("invalid session:");
  for (const error of errors) console.error(` - ${error}`);
  process.exit(1);
}

const session = raw as Session;
const counts: Record<string, number> = {};
for (const event of session.events) counts[event.kind] = (counts[event.kind] ?? 0) + 1;
const duration =
  session.events.length > 0
    ? session.events[session.events.length - 1].t_ms - session.events[0].t_ms
    : 0;

console.log(
  JSON.stringify(
    {
      id: session.id,
      label: session.label,
      source: session.source,
      task_id: session.task_id ?? null,
      persona_id: session.persona_id ?? null,
      event_count: session.events.length,
      counts,
      duration_ms: Math.round(duration * 100) / 100,
      viewport: session.viewport ?? null,
      metadata: session.metadata ?? {},
    },
    null,
    2,
  ),
);
