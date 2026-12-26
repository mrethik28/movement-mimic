import { randomUUID } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, type Browser, type Page } from "playwright";
import type { Session } from "../schema/types.ts";
import { startServer } from "./server.ts";
import type { Task } from "./tasks.ts";
import { validateSession } from "./validate.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export interface RecordOptions {
  label: "human" | "synthetic";
  source: string;
  task: Task;
  perform: (page: Page, task: Task) => Promise<void>;
  personaId?: string | null;
  id?: string;
  outPath?: string;
  metadata?: Record<string, unknown>;
  viewport?: { width: number; height: number };
  headless?: boolean;
}

export interface RecordResult {
  session: Session;
  outPath: string;
}

export async function recordSession(options: RecordOptions): Promise<RecordResult> {
  const id = options.id ?? `session-${randomUUID()}`;
  const viewport = options.viewport ?? { width: 1280, height: 800 };
  const outPath = options.outPath ?? path.join(ROOT, "runs", id, "session.json");

  const server = await startServer();
  let browser: Browser | undefined;

  try {
    browser = await chromium.launch({ headless: options.headless ?? true });
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    await page.goto(server.url, { waitUntil: "load" });

    const meta = {
      id,
      label: options.label,
      source: options.source,
      persona_id: options.personaId ?? null,
      task_id: options.task.id,
      created_at: new Date().toISOString(),
      sampling_rate_hz: null,
      metadata: options.metadata ?? {},
    };
    await page.evaluate((m) => window.__recorder.start(m), meta);

    await options.perform(page, options.task);

    // Flush pending scroll/pointer dispatch before reading the event buffer.
    await page.evaluate(() => {
      const settled = Promise.withResolvers<void>();
      requestAnimationFrame(() => requestAnimationFrame(() => settled.resolve()));
      return settled.promise;
    });

    const session = await page.evaluate(() => window.__recorder.dump());
    const result = await validateSession(session);
    if (!result.valid) {
      throw new Error(`recorded session failed schema validation:\n${result.errors.join("\n")}`);
    }

    await mkdir(path.dirname(outPath), { recursive: true });
    await writeFile(outPath, `${JSON.stringify(session, null, 2)}\n`, "utf8");
    return { session, outPath };
  } finally {
    await browser?.close();
    await server.close();
  }
}
