import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { validateSession } from "../../harness/validate.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const FIXTURE = path.join(ROOT, "schema/fixtures/sample-session.json");


describe("session schema", () => {
  it("accepts the sample fixture", async () => {
    const result = await validateSession(JSON.parse(await readFile(FIXTURE, "utf8")));
    expect(result.errors).toEqual([]);
    expect(result.valid).toBe(true);
  });

  it("rejects an event with an unknown kind", async () => {
    const sample: Record<string, unknown> = JSON.parse(await readFile(FIXTURE, "utf8"));
    sample.events = [{ t_ms: 1, kind: "teleport" }];
    const result = await validateSession(sample);
    expect(result.valid).toBe(false);
    expect(result.errors.length).toBeGreaterThan(0);
  });

  it("rejects an unknown root field", async () => {
    const sample: Record<string, unknown> = JSON.parse(await readFile(FIXTURE, "utf8"));
    sample.surprise = true;
    const result = await validateSession(sample);
    expect(result.valid).toBe(false);
  });

  it("allows a session without viewport for public datasets", async () => {
    const sample: Record<string, unknown> = JSON.parse(await readFile(FIXTURE, "utf8"));
    delete sample.viewport;
    const result = await validateSession(sample);
    expect(result.errors).toEqual([]);
    expect(result.valid).toBe(true);
  });
});
