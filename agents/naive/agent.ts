import type { Page } from "playwright";
import type { Task, TaskStep } from "../../harness/tasks.ts";

export type NaiveMode = "teleport" | "linear";

const LINEAR_SPEED_PX_PER_MS = 1.2;
const LINEAR_FRAME_MS = 16;
const WHEEL_STEP_PX = 120;
const WHEEL_INTERVAL_MS = 40;

async function targetCenter(page: Page, target: string): Promise<{ x: number; y: number }> {
  const box = await page.locator(`[data-testid="${target}"]`).first().boundingBox();
  if (!box) throw new Error(`no bounding box for target ${target}`);
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

class LinearPointer {
  private x = 0;
  private y = 0;

  constructor(private readonly page: Page) {}

  async moveTo(x: number, y: number): Promise<void> {
    const x0 = this.x;
    const y0 = this.y;
    const distance = Math.hypot(x - x0, y - y0);
    const frames = Math.max(
      1,
      Math.round(distance / LINEAR_SPEED_PX_PER_MS / LINEAR_FRAME_MS),
    );

    for (let i = 1; i <= frames; i += 1) {
      const t = i / frames;
      await this.page.mouse.move(x0 + (x - x0) * t, y0 + (y - y0) * t);
      await this.page.waitForTimeout(LINEAR_FRAME_MS);
    }

    this.x = x;
    this.y = y;
  }
}

async function performTeleportStep(page: Page, step: TaskStep): Promise<void> {
  switch (step.action) {
    case "click":
      await page.click(`[data-testid="${step.target}"]`);
      return;
    case "type":
      await page.fill(`[data-testid="${step.target}"]`, step.text);
      return;
    case "scroll":
      if (step.target) {
        await page.locator(`[data-testid="${step.target}"]`).scrollIntoViewIfNeeded();
      } else {
        await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
      }
      return;
  }
}

async function performLinearStep(
  page: Page,
  pointer: LinearPointer,
  step: TaskStep,
): Promise<void> {
  switch (step.action) {
    case "click": {
      const center = await targetCenter(page, step.target);
      await pointer.moveTo(center.x, center.y);
      await page.waitForTimeout(120);
      await page.mouse.click(center.x, center.y, { delay: 80 });
      return;
    }
    case "type": {
      const center = await targetCenter(page, step.target);
      await pointer.moveTo(center.x, center.y);
      await page.mouse.click(center.x, center.y, { delay: 80 });
      await page.keyboard.type(step.text, { delay: 60 });
      return;
    }
    case "scroll": {
      const goal = await page.evaluate((scrollTarget) => {
        if (!scrollTarget) return document.documentElement.scrollHeight;
        const element = document.querySelector(`[data-testid="${scrollTarget}"]`);
        if (!element) throw new Error(`missing scroll target ${scrollTarget}`);
        return Math.max(0, window.scrollY + element.getBoundingClientRect().top - 160);
      }, step.target ?? null);

      let current = await page.evaluate(() => window.scrollY);
      for (let attempts = 0; attempts < 200 && current < goal; attempts += 1) {
        await page.mouse.wheel(0, WHEEL_STEP_PX);
        await page.waitForTimeout(WHEEL_INTERVAL_MS);
        const next = await page.evaluate(() => window.scrollY);
        if (next === current) break;
        current = next;
      }
      return;
    }
  }
}

export async function performNaive(page: Page, task: Task, mode: NaiveMode): Promise<void> {
  if (mode === "teleport") {
    for (const step of task.steps) await performTeleportStep(page, step);
    return;
  }

  const pointer = new LinearPointer(page);
  for (const step of task.steps) await performLinearStep(page, pointer, step);
}
