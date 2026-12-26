import { recordSession } from "../../harness/driver.ts";
import { testTask } from "../../harness/tasks.ts";
import { performNaive, type NaiveMode } from "./agent.ts";

const modeArg = process.argv.includes("--mode")
  ? process.argv[process.argv.indexOf("--mode") + 1]
  : "both";

if (modeArg !== "teleport" && modeArg !== "linear" && modeArg !== "both") {
  console.error("usage: tsx agents/naive/run.ts [--mode teleport|linear|both]");
  process.exit(2);
}

const modes: NaiveMode[] =
  modeArg === "both" ? ["teleport", "linear"] : [modeArg];

for (const mode of modes) {
  const result = await recordSession({
    label: "synthetic",
    source: "harness",
    task: testTask,
    personaId: null,
    metadata: { agent: "naive", mode },
    perform: (page, task) => performNaive(page, task, mode),
  });
  console.log(`${mode}: ${result.session.events.length} events -> ${result.outPath}`);
}
