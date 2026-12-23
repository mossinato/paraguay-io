import { setTimeout as sleep } from "node:timers/promises";

import { cancelActiveRun } from "./agent.ts";
import { ConfigError, loadConfig, parseRole, type Config } from "./config.ts";
import { GitHub, LABELS } from "./github.ts";
import { log, logError, setLogPrefix } from "./log.ts";
import { engineerTick, recoverEngineerWork } from "./roles/engineer.ts";
import { productManagerTick } from "./roles/pm.ts";
import { qaTick, recoverQaWork } from "./roles/qa.ts";
import { Workspace } from "./workspace.ts";

type Tick = (config: Config, github: GitHub, workspace: Workspace) => Promise<boolean>;

const TICKS: Record<Config["role"], Tick> = {
  pm: productManagerTick,
  engineer: engineerTick,
  qa: qaTick,
};

let stopping = false;
const shutdown = new AbortController();

async function main(): Promise<void> {
  const role = parseRole(process.argv[2]);
  setLogPrefix(role);
  const config = loadConfig(role);
  const github = new GitHub(config.repo);
  const workspace = new Workspace(config);

  for (const signal of ["SIGTERM", "SIGINT"] as const) {
    process.on(signal, () => {
      if (stopping) {
        process.exit(1);
      }
      stopping = true;
      shutdown.abort();
      log(`Received ${signal}; cancelling the active run and stopping`);
      void cancelActiveRun();
    });
  }

  log(`Starting ${role} worker for ${config.repo} (model ${config.model}, max ${config.maxIterations} iterations)`);
  await workspace.init();
  await github.ensureLabels();
  if (role === "engineer") {
    await recoverEngineerWork(github);
  }
  if (role === "qa") {
    await recoverQaWork(github);
  }
  log(`Ready. Polling every ${config.pollIntervalMs / 1000}s. Add the "${LABELS.idea.name}" label to an issue to start.`);

  const tick = TICKS[role];
  while (!stopping) {
    let worked = false;
    try {
      worked = await tick(config, github, workspace);
    } catch (error) {
      logError("Tick failed", error);
    }
    if (!worked && !stopping) {
      await sleep(config.pollIntervalMs, undefined, { signal: shutdown.signal }).catch(() => undefined);
    }
  }
  log("Stopped");
}

main().catch((error: unknown) => {
  if (error instanceof ConfigError) {
    log(`Configuration error: ${error.message}`);
    process.exit(78);
  }
  logError("Fatal", error);
  process.exit(1);
});
