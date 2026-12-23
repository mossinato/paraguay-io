import { Agent, CursorAgentError } from "@cursor/sdk";

import type { Config } from "./config.ts";
import { log } from "./log.ts";

export type AgentOutcome = {
  ok: boolean;
  status: string;
  text: string;
  runId?: string;
  agentId?: string;
  durationMs?: number;
  error?: string;
};

let activeCancel: (() => Promise<void>) | undefined;

export async function cancelActiveRun(): Promise<void> {
  await activeCancel?.();
}

export async function runAgent(config: Config, prompt: string): Promise<AgentOutcome> {
  const started = Date.now();
  let agent: Awaited<ReturnType<typeof Agent.create>> | undefined;
  try {
    agent = await Agent.create({
      apiKey: config.cursorApiKey,
      model: { id: config.model },
      local: { cwd: config.repoDir, settingSources: ["project"] },
    });
    const run = await agent.send(prompt);
    log(`Started agent ${agent.agentId}, run ${run.id}, model ${config.model}`);

    activeCancel = async () => {
      if (run.supports("cancel")) {
        await run.cancel();
      }
    };
    const timeout = setTimeout(() => {
      log(`Run ${run.id} exceeded ${config.runTimeoutMs / 60_000} minutes; cancelling`);
      void activeCancel?.();
    }, config.runTimeoutMs);

    let streamed = "";
    try {
      for await (const event of run.stream()) {
        if (event.type !== "assistant") {
          continue;
        }
        for (const block of event.message.content) {
          if (block.type === "text") {
            streamed += block.text;
            process.stdout.write(block.text);
          }
        }
      }
    } finally {
      clearTimeout(timeout);
    }
    process.stdout.write("\n");

    const result = await run.wait();
    activeCancel = undefined;
    log(`Run ${run.id} ended with status ${result.status} after ${Math.round((Date.now() - started) / 1000)}s`);
    return {
      ok: result.status === "finished",
      status: result.status,
      text: (result.result ?? streamed).trim(),
      runId: run.id,
      agentId: agent.agentId,
      durationMs: result.durationMs ?? Date.now() - started,
      error: result.error ? JSON.stringify(result.error) : undefined,
    };
  } catch (error) {
    activeCancel = undefined;
    const message =
      error instanceof CursorAgentError
        ? `Agent did not start (retryable=${error.isRetryable}): ${error.message}`
        : error instanceof Error
          ? error.message
          : String(error);
    return { ok: false, status: "startup_error", text: "", error: message, durationMs: Date.now() - started };
  } finally {
    await agent?.[Symbol.asyncDispose]();
  }
}
