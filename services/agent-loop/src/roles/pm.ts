import { readFileSync } from "node:fs";

import { z } from "zod";

import { runAgent } from "../agent.ts";
import type { Config } from "../config.ts";
import { LABELS, marker, type GitHub, type Item } from "../github.ts";
import { log } from "../log.ts";
import { productManagerPrompt } from "../prompts.ts";
import type { Workspace } from "../workspace.ts";

const PlanSchema = z.object({
  summary: z.string().min(1),
  issues: z
    .array(z.object({ title: z.string().min(3).max(200), body: z.string().min(20) }))
    .min(1)
    .max(6),
});

export async function productManagerTick(config: Config, github: GitHub, workspace: Workspace): Promise<boolean> {
  const ideas = (await github.listOpen(LABELS.idea.name)).filter(
    (item) =>
      !item.isPullRequest &&
      !item.labels.includes(LABELS.pmPlanned.name) &&
      !item.labels.includes(LABELS.needsHuman.name) &&
      !item.labels.includes(LABELS.inProgress.name),
  );
  const idea = ideas[0];
  if (!idea) {
    return false;
  }
  await planIdea(config, github, workspace, idea);
  return true;
}

async function planIdea(config: Config, github: GitHub, workspace: Workspace, idea: Item): Promise<void> {
  log(`Planning idea #${idea.number}: ${idea.title}`);
  await github.addLabels(idea.number, [LABELS.inProgress.name]);
  await workspace.checkoutBase();

  const planFile = workspace.scratchPath("plan.json");
  const outcome = await runAgent(config, productManagerPrompt(config, idea, ".agent-loop/plan.json"));
  if (!outcome.ok) {
    await stop(github, idea, `The product manager agent run ended with status \`${outcome.status}\`.\n\n${outcome.error ?? ""}`);
    return;
  }

  let plan: z.infer<typeof PlanSchema>;
  try {
    plan = PlanSchema.parse(JSON.parse(readFileSync(planFile, "utf8")));
  } catch (error) {
    await stop(github, idea, `The product manager agent did not write a valid plan file: ${String(error)}`);
    return;
  } finally {
    await workspace.discardChanges();
  }

  const created: Item[] = [];
  for (const [index, entry] of plan.issues.entries()) {
    const previous = created.at(-1);
    const body = [
      entry.body.trim(),
      "",
      "---",
      `Part of #${idea.number}. Step ${index + 1} of ${plan.issues.length}.`,
      previous ? `Depends on #${previous.number}.` : "",
      marker("parent", idea.number),
    ]
      .filter((line) => line !== "")
      .join("\n");
    created.push(await github.createIssue(entry.title, body, [LABELS.backlog.name]));
    log(`Created issue #${created.at(-1)?.number}: ${entry.title}`);
  }

  await github.comment(
    idea.number,
    [
      marker("pm-plan", idea.number),
      "**Product manager plan**",
      "",
      plan.summary,
      "",
      "Issues in execution order. The engineer agent starts the next one after the previous pull request merges.",
      "",
      ...created.map((issue, index) => `${index + 1}. #${issue.number} ${issue.title}`),
    ].join("\n"),
  );
  await github.swapLabels(idea.number, [LABELS.idea.name, LABELS.inProgress.name], [LABELS.pmPlanned.name]);
}

async function stop(github: GitHub, idea: Item, reason: string): Promise<void> {
  log(`Stopping on idea #${idea.number}: ${reason}`);
  await github.comment(idea.number, `${marker("pm-error", idea.number)}\n**Product manager agent stopped.** ${reason}`);
  await github.swapLabels(idea.number, [LABELS.inProgress.name], [LABELS.needsHuman.name]);
}
