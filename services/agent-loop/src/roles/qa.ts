import { readFileSync } from "node:fs";

import { z } from "zod";

import { runAgent } from "../agent.ts";
import type { Config } from "../config.ts";
import { LABELS, marker, type GitHub, type Item } from "../github.ts";
import { log } from "../log.ts";
import { qaPrompt } from "../prompts.ts";
import type { Workspace } from "../workspace.ts";
import { describeOutcomeFailure, engineerIterations, linkedIssue, QA_VERDICT_KEY } from "./shared.ts";

const ReportSchema = z.object({
  verdict: z.enum(["PASS", "FAIL"]),
  summary: z.string(),
  criteria: z.array(z.object({ criterion: z.string(), status: z.enum(["OK", "FAILED"]), notes: z.string().default("") })),
  checks: z.array(
    z.object({ name: z.string(), result: z.enum(["passed", "failed", "skipped"]), notes: z.string().default("") }),
  ),
  findings: z
    .array(
      z.object({
        severity: z.enum(["Blocker", "Major", "Minor"]),
        title: z.string(),
        steps: z.string().default(""),
        expected: z.string().default(""),
        actual: z.string().default(""),
      }),
    )
    .default([]),
});
type Report = z.infer<typeof ReportSchema>;

export async function qaTick(config: Config, github: GitHub, workspace: Workspace): Promise<boolean> {
  const pull = (await github.listOpen(LABELS.readyQa.name)).find(
    (item) => item.isPullRequest && item.labels.includes(LABELS.agentPr.name),
  );
  if (!pull) {
    return false;
  }
  await testPull(config, github, workspace, pull);
  return true;
}

async function testPull(config: Config, github: GitHub, workspace: Workspace, item: Item): Promise<void> {
  const pull = await github.getPull(item.number);
  const iteration = Math.max(1, engineerIterations(await github.listComments(pull.number)));
  log(`Testing PR #${pull.number}, iteration ${iteration}`);
  await github.swapLabels(pull.number, [LABELS.readyQa.name], [LABELS.qaRunning.name]);
  await workspace.checkoutRemoteBranch(pull.headRef);
  const testedSha = await workspace.headSha();
  const issue = await linkedIssue(github, pull);

  const outcome = await runAgent(config, qaPrompt(config, issue, pull.number, iteration, ".agent-loop/qa-report.json"));
  const changedTrackedFiles = await workspace.hasUncommittedChanges();
  let report: Report | undefined;
  let reportError = "";
  try {
    report = ReportSchema.parse(JSON.parse(readFileSync(workspace.scratchPath("qa-report.json"), "utf8")));
  } catch (error) {
    reportError = String(error);
  }
  await workspace.discardChanges();

  if (!outcome.ok || !report) {
    const reason = !outcome.ok
      ? describeOutcomeFailure(outcome.status, outcome.error)
      : `The QA agent did not write a valid report: ${reportError}`;
    log(`Stopping on PR #${pull.number}: ${reason}`);
    await github.comment(pull.number, `${marker("qa-error", pull.number)}\n**QA agent stopped; the PR stays a draft.** ${reason}`);
    await github.swapLabels(pull.number, [LABELS.qaRunning.name], [LABELS.needsHuman.name]);
    return;
  }

  const passed = report.verdict === "PASS";
  const canRetry = iteration < config.maxIterations;
  const nextStep = passed
    ? "Marked ready for review. Merge it to approve; the engineer agent then starts the next backlog issue."
    : canRetry
      ? `Sent back to the engineer agent (iteration ${iteration + 1} of ${config.maxIterations} next).`
      : `Reached the limit of ${config.maxIterations} iterations. The PR stays a draft and needs a human decision.`;

  await github.comment(
    pull.number,
    renderReport(report, {
      iteration,
      maxIterations: config.maxIterations,
      testedSha,
      nextStep,
      changedTrackedFiles,
    }),
  );

  if (passed) {
    if (pull.draft) {
      await github.markReadyForReview(pull.number);
    }
    await github.swapLabels(pull.number, [LABELS.qaRunning.name], [LABELS.qaPassed.name]);
  } else if (canRetry) {
    await github.swapLabels(pull.number, [LABELS.qaRunning.name], [LABELS.changesRequested.name]);
  } else {
    await github.swapLabels(pull.number, [LABELS.qaRunning.name], [LABELS.needsHuman.name]);
  }
  log(`PR #${pull.number}: QA ${report.verdict}`);
}

function renderReport(
  report: Report,
  context: { iteration: number; maxIterations: number; testedSha: string; nextStep: string; changedTrackedFiles: boolean },
): string {
  const lines = [
    marker(QA_VERDICT_KEY, `${report.verdict}-iteration-${context.iteration}`),
    `## QA: ${report.verdict} (iteration ${context.iteration} of ${context.maxIterations})`,
    "",
    `Tested commit \`${context.testedSha}\`. ${report.summary}`,
    "",
    "### Acceptance criteria",
    ...report.criteria.map((item) => `- ${item.status === "OK" ? "OK" : "**FAILED**"}: ${item.criterion}${item.notes ? ` — ${item.notes}` : ""}`),
    "",
    "### Checks",
    ...report.checks.map((check) => `- \`${check.name}\`: ${check.result}${check.notes ? ` — ${check.notes}` : ""}`),
  ];
  if (report.findings.length > 0) {
    lines.push("", "### Findings");
    for (const finding of report.findings) {
      lines.push(
        "",
        `**${finding.severity}: ${finding.title}**`,
        finding.steps ? `- Steps: ${finding.steps}` : "",
        finding.expected ? `- Expected: ${finding.expected}` : "",
        finding.actual ? `- Actual: ${finding.actual}` : "",
      );
    }
  }
  if (context.changedTrackedFiles) {
    lines.push("", "_The QA agent modified tracked files during testing; those changes were discarded._");
  }
  lines.push("", `**Next:** ${context.nextStep}`);
  return lines.filter((line, index, all) => line !== "" || all[index - 1] !== "").join("\n");
}

/** Returns pull requests a crashed or restarted QA container left mid-test to the QA queue. */
export async function recoverQaWork(github: GitHub): Promise<void> {
  for (const item of await github.listOpen(LABELS.qaRunning.name)) {
    log(`Recovering PR #${item.number}: back to ${LABELS.readyQa.name}`);
    await github.swapLabels(item.number, [LABELS.qaRunning.name], [LABELS.readyQa.name]);
  }
}
