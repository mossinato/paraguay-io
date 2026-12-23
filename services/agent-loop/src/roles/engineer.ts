import { runAgent } from "../agent.ts";
import type { Config } from "../config.ts";
import { isAgentComment, LABELS, marker, type GitHub, type Item } from "../github.ts";
import { log } from "../log.ts";
import { engineerFixPrompt, engineerImplementPrompt } from "../prompts.ts";
import { slugify, type Workspace } from "../workspace.ts";
import {
  describeOutcomeFailure,
  ENGINEER_ITERATION_KEY,
  engineerIterations,
  ISSUE_KEY,
  lastIndexWithMarker,
  linkedIssue,
  linkedIssueNumber,
  QA_VERDICT_KEY,
} from "./shared.ts";

export async function engineerTick(config: Config, github: GitHub, workspace: Workspace): Promise<boolean> {
  const agentPulls = await github.listOpen(LABELS.agentPr.name);

  const toFix = agentPulls.find(
    (pull) => pull.labels.includes(LABELS.changesRequested.name) && !pull.labels.includes(LABELS.needsHuman.name),
  );
  if (toFix) {
    await fixPull(config, github, workspace, toFix);
    return true;
  }

  if (agentPulls.length > 0) {
    return false;
  }

  const readyIssues = (await github.listOpen(LABELS.readyEngineering.name)).filter(
    (item) => !item.isPullRequest && !item.labels.includes(LABELS.needsHuman.name),
  );
  const ready = readyIssues.sort((a, b) => a.number - b.number)[0];
  if (ready) {
    const current = await github.getItem(ready.number);
    if (current.labels.includes(LABELS.readyEngineering.name)) {
      await implementIssue(config, github, workspace, current);
      return true;
    }
    return false;
  }

  await promoteNextBacklogIssue(github);
  return false;
}

/**
 * Starts the next queued issue only when no agent pull request is open, so merging a PR releases the next one.
 * GitHub's label-filtered lists lag behind label changes, so the caller waits a poll interval after promoting.
 */
async function promoteNextBacklogIssue(github: GitHub): Promise<void> {
  const inProgress = (await github.listOpen(LABELS.inProgress.name)).filter(
    (item) => !item.isPullRequest && !item.labels.includes(LABELS.idea.name),
  );
  const blocked = (await github.listOpen(LABELS.needsHuman.name)).filter(
    (item) => !item.labels.includes(LABELS.idea.name),
  );
  if (inProgress.length > 0 || blocked.length > 0) {
    return;
  }
  const next = (await github.listOpen(LABELS.backlog.name))
    .filter((item) => !item.isPullRequest)
    .sort((a, b) => a.number - b.number)[0];
  if (!next || !(await github.getItem(next.number)).labels.includes(LABELS.backlog.name)) {
    return;
  }
  log(`Promoting backlog issue #${next.number} to ${LABELS.readyEngineering.name}`);
  await github.swapLabels(next.number, [LABELS.backlog.name], [LABELS.readyEngineering.name]);
}

async function implementIssue(config: Config, github: GitHub, workspace: Workspace, issue: Item): Promise<void> {
  log(`Implementing issue #${issue.number}: ${issue.title}`);
  await github.swapLabels(issue.number, [LABELS.readyEngineering.name], [LABELS.inProgress.name]);

  const branch = `agent/issue-${issue.number}-${slugify(issue.title)}`;
  await workspace.createBranch(branch);

  const outcome = await runAgent(config, engineerImplementPrompt(config, issue, branch));
  if (!outcome.ok) {
    await workspace.discardChanges();
    await stopIssue(github, issue, describeOutcomeFailure(outcome.status, outcome.error));
    return;
  }

  await workspace.commitAll(`Implement #${issue.number}: ${issue.title}`);
  if ((await workspace.commitsAhead(`origin/${config.baseBranch}`)) === 0) {
    await stopIssue(github, issue, "The engineer agent finished without changing any files.");
    return;
  }
  await workspace.push(branch);

  const body = [
    outcome.text || "_The engineer agent returned no description._",
    "",
    "---",
    `Closes #${issue.number}`,
    "",
    `Opened by the agent loop as a draft. QA runs next; the PR is marked ready for review only after QA passes (at most ${config.maxIterations} iterations).`,
    marker(ISSUE_KEY, issue.number),
  ].join("\n");
  const pull = await github.createDraftPull(issue.title, branch, config.baseBranch, body);
  await github.addLabels(pull.number, [LABELS.agentPr.name, LABELS.readyQa.name]);
  await github.comment(
    pull.number,
    `${marker(ENGINEER_ITERATION_KEY, 1)}\n**Engineer iteration 1 of ${config.maxIterations}** pushed \`${await workspace.headSha()}\`. Waiting for QA.`,
  );
  log(`Opened draft PR #${pull.number} for issue #${issue.number}`);
}

async function fixPull(config: Config, github: GitHub, workspace: Workspace, item: Item): Promise<void> {
  const pull = await github.getPull(item.number);
  const comments = await github.listComments(pull.number);
  const iteration = engineerIterations(comments) + 1;
  if (iteration > config.maxIterations) {
    await stopPull(github, pull.number, `Reached the limit of ${config.maxIterations} iterations.`);
    return;
  }

  log(`Fixing PR #${pull.number}, iteration ${iteration}`);
  await github.swapLabels(pull.number, [LABELS.changesRequested.name, LABELS.qaPassed.name], [LABELS.inProgress.name]);
  await workspace.checkoutRemoteBranch(pull.headRef);

  const sinceLastEngineer = comments.slice(lastIndexWithMarker(comments, ENGINEER_ITERATION_KEY) + 1);
  const lastEngineerAt = comments[lastIndexWithMarker(comments, ENGINEER_ITERATION_KEY)]?.createdAt ?? "";
  const reviewFeedback = (await github.listReviewFeedback(pull.number)).filter(
    (comment) => comment.createdAt > lastEngineerAt,
  );
  const feedback = [
    ...sinceLastEngineer.filter((comment) => !isAgentComment(comment.body) || comment.body.includes(QA_VERDICT_KEY)),
    ...reviewFeedback,
  ];
  const issue = await linkedIssue(github, pull);

  const outcome = await runAgent(config, engineerFixPrompt(config, issue, pull.headRef, iteration, feedback));
  if (!outcome.ok) {
    await workspace.discardChanges();
    await stopPull(github, pull.number, describeOutcomeFailure(outcome.status, outcome.error));
    return;
  }

  const before = await workspace.commitsAhead(`origin/${pull.headRef}`);
  await workspace.commitAll(`Address review feedback (iteration ${iteration})`);
  const after = await workspace.commitsAhead(`origin/${pull.headRef}`);
  if (before === 0 && after === 0) {
    await stopPull(github, pull.number, "The engineer agent finished without changing any files.");
    return;
  }
  await workspace.push(pull.headRef);

  await github.comment(
    pull.number,
    [
      marker(ENGINEER_ITERATION_KEY, iteration),
      `**Engineer iteration ${iteration} of ${config.maxIterations}** pushed \`${await workspace.headSha()}\`. Waiting for QA.`,
      "",
      outcome.text,
    ].join("\n"),
  );
  await github.swapLabels(pull.number, [LABELS.inProgress.name], [LABELS.readyQa.name]);
}

async function stopIssue(github: GitHub, issue: Item, reason: string): Promise<void> {
  log(`Stopping on issue #${issue.number}: ${reason}`);
  await github.comment(issue.number, `${marker("engineer-error", issue.number)}\n**Engineer agent stopped.** ${reason}`);
  await github.swapLabels(issue.number, [LABELS.inProgress.name], [LABELS.needsHuman.name]);
}

async function stopPull(github: GitHub, number: number, reason: string): Promise<void> {
  log(`Stopping on PR #${number}: ${reason}`);
  await github.comment(
    number,
    `${marker("engineer-error", number)}\n**Engineer agent stopped; the PR stays a draft.** ${reason}`,
  );
  await github.swapLabels(number, [LABELS.inProgress.name, LABELS.changesRequested.name], [LABELS.needsHuman.name]);
}

/** Returns work that a crashed or restarted container left half-done to its queue. */
export async function recoverEngineerWork(github: GitHub): Promise<void> {
  const agentPulls = await github.listOpen(LABELS.agentPr.name);
  const issuesWithPull = new Set(agentPulls.map(linkedIssueNumber));
  for (const item of await github.listOpen(LABELS.inProgress.name)) {
    if (item.labels.includes(LABELS.idea.name)) {
      continue;
    }
    if (item.isPullRequest) {
      log(`Recovering PR #${item.number}: back to ${LABELS.changesRequested.name}`);
      await github.swapLabels(item.number, [LABELS.inProgress.name], [LABELS.changesRequested.name]);
    } else if (!issuesWithPull.has(item.number)) {
      log(`Recovering issue #${item.number}: back to ${LABELS.readyEngineering.name}`);
      await github.swapLabels(item.number, [LABELS.inProgress.name], [LABELS.readyEngineering.name]);
    }
  }
}
