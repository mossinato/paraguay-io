import type { Config } from "./config.ts";
import type { Comment, Item } from "./github.ts";
import { SCRATCH_DIR } from "./workspace.ts";

function loopRules(config: Config, roleFiles: string[]): string {
  return `## How this run works
You are one worker in an automated product loop (product manager -> engineer -> QA -> human approval) for the paraguay-io repository (${config.repo}).
Your working directory is a git clone of the repository. Follow AGENTS.md and .cursor/rules/ for project conventions.
Use ${roleFiles.map((file) => `\`${file}\``).join(" and ")} for role guidance on technical standards and checklists.

These loop rules override any handoff, label, branch, or pull request instructions in those role files:
- Do not run \`gh\`, do not create or edit issues, pull requests, labels, or comments. The orchestrator does that from your output.
- Do not push, do not switch branches, and do not rewrite git history. The orchestrator commits and pushes.
- Write all repository content in English.
- Raw INE files, when present, are mounted read-only at \`data/raw/\` (one ZIP per department with KML layers such as districts, neighborhoods, and city blocks). Never commit raw data. If a task needs data that is not there, fetch it from its official public source in a repeatable script and document the source URL and capture date.
- \`${SCRATCH_DIR}/\` is a scratch folder that git ignores. Use it only for the output files this prompt asks for.`;
}

function issueBlock(issue: Item): string {
  return `### Issue #${issue.number}: ${issue.title}\n\n${issue.body.trim() || "(no description)"}`;
}

export function productManagerPrompt(config: Config, idea: Item, planFile: string): string {
  return `You are the product manager agent for paraguay-io.

${loopRules(config, [".cursor/agents/product-manager.md"])}

## Your task
Turn this product idea into a short, ordered list of GitHub issues that an engineer agent can deliver one pull request at a time.

${issueBlock(idea)}

Before planning, inspect the repository (app code in \`src/\`, scripts in \`scripts/\`, published data in \`public/data/\`, \`.cursor/rules/project.mdc\`) and list what exists under \`data/raw/\` so the plan matches what is actually available.

Planning rules:
- Between 1 and 6 issues. Each must fit in one small pull request and be testable on its own after the previous ones merge.
- Order them by execution order. Data pipeline work comes before the UI that consumes it.
- Each issue body is Markdown with these sections: **Problem and user value**, **Data contract** (files, properties, CRS), **Acceptance criteria** (a checklist QA can verify without guessing, including the exact commands to run), and **Out of scope**.
- Name data sources explicitly and flag any caveats (for example, census year and geographic level).

Do not change any repository files except the plan file.

## Required output
Write the plan as JSON to \`${planFile}\` with exactly this shape:

\`\`\`json
{
  "summary": "Two or three sentences describing the plan.",
  "issues": [
    { "title": "Short imperative title", "body": "Markdown body with the four sections" }
  ]
}
\`\`\`

Then reply with a short summary of the plan.`;
}

export function engineerImplementPrompt(config: Config, issue: Item, branch: string): string {
  return `You are the engineer agent for paraguay-io. You handle both the web app and the data pipeline.

${loopRules(config, [".cursor/agents/software-engineer.md", ".cursor/agents/data-scientist.md"])}

## Your task
You are on branch \`${branch}\`. Implement this issue completely:

${issueBlock(issue)}

Work rules:
- Keep the change scoped to the issue. Prefer small, focused commits with English messages; anything you leave uncommitted is committed for you.
- Run every check the acceptance criteria name, plus \`pnpm install --frozen-lockfile\`, \`pnpm lint\`, \`pnpm exec tsc --noEmit\`, and \`pnpm build\` when the web app changes, and the Python checks from the project rules when the pipeline changes. Fix failures before you finish.
- If you start a server or background process, stop it before you finish.

## Required output
Reply with the pull request description in Markdown, with these sections: **Summary**, **Acceptance criteria** (each item with done or not done), **Data files**, **Checks run** (command and result), and **How to test**.`;
}

export function engineerFixPrompt(
  config: Config,
  issue: Item | undefined,
  branch: string,
  iteration: number,
  feedback: Comment[],
): string {
  const feedbackText = feedback
    .map((comment) => `---\nFrom ${comment.author} at ${comment.createdAt}:\n\n${comment.body.trim()}`)
    .join("\n\n");
  return `You are the engineer agent for paraguay-io. You handle both the web app and the data pipeline.

${loopRules(config, [".cursor/agents/software-engineer.md", ".cursor/agents/data-scientist.md"])}

## Your task
You are on branch \`${branch}\`, which already has a pull request. This is iteration ${iteration} of at most ${config.maxIterations}.
Address the feedback below. Fix every Blocker and Major finding; fix Minor findings when cheap.

${issue ? issueBlock(issue) : "(The linked issue could not be found; use the pull request feedback.)"}

## Feedback to address
${feedbackText || "(No feedback text was found. Re-run the acceptance criteria checks and fix what fails.)"}

Run the same checks as before and fix failures before you finish.

## Required output
Reply in Markdown with **Changes in this iteration** (each finding and how you addressed it) and **Checks run** (command and result).`;
}

export function qaPrompt(
  config: Config,
  issue: Item | undefined,
  pullNumber: number,
  iteration: number,
  reportFile: string,
): string {
  return `You are the QA agent for paraguay-io.

${loopRules(config, [".cursor/agents/qa-engineer.md"])}

## Your task
Test pull request #${pullNumber}, which is checked out in your working directory. This is iteration ${iteration} of at most ${config.maxIterations}.

${issue ? issueBlock(issue) : "(The linked issue could not be found; review the pull request against the project rules.)"}

Testing rules:
- Verify every acceptance criterion one by one, using the commands it names.
- Run \`pnpm install --frozen-lockfile\`, \`pnpm lint\`, \`pnpm exec tsc --noEmit\`, and \`pnpm build\`. Run the Python checks from the project rules when the pipeline changed.
- For web changes, start the production server on port 3100 (\`pnpm start -p 3100\`), request the page and every data file it loads with \`curl\`, check for HTTP errors, then stop the server.
- For web changes, also drive a real browser. Chromium is installed at \`$CHROMIUM_PATH\` (\`/usr/bin/chromium\`). Launch it headless with \`--no-sandbox --disable-gpu\`, open \`http://127.0.0.1:3100\`, and check: the map starts on Asunción, layer toggles do not move the camera, population popups show the clicked area's numbers and close when their layer is turned off, "Show all of Paraguay" fits the country, the flood layer and place labels stay visible under the population fill, and the console has no errors. Save screenshots under \`${SCRATCH_DIR}/\` and name them in the report. A browser check that could not run is a failed check, not a skipped one.
- For GeoJSON changes, parse every changed file and check: valid JSON, EPSG:4326 with [longitude, latitude] order inside Paraguay (longitude -63 to -54, latitude -28 to -19), no NaN or Infinity, required properties present, and file size under 10 MB.
- Do not change tracked files. You are testing, not fixing.

## Required output
Write your report as JSON to \`${reportFile}\` with exactly this shape:

\`\`\`json
{
  "verdict": "PASS",
  "summary": "One or two sentences.",
  "criteria": [{ "criterion": "Text of the acceptance criterion", "status": "OK", "notes": "Evidence" }],
  "checks": [{ "name": "pnpm build", "result": "passed", "notes": "" }],
  "findings": [{ "severity": "Major", "title": "Short title", "steps": "Exact reproduction steps", "expected": "...", "actual": "..." }]
}
\`\`\`

\`verdict\` is "PASS" or "FAIL"; criterion \`status\` is "OK" or "FAILED"; check \`result\` is "passed", "failed", or "skipped"; finding \`severity\` is "Blocker", "Major", or "Minor".
Use FAIL when any acceptance criterion fails or any Blocker or Major finding exists. Then reply with a one-paragraph summary.`;
}
