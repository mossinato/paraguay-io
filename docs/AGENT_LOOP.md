# Agent loop

The agent loop builds the website through GitHub issues and pull requests. Three worker containers run local Cursor agents with the Cursor SDK:

| Container | Agent role file | Picks up | Produces |
| --- | --- | --- | --- |
| `agent-pm` | `.cursor/agents/product-manager.md` | Open issues labeled `idea` | Up to 6 ordered issues labeled `agent:backlog` |
| `agent-engineer` | `.cursor/agents/software-engineer.md` and `data-scientist.md` | `ready:engineering` issues and `changes:requested` PRs | Draft PRs labeled `agent:pr` and `ready:qa` |
| `agent-qa` | `.cursor/agents/qa-engineer.md` | `ready:qa` PRs | A QA report comment with PASS or FAIL |

The workers talk to each other only through GitHub labels, so every step is visible on the issue or pull request. The orchestrator code in `services/agent-loop/` owns git pushes, pull requests, labels, and comments; the agents only change files and run checks.

This local loop replaces the Cursor Automations setup in `AUTOMATIONS_SETUP.md`. Do not run both against the same repository.

## Flow

1. You open an issue describing an idea and add the `idea` label.
2. The product manager agent writes a plan, creates the issues in execution order with `agent:backlog`, comments the plan on the idea, and labels the idea `pm:planned`.
3. When no agent PR is open, nothing is `in-progress`, and nothing is waiting on `needs:human`, the engineer worker promotes the oldest backlog issue to `ready:engineering`.
4. The engineer agent implements it on `agent/issue-<n>-<slug>`, and the orchestrator opens a **draft** PR with `Closes #<n>`.
5. The QA agent checks out the PR, runs the acceptance criteria, lint, typecheck, build, a production server smoke test, a headless Chromium check of the map, and GeoJSON validation, then posts a report.
   - PASS: the PR is marked ready for review and labeled `qa:passed`.
   - FAIL with iterations left: labeled `changes:requested`, and the engineer agent fixes it on the same branch.
   - FAIL on iteration 4 (`AGENT_MAX_ITERATIONS`): the PR stays a draft and gets `needs:human`.
6. **You control the loop by merging.** Review the ready PR and merge it. The linked issue closes, and the engineer worker promotes the next backlog issue.

To send a ready PR back, leave a comment or review describing what to change and add the `changes:requested` label. The next engineer iteration reads every comment and review since its last push. Iterations count toward the same limit.

To unblock a `needs:human` item, fix or close it and remove the `needs:human` label.

The token in `GH_TOKEN` opens the PRs. GitHub does not let an account approve its own PR, so if the token belongs to your account, merging is your approval. Use a separate bot account's token if you want formal approving reviews or branch protection that requires one.

## Setup

1. Copy `.env.example` to `.env` and fill in `POSTGRES_PASSWORD`, `CURSOR_API_KEY`, and `GH_TOKEN`.
   - `CURSOR_API_KEY`: a personal key from [Cursor Dashboard → Integrations](https://cursor.com/dashboard/integrations) with the "Sign in to the Cursor CLI and SDK" scope.
   - `GH_TOKEN`: a GitHub token that can push branches and write issues and pull requests on `AGENT_REPO`.
2. Start Docker Desktop.
3. Start everything:

   ```bash
   docker compose --profile agents up -d --build
   ```

   The workers create the labels they need on first start.
4. Open an issue with the `idea` label, for example:

   ```bash
   gh issue create --label idea --title "Include INE census data" \
     --body "Show INE census population by department and district on the map, starting with Asunción."
   ```

## Operate

```bash
docker compose --profile agents logs -f agent-pm agent-engineer agent-qa   # follow the agents
docker stats                                                               # live CPU and memory per container
docker compose --profile agents stop agent-engineer                        # pause one role
docker compose --profile agents down                                       # stop everything, keep data
```

Each worker clones the repository into its own named volume (`pm-workspace`, `engineer-workspace`, `qa-workspace`), so the agents never touch your local checkout. Raw INE files from `RAW_DATA_DIR` are mounted read-only and linked at `data/raw/` inside the engineer and QA clones.

If a container restarts mid-task, the engineer and QA workers put `in-progress` and `qa:running` items back in their queues on startup.

## Configuration

All settings are environment variables in `.env`; see `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENT_MAX_ITERATIONS` | `4` | Engineer iterations per PR before it stays a draft with `needs:human` |
| `AGENT_POLL_SECONDS` | `60` | How often idle workers check GitHub |
| `AGENT_RUN_TIMEOUT_MINUTES` | `60` | A single agent run is cancelled after this long |
| `AGENT_MODEL_PM`, `AGENT_MODEL_ENGINEER`, `AGENT_MODEL_QA` | `composer-2.5` | Model per role |

## Develop the orchestrator

```bash
cd services/agent-loop
pnpm install --ignore-workspace
pnpm typecheck
```

Node 24 runs the TypeScript sources directly, so there is no build step.
