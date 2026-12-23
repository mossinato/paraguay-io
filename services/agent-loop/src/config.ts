export const ROLES = ["pm", "engineer", "qa"] as const;
export type Role = (typeof ROLES)[number];

export type Config = {
  role: Role;
  repo: string;
  baseBranch: string;
  cursorApiKey: string;
  model: string;
  maxIterations: number;
  pollIntervalMs: number;
  runTimeoutMs: number;
  workspaceDir: string;
  repoDir: string;
  rawDataMount: string;
  gitName: string;
  gitEmail: string;
};

export class ConfigError extends Error {}

function required(name: string): string {
  const value = process.env[name]?.trim();
  if (!value) {
    throw new ConfigError(`${name} is not set. Copy .env.example to .env and fill it in.`);
  }
  return value;
}

function optional(name: string, fallback: string): string {
  return process.env[name]?.trim() || fallback;
}

function positiveInt(name: string, fallback: number): number {
  const raw = process.env[name]?.trim();
  if (!raw) {
    return fallback;
  }
  const value = Number.parseInt(raw, 10);
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer, got "${raw}"`);
  }
  return value;
}

export function parseRole(value: string | undefined): Role {
  const role = ROLES.find((candidate) => candidate === value);
  if (!role) {
    throw new Error(`Usage: main.ts <${ROLES.join("|")}>`);
  }
  return role;
}

export function loadConfig(role: Role): Config {
  required("GH_TOKEN");
  const repo = required("AGENT_REPO");
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error(`AGENT_REPO must look like owner/name, got "${repo}"`);
  }
  const workspaceDir = optional("WORKSPACE_DIR", "/workspace");
  const modelVariable = `AGENT_MODEL_${role.toUpperCase()}`;

  return {
    role,
    repo,
    baseBranch: optional("AGENT_BASE_BRANCH", "main"),
    cursorApiKey: required("CURSOR_API_KEY"),
    model: optional(modelVariable, "composer-2.5"),
    maxIterations: positiveInt("AGENT_MAX_ITERATIONS", 4),
    pollIntervalMs: positiveInt("AGENT_POLL_SECONDS", 60) * 1000,
    runTimeoutMs: positiveInt("AGENT_RUN_TIMEOUT_MINUTES", 60) * 60 * 1000,
    workspaceDir,
    repoDir: `${workspaceDir}/${repo.split("/")[1]}`,
    rawDataMount: optional("RAW_DATA_MOUNT", "/data/raw"),
    gitName: optional("AGENT_GIT_NAME", "paraguay-io-agent"),
    gitEmail: optional("AGENT_GIT_EMAIL", "paraguay-io-agent@users.noreply.github.com"),
  };
}
