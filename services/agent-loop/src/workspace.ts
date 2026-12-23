import { existsSync, lstatSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { Config } from "./config.ts";
import { exec } from "./exec.ts";
import { log } from "./log.ts";

export const SCRATCH_DIR = ".agent-loop";

const LOCAL_EXCLUDES = ["/data/raw", `/${SCRATCH_DIR}/`];

export class Workspace {
  private readonly config: Config;

  constructor(config: Config) {
    this.config = config;
  }

  get dir(): string {
    return this.config.repoDir;
  }

  private git(args: string[], allowFailure = false) {
    return exec("git", args, { cwd: this.dir, allowFailure });
  }

  async init(): Promise<void> {
    await exec("gh", ["auth", "setup-git"]);
    mkdirSync(this.config.workspaceDir, { recursive: true });
    if (!existsSync(join(this.dir, ".git"))) {
      log(`Cloning ${this.config.repo} into ${this.dir}`);
      await exec("git", ["clone", `https://github.com/${this.config.repo}.git`, this.dir]);
    }
    await this.git(["config", "user.name", this.config.gitName]);
    await this.git(["config", "user.email", this.config.gitEmail]);

    const excludeFile = join(this.dir, ".git", "info", "exclude");
    const current = existsSync(excludeFile) ? readFileSync(excludeFile, "utf8") : "";
    const missing = LOCAL_EXCLUDES.filter((line) => !current.split("\n").includes(line));
    if (missing.length > 0) {
      writeFileSync(excludeFile, `${current.trimEnd()}\n${missing.join("\n")}\n`);
    }
  }

  private linkRawData(): void {
    if (!existsSync(this.config.rawDataMount)) {
      return;
    }
    const link = join(this.dir, "data", "raw");
    if (existsSync(link) || isSymlink(link)) {
      return;
    }
    mkdirSync(join(this.dir, "data"), { recursive: true });
    symlinkSync(this.config.rawDataMount, link);
  }

  private async clean(): Promise<void> {
    await this.git(["reset", "--hard"]);
    await this.git(["clean", "-fd"]);
    rmSync(join(this.dir, SCRATCH_DIR), { recursive: true, force: true });
    mkdirSync(join(this.dir, SCRATCH_DIR), { recursive: true });
    this.linkRawData();
  }

  async checkoutBase(): Promise<void> {
    await this.git(["fetch", "origin", "--prune"]);
    await this.clean();
    await this.git(["checkout", "-B", this.config.baseBranch, `origin/${this.config.baseBranch}`]);
  }

  async createBranch(branch: string): Promise<void> {
    await this.checkoutBase();
    await this.git(["checkout", "-B", branch, `origin/${this.config.baseBranch}`]);
  }

  async checkoutRemoteBranch(branch: string): Promise<void> {
    await this.git(["fetch", "origin", "--prune"]);
    await this.clean();
    await this.git(["checkout", "-B", branch, `origin/${branch}`]);
  }

  async discardChanges(): Promise<void> {
    await this.clean();
  }

  async hasUncommittedChanges(): Promise<boolean> {
    const { stdout } = await this.git(["status", "--porcelain"]);
    return stdout.trim() !== "";
  }

  async commitAll(message: string): Promise<boolean> {
    await this.git(["add", "-A"]);
    const staged = await this.git(["diff", "--cached", "--quiet"], true);
    if (staged.code === 0) {
      return false;
    }
    await this.git(["commit", "-m", message]);
    return true;
  }

  async commitsAhead(ref: string): Promise<number> {
    const { stdout } = await this.git(["rev-list", "--count", `${ref}..HEAD`]);
    return Number.parseInt(stdout.trim(), 10);
  }

  async headSha(): Promise<string> {
    return (await this.git(["rev-parse", "HEAD"])).stdout.trim();
  }

  async push(branch: string): Promise<void> {
    if (branch === this.config.baseBranch) {
      throw new Error(`Refusing to push to the base branch ${branch}`);
    }
    await this.git(["push", "--force-with-lease", "-u", "origin", `HEAD:refs/heads/${branch}`]);
  }

  scratchPath(name: string): string {
    return join(this.dir, SCRATCH_DIR, name);
  }
}

function isSymlink(path: string): boolean {
  try {
    return lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}

export function slugify(text: string, maxLength = 40): string {
  return (
    text
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, maxLength)
      .replace(/-+$/g, "") || "task"
  );
}
