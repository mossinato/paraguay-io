import { exec } from "./exec.ts";

export const LABELS = {
  idea: { name: "idea", color: "fbca04", description: "Product idea for the product manager agent" },
  pmPlanned: { name: "pm:planned", color: "c5def5", description: "Idea already broken into issues" },
  backlog: { name: "agent:backlog", color: "ededed", description: "Queued; promoted after the previous agent PR merges" },
  readyEngineering: { name: "ready:engineering", color: "0e8a16", description: "Ready for the engineer agent" },
  inProgress: { name: "in-progress", color: "1d76db", description: "An agent is working on it" },
  agentPr: { name: "agent:pr", color: "5319e7", description: "Pull request owned by the agent loop" },
  readyQa: { name: "ready:qa", color: "d93f0b", description: "Waiting for the QA agent" },
  qaRunning: { name: "qa:running", color: "f9d0c4", description: "QA agent is testing" },
  changesRequested: { name: "changes:requested", color: "e99695", description: "Engineer agent must address feedback" },
  qaPassed: { name: "qa:passed", color: "0e8a16", description: "QA agent passed; waiting for human review" },
  needsHuman: { name: "needs:human", color: "b60205", description: "Agent loop stopped; a human must decide" },
} as const;

export type Item = {
  number: number;
  title: string;
  body: string;
  labels: string[];
  isPullRequest: boolean;
  url: string;
};

export type Comment = {
  id: number;
  body: string;
  author: string;
  createdAt: string;
};

export type PullRequest = Item & {
  headRef: string;
  draft: boolean;
};

type RestLabel = { name: string };
type RestIssue = {
  number: number;
  title: string;
  body: string | null;
  labels: RestLabel[];
  pull_request?: unknown;
  html_url: string;
};
type RestComment = {
  id: number;
  body: string | null;
  user: { login: string } | null;
  created_at: string;
};
type RestPull = RestIssue & { head: { ref: string }; draft: boolean };
type RestReview = RestComment & { state: string; submitted_at: string | null };

const MAX_COMMENT_LENGTH = 60_000;

export function truncate(text: string, max = MAX_COMMENT_LENGTH): string {
  return text.length <= max ? text : `${text.slice(0, max)}\n\n…(truncated)`;
}

function toItem(issue: RestIssue): Item {
  return {
    number: issue.number,
    title: issue.title,
    body: issue.body ?? "",
    labels: issue.labels.map((label) => label.name),
    isPullRequest: issue.pull_request !== undefined,
    url: issue.html_url,
  };
}

export class GitHub {
  readonly repo: string;

  constructor(repo: string) {
    this.repo = repo;
  }

  private async api<T>(method: string, path: string, body?: unknown): Promise<T> {
    const args = ["api", "--method", method, path, "-H", "Accept: application/vnd.github+json"];
    if (body !== undefined) {
      args.push("--input", "-");
    }
    const { stdout } = await exec("gh", args, { input: body === undefined ? "" : JSON.stringify(body) });
    return (stdout.trim() ? JSON.parse(stdout) : undefined) as T;
  }

  private async paginate<T>(path: string): Promise<T[]> {
    const { stdout } = await exec("gh", ["api", "--paginate", "--slurp", path]);
    const pages = JSON.parse(stdout) as T[][];
    return pages.flat();
  }

  async ensureLabels(): Promise<void> {
    const existing = new Set(
      (await this.paginate<RestLabel>(`repos/${this.repo}/labels?per_page=100`)).map((label) => label.name),
    );
    for (const label of Object.values(LABELS)) {
      if (existing.has(label.name)) {
        continue;
      }
      try {
        await this.api("POST", `repos/${this.repo}/labels`, label);
      } catch (error) {
        // Another worker may have created it first; GitHub answers 422 for an existing label.
        if (!String(error).includes("HTTP 422")) {
          throw error;
        }
      }
    }
  }

  async listOpen(label: string): Promise<Item[]> {
    const query = new URLSearchParams({ labels: label, state: "open", per_page: "100", sort: "created", direction: "asc" });
    const issues = await this.paginate<RestIssue>(`repos/${this.repo}/issues?${query}`);
    return issues.map(toItem);
  }

  async getItem(number: number): Promise<Item> {
    return toItem(await this.api<RestIssue>("GET", `repos/${this.repo}/issues/${number}`));
  }

  async getPull(number: number): Promise<PullRequest> {
    const pull = await this.api<RestPull>("GET", `repos/${this.repo}/pulls/${number}`);
    return { ...toItem({ ...pull, pull_request: {} }), headRef: pull.head.ref, draft: pull.draft };
  }

  async addLabels(number: number, labels: string[]): Promise<void> {
    if (labels.length > 0) {
      await this.api("POST", `repos/${this.repo}/issues/${number}/labels`, { labels });
    }
  }

  async removeLabels(number: number, labels: string[]): Promise<void> {
    const current = new Set((await this.getItem(number)).labels);
    for (const label of labels) {
      if (current.has(label)) {
        await this.api("DELETE", `repos/${this.repo}/issues/${number}/labels/${encodeURIComponent(label)}`);
      }
    }
  }

  async swapLabels(number: number, remove: string[], add: string[]): Promise<void> {
    await this.removeLabels(number, remove);
    await this.addLabels(number, add);
  }

  async comment(number: number, body: string): Promise<void> {
    await this.api("POST", `repos/${this.repo}/issues/${number}/comments`, { body: truncate(body) });
  }

  async listComments(number: number): Promise<Comment[]> {
    const comments = await this.paginate<RestComment>(`repos/${this.repo}/issues/${number}/comments?per_page=100`);
    return comments.map((comment) => ({
      id: comment.id,
      body: comment.body ?? "",
      author: comment.user?.login ?? "unknown",
      createdAt: comment.created_at,
    }));
  }

  async listReviewFeedback(number: number): Promise<Comment[]> {
    const reviews = await this.paginate<RestReview>(`repos/${this.repo}/pulls/${number}/reviews?per_page=100`);
    const inline = await this.paginate<RestComment & { path?: string; line?: number | null }>(
      `repos/${this.repo}/pulls/${number}/comments?per_page=100`,
    );
    return [
      ...reviews
        .filter((review) => (review.body ?? "").trim() !== "")
        .map((review) => ({
          id: review.id,
          body: `Review (${review.state}): ${review.body ?? ""}`,
          author: review.user?.login ?? "unknown",
          createdAt: review.submitted_at ?? review.created_at,
        })),
      ...inline.map((comment) => ({
        id: comment.id,
        body: `Inline comment on ${comment.path ?? "?"}${comment.line ? `:${comment.line}` : ""}: ${comment.body ?? ""}`,
        author: comment.user?.login ?? "unknown",
        createdAt: comment.created_at,
      })),
    ];
  }

  async createIssue(title: string, body: string, labels: string[]): Promise<Item> {
    return toItem(await this.api<RestIssue>("POST", `repos/${this.repo}/issues`, { title, body: truncate(body), labels }));
  }

  async createDraftPull(title: string, head: string, base: string, body: string): Promise<PullRequest> {
    const pull = await this.api<RestPull>("POST", `repos/${this.repo}/pulls`, {
      title,
      head,
      base,
      body: truncate(body),
      draft: true,
    });
    return this.getPull(pull.number);
  }

  async markReadyForReview(number: number): Promise<void> {
    await exec("gh", ["pr", "ready", String(number), "--repo", this.repo]);
  }
}

const MARKER_PREFIX = "agent-loop:";

export function marker(key: string, value: string | number): string {
  return `<!-- ${MARKER_PREFIX}${key}=${value} -->`;
}

export function readMarker(text: string, key: string): string | undefined {
  const match = new RegExp(`<!-- ${MARKER_PREFIX}${key}=([^\\s>]+) -->`).exec(text);
  return match?.[1];
}

export function isAgentComment(text: string): boolean {
  return text.includes(`<!-- ${MARKER_PREFIX}`);
}
