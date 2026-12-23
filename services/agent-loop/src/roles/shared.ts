import { readMarker, type Comment, type GitHub, type Item, type PullRequest } from "../github.ts";

export const ENGINEER_ITERATION_KEY = "engineer-iteration";
export const QA_VERDICT_KEY = "qa-verdict";
export const ISSUE_KEY = "issue";

export function engineerIterations(comments: Comment[]): number {
  return comments.filter((comment) => readMarker(comment.body, ENGINEER_ITERATION_KEY) !== undefined).length;
}

export function linkedIssueNumber(pull: Item): number | undefined {
  const value = readMarker(pull.body, ISSUE_KEY);
  return value ? Number.parseInt(value, 10) : undefined;
}

export async function linkedIssue(github: GitHub, pull: Item): Promise<Item | undefined> {
  const number = linkedIssueNumber(pull);
  if (number === undefined) {
    return undefined;
  }
  try {
    return await github.getItem(number);
  } catch {
    return undefined;
  }
}

export function lastIndexWithMarker(comments: Comment[], key: string): number {
  for (let index = comments.length - 1; index >= 0; index -= 1) {
    const comment = comments[index];
    if (comment && readMarker(comment.body, key) !== undefined) {
      return index;
    }
  }
  return -1;
}

export function describeOutcomeFailure(status: string, error: string | undefined): string {
  return `The agent run ended with status \`${status}\`.${error ? `\n\n\`\`\`\n${error}\n\`\`\`` : ""}`;
}

export type { PullRequest };
