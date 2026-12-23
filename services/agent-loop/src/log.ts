let prefix = "agent-loop";

export function setLogPrefix(value: string): void {
  prefix = value;
}

export function log(message: string): void {
  console.log(`${new Date().toISOString()} [${prefix}] ${message}`);
}

export function logError(message: string, error: unknown): void {
  const detail = error instanceof Error ? (error.stack ?? error.message) : String(error);
  console.error(`${new Date().toISOString()} [${prefix}] ${message}: ${detail}`);
}
