import { spawn } from "node:child_process";

export type ExecOptions = {
  cwd?: string;
  input?: string;
  allowFailure?: boolean;
};

export type ExecResult = {
  code: number;
  stdout: string;
  stderr: string;
};

export function exec(command: string, args: string[], options: ExecOptions = {}): Promise<ExecResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd: options.cwd,
      env: process.env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => {
      const result = { code: code ?? 1, stdout, stderr };
      if (result.code !== 0 && !options.allowFailure) {
        reject(new Error(`${command} ${args.join(" ")} exited with ${result.code}: ${stderr.trim() || stdout.trim()}`));
        return;
      }
      resolve(result);
    });
    child.stdin.end(options.input ?? "");
  });
}
