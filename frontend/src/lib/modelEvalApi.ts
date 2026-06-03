import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

export const repoRoot = path.resolve(process.cwd(), "..");

function parseJsonFromStdout(stdout: string | undefined) {
  if (!stdout) return null;
  try {
    return JSON.parse(stdout);
  } catch {
    const start = stdout.indexOf("{");
    const end = stdout.lastIndexOf("}");
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(stdout.slice(start, end + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

export async function runModelEvalAction(action: string, payload: Record<string, unknown> = {}) {
  const python = process.env.MLWORKSHOP_PYTHON ?? "/opt/anaconda3/bin/python";
  const requestDir = path.join(repoRoot, "artifacts", "eval_runs", "requests");
  fs.mkdirSync(requestDir, { recursive: true });
  const requestPath = path.join(requestDir, `${Date.now()}-${Math.random().toString(16).slice(2)}.json`);
  fs.writeFileSync(requestPath, JSON.stringify(payload), "utf8");

  try {
    const { stdout, stderr } = await execFileAsync(
      python,
      [
        "scripts/model_eval_cli.py",
        "--repo-root",
        repoRoot,
        "--action",
        action,
        "--input",
        requestPath,
      ],
      {
        cwd: repoRoot,
        timeout: 240_000,
        maxBuffer: 1024 * 1024 * 16,
      },
    );
    return {
      ok: true,
      result: parseJsonFromStdout(stdout),
      stderr,
    };
  } catch (error) {
    const err = error as Error & { stdout?: string; stderr?: string; code?: number };
    return {
      ok: false,
      error: err.message,
      code: err.code ?? null,
      result: parseJsonFromStdout(err.stdout),
      rawStdout: err.stdout,
      stderr: err.stderr,
    };
  } finally {
    try {
      fs.unlinkSync(requestPath);
    } catch {
      // Request files are disposable.
    }
  }
}
