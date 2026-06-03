import { execFile } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

export const dynamic = "force-dynamic";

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

function normalizeSmokeTest(raw: unknown) {
  if (!raw || typeof raw !== "object") return null;
  const payload = raw as Record<string, unknown>;
  return {
    status: payload.status ?? "unknown",
    checkpointPath: payload.checkpoint_path ?? payload.checkpointPath ?? "",
    checkpointStep: payload.checkpoint_step ?? payload.checkpointStep ?? null,
    tokenizerStatus: payload.tokenizer_status ?? payload.tokenizerStatus ?? "unknown",
    warnings: Array.isArray(payload.warnings) ? payload.warnings : [],
    errors: Array.isArray(payload.errors) ? payload.errors : [],
    tests: payload.tests && typeof payload.tests === "object" ? payload.tests : {},
    durationSeconds: payload.duration_seconds ?? payload.durationSeconds ?? null,
    modelCfg: payload.model_cfg ?? payload.modelCfg ?? null,
  };
}

export async function POST() {
  const repoRoot = path.resolve(process.cwd(), "..");
  const python = process.env.MLWORKSHOP_PYTHON ?? "/opt/anaconda3/bin/python";
  const reportPath = path.join(
    repoRoot,
    "artifacts_transformer",
    "evals",
    "small_frontier_dense",
    "base_pretrain",
    "smoke_test_report.json",
  );

  try {
    const { stdout, stderr } = await execFileAsync(
      python,
      [
        "scripts/test_base_model_checkpoint.py",
        "--repo-root",
        repoRoot,
        "--seq-len",
        "8",
        "--batch-size",
        "1",
        "--write",
        reportPath,
      ],
      {
        cwd: repoRoot,
        timeout: 180_000,
        maxBuffer: 1024 * 1024 * 8,
      },
    );
    const parsed = normalizeSmokeTest(parseJsonFromStdout(stdout));
    return Response.json({
      ok: true,
      stdout: parsed,
      rawStdout: parsed ? undefined : stdout,
      stderr,
      reportPath: path.relative(repoRoot, reportPath),
    });
  } catch (error) {
    const err = error as Error & { stdout?: string; stderr?: string; code?: number };
    const parsed = normalizeSmokeTest(parseJsonFromStdout(err.stdout));
    return Response.json(
      {
        ok: false,
        error: err.message,
        code: err.code ?? null,
        stdout: parsed,
        rawStdout: parsed ? undefined : err.stdout,
        stderr: err.stderr,
        reportPath: path.relative(repoRoot, reportPath),
      },
      { status: 500 },
    );
  }
}
