import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "run_model_eval_smoke.py"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const evalRoot = path.join(repoRoot, "artifacts", "eval_runs");
const latestSmokePath = path.join(evalRoot, "latest_smoke_eval.json");
const savedResultsPath = path.join(evalRoot, "model_eval_results.jsonl");

export type EvalRecord = {
  id?: string;
  timestamp?: string;
  test_type?: string;
  testType?: string;
  status?: string;
  prompt?: string;
  expected_answer?: string | null;
  expectedAnswer?: string | null;
  generated_output?: string | null;
  generatedOutput?: string | null;
  top_tokens?: Array<Record<string, unknown>>;
  topTokens?: Array<Record<string, unknown>>;
  inference_config?: Record<string, unknown>;
  latency_ms?: number | null;
  latencyMs?: number | null;
  warnings?: string[];
  errors?: string[];
  metadata?: Record<string, unknown>;
  source?: "live" | "slurm_artifact";
  sourceLabel?: string;
};

export type SmokeEvalSnapshot = {
  schema_version: string;
  generated_at: string;
  source: string;
  job: Record<string, unknown>;
  model: Record<string, unknown>;
  runtime: Record<string, unknown>;
  smoke_test?: Record<string, unknown> | null;
  status_result: Record<string, unknown>;
  next_token?: EvalRecord | null;
  generation?: EvalRecord | null;
  cloze?: Record<string, unknown> | null;
  sentence_suite?: Record<string, unknown> | null;
  saved_results_path?: string | null;
  warnings: string[];
  errors: string[];
};

function readJson<T>(filePath: string): T | null {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
  } catch {
    return null;
  }
}

export function getLatestSmokeEvalSnapshot(): SmokeEvalSnapshot | null {
  return readJson<SmokeEvalSnapshot>(latestSmokePath);
}

export function canRunLiveInference() {
  return Boolean(process.env.SLURM_JOB_ID || process.env.MLWORKSHOP_FORCE_LIVE_INFERENCE === "1");
}

export function slurmEvalCommand() {
  return "sbatch scripts/mlworkshop_eval_smoke.slurm";
}

export function latestSmokeLabel(snapshot: SmokeEvalSnapshot | null) {
  if (!snapshot) return "Not yet run";
  const jobId = typeof snapshot.job?.job_id === "string" ? snapshot.job.job_id : snapshot.job?.job_id;
  const node = typeof snapshot.job?.node === "string" ? snapshot.job.node : null;
  return `Slurm smoke${jobId ? ` #${jobId}` : ""}${node ? ` on ${node}` : ""}`;
}

export function annotateArtifactRecord(record: EvalRecord | null | undefined, snapshot: SmokeEvalSnapshot | null, fallbackNote?: string): EvalRecord | null {
  if (!record) return null;
  const warnings = Array.isArray(record.warnings) ? [...record.warnings] : [];
  if (fallbackNote) warnings.unshift(fallbackNote);
  return {
    ...record,
    warnings,
    source: "slurm_artifact",
    sourceLabel: latestSmokeLabel(snapshot),
  };
}

export function loadSavedEvalResults(limit = Number.POSITIVE_INFINITY): EvalRecord[] {
  if (!fs.existsSync(savedResultsPath)) return [];
  const rows: EvalRecord[] = [];
  for (const line of fs.readFileSync(savedResultsPath, "utf8").split(/\r?\n/)) {
    if (!line.trim()) continue;
    try {
      const payload = JSON.parse(line);
      if (payload && typeof payload === "object") {
        rows.push(payload as EvalRecord);
      }
    } catch {
      // ignore malformed rows
    }
  }
  const bounded = Number.isFinite(limit) ? rows.slice(-limit) : rows;
  return bounded.reverse();
}

export function latestSmokeLogSummary() {
  const logsDir = path.join(repoRoot, "logs");
  if (!fs.existsSync(logsDir)) return null;
  const logFiles = fs.readdirSync(logsDir)
    .filter((name) => name.startsWith("mlworkshop_eval_smoke-") && name.endsWith(".out"))
    .sort();
  if (logFiles.length === 0) return null;
  const latest = logFiles.at(-1);
  if (!latest) return null;
  const filePath = path.join(logsDir, latest);
  const lines = fs.readFileSync(filePath, "utf8").split(/\r?\n/).filter(Boolean);
  return {
    path: path.relative(repoRoot, filePath),
    lineCount: lines.length,
    lastLines: lines.slice(-12),
  };
}
