import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const tracesPath = path.join(repoRoot, "artifacts", "eval_runs", "model_eval_results.jsonl");

type TraceRow = Record<string, unknown>;

function readRows(): TraceRow[] {
  if (!fs.existsSync(tracesPath)) return [];
  return fs.readFileSync(tracesPath, "utf8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => {
      try {
        return JSON.parse(line) as TraceRow;
      } catch {
        return null;
      }
    })
    .filter((row): row is TraceRow => Boolean(row));
}

function words(text: string) {
  return text.split(/\s+/).filter(Boolean);
}

function tokenDiversity(text: string) {
  const items = words(text);
  if (items.length === 0) return 0;
  return new Set(items.map((item) => item.toLowerCase())).size / items.length;
}

export function getDiagnosticsSummary() {
  const rows = readRows();
  const generations = rows.filter((row) => row.test_type === "generation");
  const nextTokens = rows.filter((row) => row.test_type === "next_token");
  const failures = rows.filter((row) => row.status && row.status !== "ok");

  const generationLengths = generations.map((row) => Number((row.metadata as Record<string, unknown> | undefined)?.token_count ?? 0)).filter((value) => Number.isFinite(value));
  const diversityRows = generations.map((row) => ({
    prompt: String(row.prompt ?? ""),
    diversity: tokenDiversity(String(row.generated_output ?? "")),
    generatedOutput: String(row.generated_output ?? ""),
  }));
  const confidenceRows = nextTokens.map((row) => ({
    prompt: String(row.prompt ?? ""),
    confidence: Number((row.metadata as Record<string, unknown> | undefined)?.confidence ?? 0),
    entropy: Number((row.metadata as Record<string, unknown> | undefined)?.entropy ?? 0),
    margin: Number((row.metadata as Record<string, unknown> | undefined)?.top_1_margin ?? 0),
  }));

  return {
    generatedAt: new Date().toISOString(),
    totals: {
      traces: rows.length,
      generations: generations.length,
      nextTokens: nextTokens.length,
      failures: failures.length,
    },
    lengthSummary: {
      average: generationLengths.length ? generationLengths.reduce((sum, item) => sum + item, 0) / generationLengths.length : 0,
      max: generationLengths.length ? Math.max(...generationLengths) : 0,
      min: generationLengths.length ? Math.min(...generationLengths) : 0,
    },
    confidenceRows: confidenceRows.slice(-12),
    diversityRows: diversityRows.slice(-12),
    failureRows: failures.slice(-8),
  };
}
