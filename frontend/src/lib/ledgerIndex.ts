import fs from "node:fs";
import path from "node:path";

export type LedgerEventType =
  | "eval_trace"
  | "physics_run"
  | "physics_comparison"
  | "model_runtime"
  | "hpc_job"
  | "slurm_submission"
  | "report"
  | "research_note"
  | "artifact_export"
  | "planning_episode";

export type LedgerEventRecord = {
  event_type: LedgerEventType;
  id: string;
  domain: string;
  status: string;
  source: string;
  timestamp: string | null;
  title: string;
  path: string | null;
  provenance: Record<string, unknown>;
  warnings: string[];
  operational: boolean;
};

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts")) ? cwd : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const ledgerIndexPath = path.join(repoRoot, "artifacts", "state_space", "ledger_index.jsonl");

export function getLedgerIndexPath() {
  return path.relative(repoRoot, ledgerIndexPath);
}

export function loadLedgerEvents(): LedgerEventRecord[] {
  if (!fs.existsSync(ledgerIndexPath)) return [];
  return fs.readFileSync(ledgerIndexPath, "utf8")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as LedgerEventRecord)
    .sort((a, b) => (b.timestamp ?? "").localeCompare(a.timestamp ?? ""));
}

export function partitionLedgerEvents(events: LedgerEventRecord[]) {
  const liveEvents = events.filter((event) => event.operational);
  const reports = events.filter((event) => event.event_type === "report");
  return { liveEvents, reports };
}
