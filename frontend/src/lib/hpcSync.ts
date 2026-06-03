import fs from "node:fs";
import path from "node:path";

export type RunHealth =
  | "active-looking"
  | "completed-looking"
  | "failed-looking"
  | "stale"
  | "unknown";

export type SlurmLogSummary = {
  path: string;
  jobId: string | null;
  jobName: string | null;
  host: string | null;
  start: string | null;
  end: string | null;
  pwd: string | null;
  python: string | null;
  torchrun: string | null;
  cudaVisibleDevices: string | null;
  errors: string[];
  warnings: string[];
  lastLines: string[];
  status: RunHealth;
};

export type TrainingMetricRow = Record<string, string | number | boolean | null>;

export type TrainingMetricSeries = {
  path: string;
  rows: TrainingMetricRow[];
  malformedRows: Array<{ line: number; error: string; text?: string }>;
  latestStep: number | null;
  maxStep: number | null;
  latestStage: string | null;
  latestTrainLoss: number | null;
  latestValLoss: number | null;
  latestGradNorm: number | null;
  latestLr: number | null;
  latestTokensPerSec: number | null;
  latestMemoryGib: number | null;
  firstStep: number | null;
  rowCount: number;
};

export type RunImport = {
  id: string;
  sourcePath: string;
  importedAt: string;
  sourceMtime: string | null;
  sourceFiles: string[];
  log: SlurmLogSummary | null;
  metrics: TrainingMetricSeries | null;
  health: RunHealth;
  freshnessHours: number | null;
  warnings: string[];
  notes: string[];
};

export type HpcSyncSummary = {
  generatedAt: string;
  syncRoot: string;
  imports: RunImport[];
  latestImport: RunImport | null;
  warnings: string[];
  safety: {
    manualSyncOnly: true;
    sshDisabled: true;
    slurmMutationDisabled: true;
    checkpointDownloadDisabled: true;
    mode: string;
  };
};

const repoRoot = path.resolve(process.cwd(), "..");
export const defaultSyncRoot = path.join(repoRoot, "hpc_sync");

function readTextLossy(filePath: string) {
  return fs.readFileSync(filePath, "utf8");
}

function latestMtime(filePaths: string[]) {
  if (filePaths.length === 0) return null;
  return Math.max(...filePaths.map((filePath) => fs.statSync(filePath).mtimeMs));
}

function numberOrNull(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function stringOrNull(value: unknown) {
  return typeof value === "string" && value.length > 0 ? value : null;
}

function metricRow(value: unknown): TrainingMetricRow | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  return value as TrainingMetricRow;
}

export function parseSlurmLog(filePath: string): SlurmLogSummary {
  const text = readTextLossy(filePath);
  const lines = text.split(/\r?\n/);
  const name = path.basename(filePath);
  const filenameMatch = name.match(/-(\d+)\.out$/);
  const summary: SlurmLogSummary = {
    path: filePath,
    jobId: filenameMatch?.[1] ?? null,
    jobName: name.endsWith(".out") ? name.replace(/-\d+\.out$/, "") : null,
    host: null,
    start: null,
    end: null,
    pwd: null,
    python: null,
    torchrun: null,
    cudaVisibleDevices: null,
    errors: [],
    warnings: [],
    lastLines: lines.filter(Boolean).slice(-16),
    status: "unknown",
  };

  const fields: Array<[keyof SlurmLogSummary, RegExp]> = [
    ["jobId", /^JOB_ID:\s*(.+)$/],
    ["host", /^HOST:\s*(.+)$/],
    ["start", /^START:\s*(.+)$/],
    ["end", /^END:\s*(.+)$/],
    ["pwd", /^PWD:\s*(.+)$/],
    ["python", /^PYTHON:\s*(.+)$/],
    ["torchrun", /^TORCHRUN:\s*(.+)$/],
    ["cudaVisibleDevices", /^CUDA_VISIBLE_DEVICES:\s*(.+)$/],
  ];

  for (const line of lines) {
    const trimmed = line.trim();
    for (const [key, pattern] of fields) {
      const match = trimmed.match(pattern);
      if (match) {
        (summary[key] as string | null) = match[1].trim();
      }
    }

    const lower = trimmed.toLowerCase();
    if (
      lower.includes("traceback") ||
      lower.includes("runtimeerror") ||
      lower.includes("cuda out of memory") ||
      lower.includes("slurmstepd: error") ||
      lower.includes("exited with exit code") ||
      lower.includes("cancelled") ||
      lower.includes("failed")
    ) {
      summary.errors.push(trimmed);
    } else if (
      lower.includes("warning") ||
      lower.includes("warn:") ||
      lower.includes("no checkpoint found")
    ) {
      summary.warnings.push(trimmed);
    }
  }

  if (summary.errors.length > 0) summary.status = "failed-looking";
  else if (summary.end) summary.status = "completed-looking";
  else if (summary.start || summary.host || summary.jobId) summary.status = "active-looking";

  return summary;
}

export function parseMetricsJsonl(filePath: string): TrainingMetricSeries {
  const rows: TrainingMetricRow[] = [];
  const malformedRows: Array<{ line: number; error: string; text?: string }> = [];
  const text = fs.existsSync(filePath) ? readTextLossy(filePath) : "";
  const lines = text.split(/\r?\n/);

  lines.forEach((line, index) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const parsed = metricRow(JSON.parse(trimmed));
      if (!parsed) {
        malformedRows.push({ line: index + 1, error: "metric row is not a JSON object" });
        return;
      }
      rows.push(parsed);
    } catch (error) {
      malformedRows.push({
        line: index + 1,
        error: error instanceof Error ? error.message : "invalid JSON",
        text: trimmed.slice(0, 240),
      });
    }
  });

  const latest = rows.at(-1);
  const steps = rows
    .map((row) => numberOrNull(row.step))
    .filter((step): step is number => step !== null);

  return {
    path: filePath,
    rows,
    malformedRows,
    latestStep: latest ? numberOrNull(latest.step) : null,
    maxStep: steps.length ? Math.max(...steps) : null,
    latestStage: latest ? stringOrNull(latest.stage) : null,
    latestTrainLoss: latest ? numberOrNull(latest.train_loss) : null,
    latestValLoss: latest ? numberOrNull(latest.val_loss) : null,
    latestGradNorm: latest ? numberOrNull(latest.grad_norm) : null,
    latestLr: latest ? numberOrNull(latest.lr) : null,
    latestTokensPerSec: latest ? numberOrNull(latest.tokens_per_sec) : null,
    latestMemoryGib: latest
      ? numberOrNull(latest.max_memory_gib ?? latest.rank0_max_reserved_gib)
      : null,
    firstStep: steps.length ? Math.min(...steps) : null,
    rowCount: rows.length,
  };
}

function collectImportDirs(syncRoot: string) {
  const dirs = new Set<string>();
  if (!fs.existsSync(syncRoot)) return [];

  function walk(current: string) {
    for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
      const fullPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === "node_modules" || entry.name === ".git") continue;
        walk(fullPath);
      } else if (entry.isFile() && (entry.name === "metrics.jsonl" || entry.name.endsWith(".out"))) {
        dirs.add(current);
      }
    }
  }

  walk(syncRoot);
  return [...dirs].sort();
}

function classifyHealth(
  log: SlurmLogSummary | null,
  metrics: TrainingMetricSeries | null,
  ageHours: number | null,
): RunHealth {
  if (log?.status === "failed-looking") return "failed-looking";
  if (log?.status === "completed-looking") return "completed-looking";
  if (ageHours !== null && ageHours > 24) return "stale";
  if (metrics && metrics.rowCount > 0) return "active-looking";
  if (log) return log.status;
  return "unknown";
}

function buildRunImport(importDir: string, generatedAt: Date, syncRoot: string): RunImport {
  const files = fs.readdirSync(importDir);
  const logFiles = files
    .filter((file) => file.endsWith(".out"))
    .map((file) => path.join(importDir, file))
    .sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs);
  const metricFiles = files
    .filter((file) => file === "metrics.jsonl")
    .map((file) => path.join(importDir, file))
    .sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs);
  const sourceFiles = [...logFiles, ...metricFiles];
  const mtime = latestMtime(sourceFiles);
  const freshnessHours =
    mtime === null ? null : Math.round(((generatedAt.getTime() - mtime) / 3_600_000) * 100) / 100;
  const log = logFiles.length > 0 ? parseSlurmLog(logFiles[logFiles.length - 1]) : null;
  const metrics = metricFiles.length > 0 ? parseMetricsJsonl(metricFiles[metricFiles.length - 1]) : null;
  const warnings: string[] = [];

  if (!log) warnings.push("No Slurm log found in this import snapshot.");
  if (!metrics) warnings.push("No metrics.jsonl found in this import snapshot.");
  if (metrics && metrics.malformedRows.length > 0) {
    warnings.push(`${metrics.malformedRows.length} malformed metric row(s) skipped.`);
  }

  const health = classifyHealth(log, metrics, freshnessHours);
  if (health === "stale") warnings.push("Snapshot is older than 24 hours and may not reflect the remote run.");

  return {
    id: path.relative(syncRoot, importDir) || path.basename(importDir),
    sourcePath: importDir,
    importedAt: generatedAt.toISOString(),
    sourceMtime: mtime === null ? null : new Date(mtime).toISOString(),
    sourceFiles,
    log,
    metrics,
    health,
    freshnessHours,
    warnings,
    notes: [],
  };
}

export function getHpcSyncSummary(syncRoot = defaultSyncRoot): HpcSyncSummary {
  const generatedAt = new Date();
  const warnings: string[] = [];
  let imports: RunImport[] = [];

  if (!fs.existsSync(syncRoot)) {
    warnings.push("Sync root does not exist yet. Create hpc_sync/ and copy Slurm logs/metrics snapshots into it.");
  } else {
    imports = collectImportDirs(syncRoot).map((importDir) => buildRunImport(importDir, generatedAt, syncRoot));
    if (imports.length === 0) {
      warnings.push("No Slurm .out files or metrics.jsonl files found under the sync root.");
    }
  }

  const latestImport = imports.reduce<RunImport | null>((latest, item) => {
    if (!latest) return item;
    return (item.sourceMtime ?? "") > (latest.sourceMtime ?? "") ? item : latest;
  }, null);

  return {
    generatedAt: generatedAt.toISOString(),
    syncRoot,
    imports,
    latestImport,
    warnings,
    safety: {
      manualSyncOnly: true,
      sshDisabled: true,
      slurmMutationDisabled: true,
      checkpointDownloadDisabled: true,
      mode: "snapshot-based, not live remote telemetry",
    },
  };
}

export function latestMetricRows(summary: HpcSyncSummary) {
  return summary.latestImport?.metrics?.rows ?? [];
}
