import fs from "node:fs";
import path from "node:path";

export type ModelArtifact = {
  id: string;
  streamId: string;
  runName: string;
  stage: string;
  path: string;
  exists: boolean;
  sizeBytes: number | null;
  sha256: string | null;
  isLfsPointer: boolean;
  checkpointKeys: string[];
  step: number | null;
  modelCfg: Record<string, unknown> | null;
  trainCfg: Record<string, unknown> | null;
  stageCfg: Record<string, unknown> | null;
  optimizerStatePresent: boolean;
  rngStatePresent: boolean;
  tokenizerStatus: "present" | "missing" | "unknown";
  tokenizerCandidates: string[];
  evalStatus: "ready" | "blocked" | "not_run" | "completed" | "unknown";
  evalReportPath: string | null;
  metadata: Record<string, unknown> | null;
  warnings: string[];
  errors: string[];
};

export type ModelArtifactSummary = {
  generatedAt: string;
  artifactRoot: string;
  artifacts: ModelArtifact[];
  warnings: string[];
  safety: {
    manualCheckpointImport: boolean;
    remoteJobControlDisabled: boolean;
    frontendCheckpointUploadDisabled: boolean;
    arbitraryServingDisabled: boolean;
    textGenerationRequiresTokenizer: boolean;
    mode: string;
  };
};

export type BaseModelSmokeTest = {
  status: "passed" | "failed" | "unknown";
  checkpointPath: string;
  checkpointStep?: number | null;
  tokenizerStatus?: "present" | "missing" | "unknown";
  warnings: string[];
  errors: string[];
  tests: Record<string, unknown>;
  durationSeconds?: number;
  modelCfg?: Record<string, unknown>;
};

const repoRoot = path.resolve(process.cwd(), "..");
const summaryPath = path.join(repoRoot, "artifacts_transformer", "imports", "model_artifacts_summary.json");
const checkpointPath = path.join(repoRoot, "artifacts_transformer", "small_frontier_dense", "base_pretrain", "checkpoint_latest.pt");
const metadataPath = path.join(repoRoot, "artifacts_transformer", "small_frontier_dense", "base_pretrain", "model_metadata.json");

function readJson(filePath: string) {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

function stringArray(value: unknown) {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function objectOrNull(value: unknown) {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : null;
}

function normalizeArtifact(raw: Record<string, unknown>): ModelArtifact {
  return {
    id: String(raw.id ?? "small_frontier_dense/base_pretrain/checkpoint_latest"),
    streamId: String(raw.stream_id ?? raw.streamId ?? "transformer_systems"),
    runName: String(raw.run_name ?? raw.runName ?? "small_frontier_dense"),
    stage: String(raw.stage ?? "base_pretrain"),
    path: String(raw.path ?? "artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt"),
    exists: Boolean(raw.exists),
    sizeBytes: typeof raw.size_bytes === "number" ? raw.size_bytes : typeof raw.sizeBytes === "number" ? raw.sizeBytes : null,
    sha256: typeof raw.sha256 === "string" ? raw.sha256 : null,
    isLfsPointer: Boolean(raw.is_lfs_pointer ?? raw.isLfsPointer),
    checkpointKeys: stringArray(raw.checkpoint_keys ?? raw.checkpointKeys),
    step: typeof raw.step === "number" ? raw.step : null,
    modelCfg: objectOrNull(raw.model_cfg ?? raw.modelCfg),
    trainCfg: objectOrNull(raw.train_cfg ?? raw.trainCfg),
    stageCfg: objectOrNull(raw.stage_cfg ?? raw.stageCfg),
    optimizerStatePresent: Boolean(raw.optimizer_state_present ?? raw.optimizerStatePresent),
    rngStatePresent: Boolean(raw.rng_state_present ?? raw.rngStatePresent),
    tokenizerStatus: (raw.tokenizer_status ?? raw.tokenizerStatus ?? "unknown") as ModelArtifact["tokenizerStatus"],
    tokenizerCandidates: stringArray(raw.tokenizer_candidates ?? raw.tokenizerCandidates),
    evalStatus: (raw.eval_status ?? raw.evalStatus ?? "unknown") as ModelArtifact["evalStatus"],
    evalReportPath: typeof raw.eval_report_path === "string" ? raw.eval_report_path : typeof raw.evalReportPath === "string" ? raw.evalReportPath : null,
    metadata: objectOrNull(raw.metadata),
    warnings: stringArray(raw.warnings),
    errors: stringArray(raw.errors),
  };
}

function fallbackSummary(): ModelArtifactSummary {
  const exists = fs.existsSync(checkpointPath);
  const metadata = objectOrNull(readJson(metadataPath));
  const sizeBytes = exists ? fs.statSync(checkpointPath).size : null;
  const isLfsPointer = exists && sizeBytes !== null && sizeBytes < 1024;
  const artifact: ModelArtifact = {
    id: "small_frontier_dense/base_pretrain/checkpoint_latest",
    streamId: "transformer_systems",
    runName: "small_frontier_dense",
    stage: "base_pretrain",
    path: "artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt",
    exists,
    sizeBytes,
    sha256: null,
    isLfsPointer,
    checkpointKeys: [],
    step: null,
    modelCfg: null,
    trainCfg: null,
    stageCfg: null,
    optimizerStatePresent: false,
    rngStatePresent: false,
    tokenizerStatus: "unknown",
    tokenizerCandidates: [],
    evalStatus: exists && !isLfsPointer ? "not_run" : "blocked",
    evalReportPath: null,
    metadata,
    warnings: ["Run scripts/summarize_model_artifacts.py to populate checkpoint config, SHA, and readiness details."],
    errors: exists ? [] : ["Checkpoint file is missing."],
  };
  return {
    generatedAt: new Date().toISOString(),
    artifactRoot: "artifacts_transformer",
    artifacts: [artifact],
    warnings: artifact.warnings,
    safety: {
      manualCheckpointImport: true,
      remoteJobControlDisabled: true,
      frontendCheckpointUploadDisabled: true,
      arbitraryServingDisabled: true,
      textGenerationRequiresTokenizer: true,
      mode: "local artifact inspection and bounded smoke tests only",
    },
  };
}

export function getModelArtifactSummary(): ModelArtifactSummary {
  const raw = readJson(summaryPath);
  if (!raw || typeof raw !== "object") return fallbackSummary();
  const payload = raw as Record<string, unknown>;
  const artifacts = Array.isArray(payload.artifacts)
    ? payload.artifacts.map((item) => normalizeArtifact(item as Record<string, unknown>))
    : [];
  return {
    generatedAt: String(payload.generated_at ?? payload.generatedAt ?? new Date().toISOString()),
    artifactRoot: String(payload.artifact_root ?? payload.artifactRoot ?? "artifacts_transformer"),
    artifacts,
    warnings: stringArray(payload.warnings),
    safety: {
      manualCheckpointImport: Boolean((payload.safety as Record<string, unknown> | undefined)?.manual_checkpoint_import ?? true),
      remoteJobControlDisabled: Boolean((payload.safety as Record<string, unknown> | undefined)?.remote_job_control_disabled ?? true),
      frontendCheckpointUploadDisabled: Boolean((payload.safety as Record<string, unknown> | undefined)?.frontend_checkpoint_upload_disabled ?? true),
      arbitraryServingDisabled: Boolean((payload.safety as Record<string, unknown> | undefined)?.arbitrary_serving_disabled ?? true),
      textGenerationRequiresTokenizer: Boolean((payload.safety as Record<string, unknown> | undefined)?.text_generation_requires_tokenizer ?? true),
      mode: String((payload.safety as Record<string, unknown> | undefined)?.mode ?? "local artifact inspection and bounded smoke tests only"),
    },
  };
}
