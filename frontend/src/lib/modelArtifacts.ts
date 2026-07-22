import fs from "node:fs";
import path from "node:path";
import { getLatestSmokeEvalSnapshot } from "@/lib/evalArtifacts";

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
  tokenizerModelPath: string | null;
  tokenizerVocabPath: string | null;
  tokenizerMetadataPath: string | null;
  tokenizerVocabSize: number | null;
  tokenizerSpecialTokens: Record<string, number> | null;
  tokenizerCandidates: string[];
  evalStatus: "ready" | "blocked" | "not_run" | "completed" | "unknown";
  evalReportPath: string | null;
  configBundlePath: string | null;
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

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "summarize_model_artifacts.py"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const summaryPath = path.join(repoRoot, "artifacts_transformer", "imports", "model_artifacts_summary.json");
const checkpointPath = path.join(repoRoot, "artifacts_transformer", "small_frontier_dense", "base_pretrain", "checkpoint_latest.pt");
const metadataPath = path.join(repoRoot, "artifacts_transformer", "small_frontier_dense", "base_pretrain", "model_metadata.json");
const bundlePath = path.join(repoRoot, "artifacts_transformer", "launch", "dense_base_bundle.json");
const tokenManifestPath = path.join(repoRoot, "artifacts_transformer", "manifests", "token_manifest.json");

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
    tokenizerModelPath: typeof raw.tokenizer_model_path === "string" ? raw.tokenizer_model_path : typeof raw.tokenizerModelPath === "string" ? raw.tokenizerModelPath : null,
    tokenizerVocabPath: typeof raw.tokenizer_vocab_path === "string" ? raw.tokenizer_vocab_path : typeof raw.tokenizerVocabPath === "string" ? raw.tokenizerVocabPath : null,
    tokenizerMetadataPath: typeof raw.tokenizer_metadata_path === "string" ? raw.tokenizer_metadata_path : typeof raw.tokenizerMetadataPath === "string" ? raw.tokenizerMetadataPath : null,
    tokenizerVocabSize: typeof raw.tokenizer_vocab_size === "number" ? raw.tokenizer_vocab_size : typeof raw.tokenizerVocabSize === "number" ? raw.tokenizerVocabSize : null,
    tokenizerSpecialTokens: objectOrNull(raw.tokenizer_special_tokens ?? raw.tokenizerSpecialTokens) as Record<string, number> | null,
    tokenizerCandidates: stringArray(raw.tokenizer_candidates ?? raw.tokenizerCandidates),
    evalStatus: (raw.eval_status ?? raw.evalStatus ?? "unknown") as ModelArtifact["evalStatus"],
    evalReportPath: typeof raw.eval_report_path === "string" ? raw.eval_report_path : typeof raw.evalReportPath === "string" ? raw.evalReportPath : null,
    configBundlePath: typeof raw.config_bundle_path === "string" ? raw.config_bundle_path : typeof raw.configBundlePath === "string" ? raw.configBundlePath : null,
    metadata: objectOrNull(raw.metadata),
    warnings: stringArray(raw.warnings),
    errors: stringArray(raw.errors),
  };
}

function mergeArtifactRuntimeData(artifact: ModelArtifact): ModelArtifact {
  const bundle = objectOrNull(readJson(bundlePath));
  const tokenManifest = objectOrNull(readJson(tokenManifestPath));
  const snapshot = getLatestSmokeEvalSnapshot();
  const snapshotModel = snapshot?.model && typeof snapshot.model === "object" ? snapshot.model as Record<string, unknown> : null;
  const snapshotRuntime = snapshot?.runtime && typeof snapshot.runtime === "object" ? snapshot.runtime as Record<string, unknown> : null;
  const bundleModelCfg = objectOrNull(bundle?.model_cfg);
  const bundleTrainCfg = objectOrNull(bundle?.train_cfg);
  const bundleStageCfg = objectOrNull(bundle?.stage_cfg);
  const manifestTokenizer = objectOrNull(tokenManifest?.tokenizer);
  const step = artifact.step
    ?? (typeof snapshotModel?.checkpoint_step === "number" ? snapshotModel.checkpoint_step : null);

  return {
    ...artifact,
    step,
    modelCfg: artifact.modelCfg ?? bundleModelCfg,
    trainCfg: artifact.trainCfg ?? bundleTrainCfg,
    stageCfg: artifact.stageCfg ?? bundleStageCfg,
    tokenizerModelPath: artifact.tokenizerModelPath ?? (typeof snapshotModel?.tokenizer_model_path === "string" ? snapshotModel.tokenizer_model_path : typeof manifestTokenizer?.model_path === "string" ? manifestTokenizer.model_path.replace(`${repoRoot}/`, "") : null),
    tokenizerVocabPath: artifact.tokenizerVocabPath ?? (typeof snapshotModel?.tokenizer_vocab_path === "string" ? snapshotModel.tokenizer_vocab_path : null),
    tokenizerMetadataPath: artifact.tokenizerMetadataPath ?? "artifacts_transformer/manifests/token_manifest.json",
    tokenizerVocabSize: artifact.tokenizerVocabSize ?? (typeof snapshotModel?.tokenizer_vocab_size === "number" ? snapshotModel.tokenizer_vocab_size : typeof manifestTokenizer?.vocab_size === "number" ? manifestTokenizer.vocab_size : null),
    tokenizerSpecialTokens: artifact.tokenizerSpecialTokens ?? objectOrNull(snapshotModel?.tokenizer_special_tokens ?? manifestTokenizer) as Record<string, number> | null,
    configBundlePath: artifact.configBundlePath ?? "artifacts_transformer/launch/dense_base_bundle.json",
    evalStatus: snapshotRuntime?.readiness && typeof snapshotRuntime.readiness === "object"
      ? ((snapshotRuntime.readiness as Record<string, unknown>).generation_ready ? "completed" : artifact.evalStatus)
      : artifact.evalStatus,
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
    tokenizerModelPath: null,
    tokenizerVocabPath: null,
    tokenizerMetadataPath: null,
    tokenizerVocabSize: null,
    tokenizerSpecialTokens: null,
    tokenizerCandidates: [],
    evalStatus: exists && !isLfsPointer ? "not_run" : "blocked",
    evalReportPath: null,
    configBundlePath: null,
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
    ? payload.artifacts.map((item) => mergeArtifactRuntimeData(normalizeArtifact(item as Record<string, unknown>)))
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
