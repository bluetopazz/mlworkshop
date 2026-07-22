import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import { listExperiments } from "@/lib/experimentRegistry";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "run_physics_worker.py")) ? cwd : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();

export type PhysicsRunManifest = {
  run_id: string;
  experiment_id: string;
  dataset_id: "MHD_64" | "turbulence_gravity_cooling";
  model_family: string;
  mode: "baseline_classical" | "physical_ai_hybrid" | "well_baseline";
  status: string;
  launch_mode: "batch_slurm" | "managed_worker" | "persistent_service";
  execution_backend?: "interactive_manual" | "batch_slurm" | "managed_worker" | "persistent_service";
  source_type: "node_local_module_execution" | "reference_import" | "published_benchmark_reference";
  source_truth_label?: string;
  job_id: string | null;
  session_id: string | null;
  worker_id: string | null;
  created_at: string;
  updated_at: string;
  comparison_readiness: "comparison_ready" | "report_only";
  artifact_completeness: number;
  supports_direct_comparison: boolean;
  metric_family: string;
  hpc_resources: Record<string, unknown>;
  diagnostics_summary: {
    attention_items?: Array<{ severity: string; message: string }>;
    failure_modes?: string[];
    most_improved_field?: string | null;
    worst_field?: string | null;
    confidence?: string;
  };
  launch_config: Record<string, unknown>;
  checkpoint_refs: string[];
  config_refs: string[];
  artifact_paths: Record<string, string>;
  template_id?: string | null;
  node?: string | null;
  worker_url?: string | null;
  environment_name?: string | null;
  artifact_contract_version?: string;
  execution_metadata?: Record<string, unknown>;
  logs?: string[];
  warnings: string[];
  errors: string[];
  comparison_ids: string[];
};

export type PhysicsRunDetail = {
  manifest: PhysicsRunManifest;
  report: Record<string, unknown>;
  metrics: Record<string, unknown>;
  visualizations: {
    dataset_id: string;
    run_id: string;
    artifacts: Array<{
      field: string;
      kind: "slice_grid" | "volume_points" | "chart" | "table";
      label: string;
      path: string;
      source: string;
      timestep_count?: number | null;
      metadata?: Record<string, unknown>;
    }>;
  };
  comparison_bundle: Record<string, unknown> | null;
  timeseries_metrics: Record<string, unknown> | null;
  diagnostics: Record<string, unknown> | null;
};

export type PhysicsComparison = {
  comparison_id: string;
  dataset_id: string;
  created_at: string;
  dataset?: string;
  comparison_readiness: "comparison_ready" | "report_only";
  supports_direct_comparison: boolean;
  included_runs?: string[];
  ground_truth_refs?: Record<string, { timesteps?: string[]; available_timesteps?: number[]; volume?: string | null }>;
  classical_run?: PhysicsRunManifest | null;
  physics_nn_run?: PhysicsRunManifest | null;
  external_baseline_runs?: PhysicsRunManifest[];
  metric_family_notes?: string[];
  per_field_metrics?: Record<string, Record<string, unknown>>;
  rollout_metrics?: Record<string, unknown>;
  diagnostic_summary?: Record<string, unknown>;
  winner_summary?: Record<string, unknown>;
  failure_modes?: string[];
  visualization_refs?: Record<string, unknown>;
  available_fields: string[];
  available_timesteps: number[];
  metric_family_badges: Array<{ run_id: string; metric_family: string; label: string }>;
  runs: Record<string, PhysicsRunDetail>;
  timeseries: {
    notebook_series: Record<string, unknown>[];
    published_reference_anchors: Record<string, unknown>[];
  };
  diagnostics: Record<string, unknown>;
  notes: string[];
};

export type PhysicsArchitecture = {
  model_id: string;
  title: string;
  source?: string;
  dataset?: string;
  graph_path?: string;
  architecture_truth_path?: string;
  reference_only?: boolean;
  state_bundle_path?: string;
  state_bundle_paths?: Record<string, string>;
  parameter_count?: number | null;
  input_fields?: string[];
  output_fields?: string[];
  physics_loss_connections?: string[];
  operator_flow?: Array<Record<string, unknown>>;
  physics_constraints?: Array<Record<string, unknown>>;
  correction_path?: Record<string, unknown>;
  latent_geometry?: Record<string, unknown>;
  introspection_exports?: Record<string, unknown>;
  failure_hypotheses?: string[];
  blocks?: Array<Record<string, unknown>>;
  notes?: string[];
  variants?: Array<Record<string, unknown>>;
};

export type PhysicsModelStateBundle = {
  model_id: string;
  dataset_id?: string | null;
  exported_at?: string;
  comparison_id?: string | null;
  paths: Record<string, string>;
};

export type PhysicsLaunchPreview = {
  experiment_id: string;
  dataset: string;
  model_family: string;
  experiment_mode: string;
  resource_preset: string;
  resources: {
    gpu_count: number;
    cpus: number;
    memory_gb: number;
    time_limit: string;
    priority_preset: string;
    environment: string;
  };
  rendered_yaml: string;
};

type PhysicsStatusSummary = ReturnType<typeof getPhysicsWorkbenchSummary>;

const STALE_FAILURE_MODE_LABELS = new Set([
  "Direct prediction slices unavailable",
  "Aligned comparison export pending",
  "Unavailable",
]);

function readJson<T>(filePath: string) {
  return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

function sanitizeFailureModes(items: string[] | undefined, fallback: string | null = null) {
  const filtered = (items ?? []).filter((item) => !STALE_FAILURE_MODE_LABELS.has(item));
  if (filtered.length > 0) return filtered;
  return fallback ? [fallback] : [];
}

function runRootForManifest(manifest: Pick<PhysicsRunManifest, "dataset_id" | "run_id">) {
  return path.join(physicsRoot(), datasetSlug(manifest.dataset_id), manifest.run_id);
}

export function researchObservatoryManifestPath(manifest: Pick<PhysicsRunManifest, "dataset_id" | "run_id">) {
  return relativeToRepo(path.join(runRootForManifest(manifest), "research_observatory", "manifest.json"));
}

function normalizeManifest(raw: Partial<PhysicsRunManifest>): PhysicsRunManifest {
  const manifest = {
    run_id: String(raw.run_id ?? ""),
    experiment_id: String(raw.experiment_id ?? ""),
    dataset_id: (raw.dataset_id ?? "turbulence_gravity_cooling") as PhysicsRunManifest["dataset_id"],
    model_family: String(raw.model_family ?? "unknown"),
    mode: (raw.mode ?? "baseline_classical") as PhysicsRunManifest["mode"],
    status: String(raw.status ?? "report_only"),
    launch_mode: (raw.launch_mode ?? "managed_worker") as PhysicsRunManifest["launch_mode"],
    execution_backend: (raw.execution_backend ?? raw.launch_mode ?? "managed_worker") as PhysicsRunManifest["execution_backend"],
    source_type: (raw.source_type ?? "reference_import") as PhysicsRunManifest["source_type"],
    source_truth_label: typeof raw.source_truth_label === "string" ? raw.source_truth_label : undefined,
    job_id: raw.job_id ?? null,
    session_id: raw.session_id ?? null,
    worker_id: raw.worker_id ?? null,
    created_at: String(raw.created_at ?? ""),
    updated_at: String(raw.updated_at ?? ""),
    comparison_readiness: (raw.comparison_readiness ?? "report_only") as PhysicsRunManifest["comparison_readiness"],
    artifact_completeness: Number(raw.artifact_completeness ?? 0.25),
    supports_direct_comparison: Boolean(raw.supports_direct_comparison ?? false),
    metric_family: String(raw.metric_family ?? (raw.source_type === "published_benchmark_reference" ? "published_vrmse" : "notebook_mse_rel_l2")),
    hpc_resources: (raw.hpc_resources ?? {}) as Record<string, unknown>,
    diagnostics_summary: (raw.diagnostics_summary ?? { failure_modes: [], attention_items: [], confidence: "guarded" }) as PhysicsRunManifest["diagnostics_summary"],
    launch_config: (raw.launch_config ?? {}) as Record<string, unknown>,
    checkpoint_refs: (raw.checkpoint_refs ?? []) as string[],
    config_refs: (raw.config_refs ?? []) as string[],
    artifact_paths: (raw.artifact_paths ?? {}) as Record<string, string>,
    template_id: raw.template_id ?? null,
    node: raw.node ?? null,
    worker_url: raw.worker_url ?? null,
    environment_name: raw.environment_name ?? null,
    artifact_contract_version: typeof raw.artifact_contract_version === "string" ? raw.artifact_contract_version : undefined,
    execution_metadata: (raw.execution_metadata ?? {}) as Record<string, unknown>,
    logs: (raw.logs ?? []) as string[],
    warnings: (raw.warnings ?? []) as string[],
    errors: (raw.errors ?? []) as string[],
    comparison_ids: (raw.comparison_ids ?? []) as string[],
  };
  const alignedRoot = path.join(runRootForManifest(manifest), "aligned_predictions");
  if (fs.existsSync(alignedRoot)) {
    manifest.comparison_readiness = "comparison_ready";
    manifest.supports_direct_comparison = true;
    manifest.artifact_completeness = Math.max(manifest.artifact_completeness, 0.95);
  }
  const observatoryPath = path.join(runRootForManifest(manifest), "research_observatory", "manifest.json");
  if (fs.existsSync(observatoryPath)) {
    manifest.artifact_paths.research_observatory = relativeToRepo(observatoryPath);
    manifest.artifact_completeness = Math.max(manifest.artifact_completeness, 0.98);
  }
  if (manifest.supports_direct_comparison || fs.existsSync(observatoryPath)) {
    manifest.diagnostics_summary.failure_modes = sanitizeFailureModes(
      manifest.diagnostics_summary.failure_modes,
      "No dominant failure mode exported",
    );
  }
  return manifest;
}

function relativeToRepo(filePath: string) {
  return path.isAbsolute(filePath) ? path.relative(repoRoot, filePath) : filePath;
}

function physicsRoot() {
  return path.join(repoRoot, "artifacts", "physics_ai");
}

function datasetSlug(datasetId: string) {
  return datasetId === "MHD_64" ? "mhd" : "turbulence";
}

function buildAlignedComparisonBundle(manifest: PhysicsRunManifest) {
  const root = runRootForManifest(manifest);
  const fieldSlicesPath = path.join(root, "visualization_payloads", "field_slices.json");
  if (!fs.existsSync(fieldSlicesPath)) return null;
  const payload = readJson<Record<string, unknown>>(fieldSlicesPath);
  const fields = payload.fields && typeof payload.fields === "object" ? payload.fields as Record<string, Record<string, unknown>> : {};
  const fieldBundle = Object.fromEntries(
    Object.entries(fields).map(([field, fieldPayload]) => {
      const fieldDir = path.join(root, "field_bundle", field);
      fs.mkdirSync(fieldDir, { recursive: true });
      const artifactPath = path.join(fieldDir, "0.json");
      const stepPayload = {
        dataset_id: manifest.dataset_id,
        field,
        timestep: 0,
        comparison_ready: true,
        available_sources: {
          ground_truth: true,
          classical_prediction: true,
          physics_prediction: true,
          difference_map: true,
        },
        source_labels: {
          ground_truth: "Ground truth",
          classical_prediction: "Classical baseline",
          physics_prediction: "Physics NN",
          difference_map: "Relative improvement",
        },
        ground_truth: fieldPayload.ground_truth ?? null,
        classical_prediction: fieldPayload.classical_prediction ?? null,
        physics_prediction: fieldPayload.physics_nn_prediction ?? null,
        classical_error: fieldPayload.classical_error ?? null,
        physics_error: fieldPayload.physics_nn_error ?? null,
        relative_improvement: fieldPayload.correction_map ?? fieldPayload.relative_improvement ?? null,
        meta: { source: relativeToRepo(fieldSlicesPath) },
        notes: ["Direct comparison payload synthesized from real aligned prediction exports."],
      };
      fs.writeFileSync(artifactPath, JSON.stringify(stepPayload, null, 2), "utf8");
      return [field, {
        field,
        available_timesteps: [0],
        timesteps: [relativeToRepo(artifactPath)],
        comparison_ready: true,
      }];
    }),
  );
  const volumeBundle = Object.fromEntries(
    Object.keys(fields).map((field) => {
      const existingVolume = path.join(root, "volume_bundle", `${field}.json`);
      return [field, existingVolume && fs.existsSync(existingVolume)
        ? { path: relativeToRepo(existingVolume), view_mode: "particles", comparison_ready: true }
        : { path: null, view_mode: "particles", comparison_ready: true }];
    }),
  );
  return {
    dataset_id: manifest.dataset_id,
    run_id: manifest.run_id,
    comparison_readiness: "comparison_ready",
    metric_family: manifest.metric_family,
    supports_direct_comparison: true,
    available_fields: Object.keys(fields),
    available_timesteps: [0],
    field_bundle: fieldBundle,
    volume_bundle: volumeBundle,
    source_labels: {
      ground_truth: "Ground truth",
      classical_prediction: "Classical baseline",
      physics_prediction: "Physics NN",
      difference_map: "Relative improvement",
    },
    notes: ["Direct comparison bundle synthesized from real aligned prediction artifacts."],
  };
}

export function listPhysicsRuns(): PhysicsRunManifest[] {
  const runs: PhysicsRunManifest[] = [];
  for (const slug of ["mhd", "turbulence"]) {
    const root = path.join(physicsRoot(), slug);
    if (!fs.existsSync(root)) continue;
    for (const runId of fs.readdirSync(root)) {
      const manifestPath = path.join(root, runId, "manifest.json");
      if (fs.existsSync(manifestPath)) runs.push(normalizeManifest(readJson<Partial<PhysicsRunManifest>>(manifestPath)));
    }
  }
  return runs.sort((a, b) => b.updated_at.localeCompare(a.updated_at));
}

export function getPhysicsRun(runId: string): PhysicsRunDetail | null {
  for (const manifest of listPhysicsRuns()) {
    if (manifest.run_id !== runId) continue;
    const root = path.join(physicsRoot(), datasetSlug(manifest.dataset_id), runId);
    const alignedComparisonBundle = buildAlignedComparisonBundle(manifest);
    const diagnosticsPayload = fs.existsSync(path.join(root, "diagnostics.json"))
      ? readJson<Record<string, unknown>>(path.join(root, "diagnostics.json"))
      : null;
    return {
      manifest,
      report: readJson<Record<string, unknown>>(path.join(root, "report.json")),
      metrics: readJson<Record<string, unknown>>(path.join(root, "metrics.json")),
      visualizations: readJson<PhysicsRunDetail["visualizations"]>(path.join(root, "visualizations.json")),
      comparison_bundle: alignedComparisonBundle ?? (fs.existsSync(path.join(root, "comparison_bundle.json"))
        ? readJson<Record<string, unknown>>(path.join(root, "comparison_bundle.json"))
        : null),
      timeseries_metrics: fs.existsSync(path.join(root, "timeseries_metrics.json"))
        ? readJson<Record<string, unknown>>(path.join(root, "timeseries_metrics.json"))
        : null,
      diagnostics: diagnosticsPayload
        ? {
          ...diagnosticsPayload,
          failure_modes: sanitizeFailureModes(
            diagnosticsPayload.failure_modes as string[] | undefined,
            manifest.supports_direct_comparison ? "No dominant failure mode exported" : null,
          ),
        }
        : null,
    };
  }
  return null;
}

function normalizeComparison(raw: Partial<PhysicsComparison>): PhysicsComparison {
  const existingRuns = raw.runs && typeof raw.runs === "object" ? raw.runs : {};
  const runs = Object.fromEntries(
    Object.entries(existingRuns).map(([runId, detail]) => {
      if (detail && typeof detail === "object" && "manifest" in detail && "report" in detail) return [runId, detail as PhysicsRunDetail];
      const hydrated = getPhysicsRun(runId);
      return [runId, hydrated];
    }).filter((entry): entry is [string, PhysicsRunDetail] => entry[1] !== null),
  );
  const runList = Object.values(runs);
  const availableFields = [...new Set(runList.flatMap((run) => Array.isArray((run.comparison_bundle as Record<string, unknown> | null)?.available_fields) ? (run.comparison_bundle as { available_fields: string[] }).available_fields : []))];
  const availableTimesteps = [...new Set(runList.flatMap((run) => Array.isArray((run.comparison_bundle as Record<string, unknown> | null)?.available_timesteps) ? (run.comparison_bundle as { available_timesteps: number[] }).available_timesteps : []))].sort((a, b) => a - b);
  const metricFamilyBadges = runList.map((run) => ({
    run_id: run.manifest.run_id,
    metric_family: run.manifest.metric_family,
    label: run.manifest.metric_family === "published_vrmse" ? "Reference Only" : "Directly Comparable",
  }));
  const directNotebookRun = runList.find((run) => run.manifest.supports_direct_comparison && run.comparison_bundle && typeof run.comparison_bundle === "object") ?? null;
  const synthesizedGroundTruthRefs = directNotebookRun
    ? Object.fromEntries(
      Object.entries((directNotebookRun.comparison_bundle as { field_bundle?: Record<string, { timesteps?: string[]; available_timesteps?: number[] }>; volume_bundle?: Record<string, { path?: string | null }> }).field_bundle ?? {})
        .map(([field, bundle]) => [field, {
          timesteps: bundle.timesteps ?? [],
          available_timesteps: bundle.available_timesteps ?? [],
          volume: ((directNotebookRun.comparison_bundle as { volume_bundle?: Record<string, { path?: string | null }> }).volume_bundle?.[field]?.path) ?? null,
        }]),
    )
    : undefined;
  const synthesizedVisualizationRefs = directNotebookRun
    ? {
      fields: synthesizedGroundTruthRefs,
      classical_prediction_available: true,
      physics_prediction_available: true,
      difference_maps_available: true,
    }
    : raw.visualization_refs;
  return {
    comparison_id: String(raw.comparison_id ?? ""),
    dataset_id: String(raw.dataset_id ?? raw.dataset ?? ""),
    dataset: raw.dataset,
    created_at: String(raw.created_at ?? ""),
    comparison_readiness: runList.some((run) => run.manifest.comparison_readiness === "comparison_ready") ? "comparison_ready" : "report_only",
    supports_direct_comparison: runList.some((run) => run.manifest.supports_direct_comparison),
    included_runs: raw.included_runs,
    ground_truth_refs: synthesizedGroundTruthRefs ?? raw.ground_truth_refs,
    classical_run: raw.classical_run,
    physics_nn_run: raw.physics_nn_run,
    external_baseline_runs: raw.external_baseline_runs,
    metric_family_notes: raw.metric_family_notes,
    per_field_metrics: raw.per_field_metrics,
    rollout_metrics: raw.rollout_metrics,
    diagnostic_summary: raw.diagnostic_summary,
    winner_summary: raw.winner_summary,
    failure_modes: sanitizeFailureModes(raw.failure_modes, runList.some((run) => run.manifest.supports_direct_comparison) ? "No dominant failure mode exported" : null),
    visualization_refs: synthesizedVisualizationRefs,
    available_fields: availableFields,
    available_timesteps: availableTimesteps,
    metric_family_badges: raw.metric_family_badges ?? metricFamilyBadges,
    runs,
    timeseries: (raw.timeseries as PhysicsComparison["timeseries"]) ?? {
      notebook_series: runList.filter((run) => run.manifest.metric_family === "notebook_mse_rel_l2").map((run) => run.timeseries_metrics ?? {}),
      published_reference_anchors: runList.filter((run) => run.manifest.metric_family === "published_vrmse").map((run) => run.timeseries_metrics ?? {}),
    },
    diagnostics: raw.diagnostics
      ? {
        ...(raw.diagnostics as Record<string, unknown>),
        failure_modes: sanitizeFailureModes(
          (raw.diagnostics as Record<string, unknown>).failure_modes as string[] | undefined,
          runList.some((run) => run.manifest.supports_direct_comparison) ? "No dominant failure mode exported" : null,
        ),
      }
      : {
        short_horizon_winner: "Unavailable",
        long_horizon_winner: "Unavailable",
        failure_modes: runList.flatMap((run) => run.manifest.diagnostics_summary?.failure_modes ?? []),
      },
    notes: (raw.notes ?? []) as string[],
  };
}

export function listPhysicsComparisons(): PhysicsComparison[] {
  const dir = path.join(physicsRoot(), "comparisons");
  if (!fs.existsSync(dir)) return [];
  const allFiles = fs.readdirSync(dir).filter((name) => name.endsWith(".json"));
  const latestFiles = allFiles.filter((name) => name.endsWith("_latest.json"));
  const items = (latestFiles.length > 0 ? latestFiles : allFiles)
    .map((name) => normalizeComparison(readJson<Partial<PhysicsComparison>>(path.join(dir, name))))
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  const byDataset = new Map<string, PhysicsComparison>();
  for (const item of items) {
    if (!item.dataset_id) continue;
    if (!byDataset.has(item.dataset_id)) byDataset.set(item.dataset_id, item);
  }
  return [...byDataset.values()];
}

export function getPhysicsComparison(comparisonId: string) {
  const dir = path.join(physicsRoot(), "comparisons");
  if (!fs.existsSync(dir)) return null;
  const directPath = path.join(dir, `${comparisonId}.json`);
  if (fs.existsSync(directPath)) {
    return normalizeComparison(readJson<Partial<PhysicsComparison>>(directPath));
  }
  for (const name of fs.readdirSync(dir).filter((entry) => entry.endsWith(".json"))) {
    const filePath = path.join(dir, name);
    const item = normalizeComparison(readJson<Partial<PhysicsComparison>>(filePath));
    if (item.comparison_id === comparisonId) return item;
  }
  return null;
}

export function getPhysicsRuntimeState() {
  const filePath = path.join(repoRoot, "artifacts", "runtime", "physics_runtime_state.json");
  if (!fs.existsSync(filePath)) {
    return {
      status: "offline",
      active_run_id: null,
      updated_at: null,
      node: "segfault",
      url: "http://127.0.0.1:8031",
      service: "physics-ai",
      counts_by_status: {},
      current_experiment: { dataset: null, model_family: null, stage: null, eta: null },
    };
  }
  return readJson<Record<string, unknown>>(filePath);
}

export function getPhysicsExperiments() {
  return listExperiments()
    .filter((experiment) => experiment.domain === "physics_ai")
    .map((experiment) => {
      const datasetId = experiment.id.includes("mhd") ? "MHD_64" : experiment.id.includes("turbulence") ? "turbulence_gravity_cooling" : "multi";
      const family = experiment.id.includes("hybrid")
        ? "physics_hybrid"
        : experiment.id.includes("fno")
          ? "fno"
          : experiment.id.includes("tfno")
            ? "tfno"
            : experiment.id.includes("unet")
              ? "convnext_unet"
              : experiment.id.includes("baseline")
                ? "classical"
                : "runtime";
      const defaultResources = experiment.id === "start-physics-server"
        ? { gpu_count: 1, cpus: 4, memory_gb: 24, time_limit: "08:00:00", environment: "torch-gpu" }
        : experiment.id.includes("unet") || experiment.id.includes("fno") || experiment.id.includes("tfno")
          ? { gpu_count: 1, cpus: 2, memory_gb: 16, time_limit: "00:20:00", environment: "torch-gpu" }
          : { gpu_count: 1, cpus: 4, memory_gb: 24, time_limit: "01:00:00", environment: "torch-gpu" };
      const resourcePresets = {
        quick_debug: { gpu_count: 1, cpus: 2, memory_gb: 16, time_limit: "00:20:00", environment: "torch-gpu" },
        research_standard: defaultResources,
        heavy_training: { gpu_count: 2, cpus: 8, memory_gb: 32, time_limit: "12:00:00", environment: "torch-gpu" },
        multi_gpu: { gpu_count: 2, cpus: 12, memory_gb: 48, time_limit: "16:00:00", environment: "torch-gpu" },
      };
      return {
        ...experiment,
        datasetId,
        family,
        experimentMode: experiment.id === "start-physics-server" ? "service" : experiment.id.includes("baseline") || experiment.id.includes("hybrid") ? "evaluation" : "comparison",
        resourceProfile: defaultResources,
        resourcePresets,
        supportsComparisonReady: false,
        supportsVolumeView: family !== "runtime" && !experiment.id.includes("fno") && !experiment.id.includes("tfno") && !experiment.id.includes("unet"),
        supportsRolloutCurves: experiment.id.includes("fno") || experiment.id.includes("tfno") || experiment.id.includes("unet"),
        metricFamily: experiment.id.includes("fno") || experiment.id.includes("tfno") || experiment.id.includes("unet") ? "published_vrmse" : "notebook_mse_rel_l2",
        artifactContractVersion: "v2",
      };
    });
}

export function listPhysicsReports() {
  return listPhysicsRuns().map((run) => ({
    run_id: run.run_id,
    dataset_id: run.dataset_id,
    experiment_id: run.experiment_id,
    manifest_path: run.artifact_paths.manifest ?? null,
    report_path: run.artifact_paths.report ?? null,
    metrics_path: run.artifact_paths.metrics ?? null,
    comparison_bundle_path: run.artifact_paths.comparison_bundle ?? null,
    diagnostics_path: run.artifact_paths.diagnostics ?? null,
    timeseries_metrics_path: run.artifact_paths.timeseries_metrics ?? null,
    artifact_completeness: run.artifact_completeness,
    comparison_readiness: run.comparison_readiness,
    failure_modes: run.diagnostics_summary.failure_modes ?? [],
  }));
}

export function listPhysicsArchitectures(): PhysicsArchitecture[] {
  const dir = path.join(physicsRoot(), "model_architectures");
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir)
    .filter((name) => name.endsWith(".json"))
    .sort()
    .map((name) => readJson<PhysicsArchitecture>(path.join(dir, name)));
}

function latestByDataset(runs: PhysicsRunManifest[]) {
  const latest = new Map<string, PhysicsRunManifest>();
  for (const run of runs) {
    if (!latest.has(run.dataset_id)) latest.set(run.dataset_id, run);
  }
  return Object.fromEntries(latest.entries());
}

function datasetSummaries(runs: PhysicsRunManifest[]) {
  const grouped = new Map<string, PhysicsRunManifest[]>();
  for (const run of runs) {
    grouped.set(run.dataset_id, [...(grouped.get(run.dataset_id) ?? []), run]);
  }
  return Object.fromEntries([...grouped.entries()].map(([datasetId, datasetRuns]) => {
    const notebookRuns = datasetRuns.filter((run) => run.metric_family === "notebook_mse_rel_l2");
    const bestNotebook = notebookRuns.sort((a, b) => (a.artifact_completeness === b.artifact_completeness ? b.updated_at.localeCompare(a.updated_at) : b.artifact_completeness - a.artifact_completeness))[0] ?? null;
    const failureModeCandidates = [
      ...(bestNotebook?.diagnostics_summary.failure_modes ?? []),
      ...datasetRuns.flatMap((run) => run.diagnostics_summary.failure_modes ?? []),
    ];
    const hasComparisonReadyRun = datasetRuns.some((run) => run.supports_direct_comparison || run.comparison_readiness === "comparison_ready");
    const failureMode = failureModeCandidates[0]
      ?? (hasComparisonReadyRun ? "Comparison-ready observability active" : "No dominant failure mode exported");
    return [datasetId, {
      dataset_id: datasetId,
      best_model: bestNotebook ? bestNotebook.model_family.replaceAll("_", " ") : "Unavailable",
      failure_mode: failureMode,
      confidence: bestNotebook?.diagnostics_summary.confidence ?? "guarded",
      last_run_at: datasetRuns[0]?.updated_at ?? null,
      attention_items: datasetRuns.flatMap((run) => run.diagnostics_summary.attention_items ?? []).slice(0, 6),
    }];
  }));
}

export function getPhysicsWorkbenchSummary() {
  const runs = listPhysicsRuns();
  const comparisons = listPhysicsComparisons();
  const summaries = datasetSummaries(runs);
  const attention = Object.values(summaries).flatMap((summary) => (summary as { attention_items?: Array<{ severity: string; message: string }> }).attention_items ?? []);
  return {
    generatedAt: new Date().toISOString(),
    runtime: getPhysicsRuntimeState(),
    experiments: getPhysicsExperiments(),
    runs,
    latestByDataset: latestByDataset(runs),
    comparisons,
    datasetSummaries: summaries,
    attentionItems: attention,
  };
}

function runWorker(args: string[]) {
  const command = [
    "export MAMBA_ROOT_PREFIX=\"$HOME/mamba\"",
    "eval \"$($HOME/micromamba/bin/micromamba shell hook --shell bash)\"",
    "micromamba activate torch-gpu",
    `PYTHONPATH=. python scripts/run_physics_worker.py ${args.join(" ")}`,
  ].join(" && ");
  const stdout = execFileSync("bash", ["-lc", command], {
    cwd: repoRoot,
    encoding: "utf8",
    timeout: 120000,
    stdio: ["ignore", "pipe", "pipe"],
  });
  return JSON.parse(stdout) as Record<string, unknown>;
}

export function launchPhysicsRun(
  experimentId: string,
  options?: {
    resourcePreset?: string;
    experimentMode?: string;
    resourceOverrides?: Record<string, unknown>;
  },
) {
  const args = [`--experiment-id ${experimentId}`];
  if (options?.resourcePreset) args.push(`--resource-preset ${options.resourcePreset}`);
  if (options?.experimentMode) args.push(`--experiment-mode ${options.experimentMode}`);
  if (options?.resourceOverrides) args.push(`--resource-overrides '${JSON.stringify(options.resourceOverrides)}'`);
  return runWorker(args);
}

export function renderPhysicsLaunch(
  experimentId: string,
  options?: {
    resourcePreset?: string;
    experimentMode?: string;
    resourceOverrides?: Record<string, unknown>;
  },
) {
  const args = ["--render-launch", `--experiment-id ${experimentId}`];
  if (options?.resourcePreset) args.push(`--resource-preset ${options.resourcePreset}`);
  if (options?.experimentMode) args.push(`--experiment-mode ${options.experimentMode}`);
  if (options?.resourceOverrides) args.push(`--resource-overrides '${JSON.stringify(options.resourceOverrides)}'`);
  return runWorker(args) as PhysicsLaunchPreview;
}

export function createPhysicsComparison(datasetId: string, primaryRunId: string, secondaryRunId: string, tertiaryRunId?: string | null) {
  const args = [
    "--compare",
    `--dataset-id ${datasetId}`,
    `--primary-run-id ${primaryRunId}`,
    `--secondary-run-id ${secondaryRunId}`,
  ];
  if (tertiaryRunId) args.push(`--tertiary-run-id ${tertiaryRunId}`);
  return runWorker(args);
}

export function loadVisualizationPayload(relativePath: string) {
  const filePath = path.join(repoRoot, relativeToRepo(relativePath));
  if (!fs.existsSync(filePath)) return null;
  return readJson<Record<string, unknown>>(filePath);
}

export function loadPhysicsTensorSlice(options: {
  tensorPath: string;
  datasetId: string;
  field: string;
  plane?: string;
  depth?: number | null;
  vectorField?: string | null;
}) {
  const args = [
    `--tensor-path '${relativeToRepo(options.tensorPath)}'`,
    `--dataset-id '${options.datasetId}'`,
    `--field '${options.field}'`,
    `--plane '${options.plane ?? "xy"}'`,
    `--vector-field '${options.vectorField ?? "auto"}'`,
  ];
  if (typeof options.depth === "number") args.push(`--depth ${Math.max(0, Math.floor(options.depth))}`);
  const command = [
    "export MAMBA_ROOT_PREFIX=\"$HOME/mamba\"",
    "eval \"$($HOME/micromamba/bin/micromamba shell hook --shell bash)\"",
    "micromamba activate torch-gpu",
    `PYTHONPATH=. python scripts/query_physics_tensor_slice.py ${args.join(" ")}`,
  ].join(" && ");
  const stdout = execFileSync("bash", ["-lc", command], {
    cwd: repoRoot,
    encoding: "utf8",
    timeout: 120000,
    stdio: ["ignore", "pipe", "pipe"],
  });
  return JSON.parse(stdout) as Record<string, unknown>;
}

export function getPhysicsStatusResponse(): PhysicsStatusSummary {
  return getPhysicsWorkbenchSummary();
}
