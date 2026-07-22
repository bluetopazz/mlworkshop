import fs from "node:fs";
import path from "node:path";

import { getExperimentDefinition, getExperimentForTemplate } from "@/lib/experimentRegistry";
import { getLiveRuntimeInfo } from "@/lib/liveModelServer";
import { listPhysicsRuns } from "@/lib/physicsAi";
import type { ServerIntelligenceSummary, SqueueRow } from "@/lib/serverIntelligence";
import { getServerIntelligenceSummary } from "@/lib/serverIntelligence";
import { listSlurmTemplates } from "@/lib/slurmJobs";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "serve_model_eval.py"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const runtimeDir = path.join(repoRoot, "artifacts", "runtime");
const sessionsDir = path.join(runtimeDir, "sessions");

export type HpcSessionStatus =
  | "running"
  | "pending"
  | "worker_reachable"
  | "worker_unreachable"
  | "stale"
  | "stopped"
  | "completed";

export type HpcSession = {
  id: string;
  title: string;
  scope: "slurm_allocation" | "managed_worker";
  launchMode: "interactive_manual" | "batch_slurm" | "managed_worker" | "persistent_service";
  status: HpcSessionStatus;
  statusLabel: string;
  domain: string;
  templateId: string | null;
  experimentId: string | null;
  experimentName: string | null;
  jobId: string | null;
  jobName: string | null;
  node: string | null;
  partition: string | null;
  workerUrl: string | null;
  workerReachable: boolean;
  runtimeStateFresh: boolean;
  staleReason: string | null;
  startedAt: string | null;
  updatedAt: string;
  attachInstructions: string[];
  artifactsRoot: string | null;
  logs: string[];
  sourceType?: string;
  sourceLabel?: string;
  confidence?: "high" | "moderate" | "guarded" | "low";
  freshness?: "live" | "recent" | "stale" | "unknown";
  contradictionFlags?: string[];
};

export type HpcSessionSummary = {
  generatedAt: string;
  controlHost: {
    hostname: string | null;
    nodeRole: "login" | "compute" | "unknown";
  };
  sessions: HpcSession[];
  activeSessionId: string | null;
  warnings: string[];
};

function ensureSessionsDir() {
  fs.mkdirSync(sessionsDir, { recursive: true });
}

function runtimeStatePath() {
  return path.join(runtimeDir, "runtime_state.json");
}

function physicsRuntimeStatePath() {
  return path.join(runtimeDir, "physics_runtime_state.json");
}

function deriveTemplateId(job: SqueueRow, runtimeJobId: string | null) {
  if (runtimeJobId && job.jobId === runtimeJobId) return "start-model-server";
  const lower = job.jobName.toLowerCase();
  const template = listSlurmTemplates().find((item) => item.defaults.jobName === job.jobName);
  if (template) return template.id;
  if (lower.includes("model_server")) return "start-model-server";
  if (lower.includes("interactive")) return "interactive-gpu-session";
  if (lower.includes("cloze")) return "run-cloze-benchmark";
  if (lower.includes("sentence")) return "run-sentence-benchmark";
  if (lower.includes("eval_smoke") || lower.includes("eval-smoke")) return "run-eval-suite";
  if (lower.includes("ckpt") || lower.includes("checkpoint")) return "run-checkpoint-smoke";
  if (lower.includes("posttrain")) return "run-posttraining-placeholder";
  if (lower.includes("training")) return "run-training-placeholder";
  return null;
}

function statusFromJob(job: SqueueRow): HpcSessionStatus {
  if (["R", "CG"].includes(job.state)) return "running";
  if (["PD", "CF"].includes(job.state)) return "pending";
  if (["CD"].includes(job.state)) return "completed";
  return "running";
}

function sessionFromJob(job: SqueueRow, runtimeJobId: string | null): HpcSession {
  const templateId = deriveTemplateId(job, runtimeJobId);
  const experiment = getExperimentForTemplate(templateId);
  const interactive = templateId === "interactive-gpu-session";
  return {
    id: `job-${job.jobId}`,
    title: experiment?.name ?? job.jobName,
    scope: "slurm_allocation",
    launchMode: interactive ? "interactive_manual" : "batch_slurm",
    status: statusFromJob(job),
    statusLabel: job.state === "PD" ? "PENDING" : job.state === "CG" ? "COMPLETING" : "RUNNING",
    domain: experiment?.domain ?? "transformer",
    templateId,
    experimentId: experiment?.id ?? null,
    experimentName: experiment?.name ?? null,
    jobId: job.jobId,
    jobName: job.jobName,
    node: job.nodeList || null,
    partition: job.partition || null,
    workerUrl: null,
    workerReachable: false,
    runtimeStateFresh: true,
    staleReason: null,
    startedAt: null,
    updatedAt: new Date().toISOString(),
    attachInstructions: interactive
      ? [
        `srun --jobid=${job.jobId} --pty bash -l`,
        "Activate the intended environment inside the allocation before running experiments.",
      ]
      : [`scontrol show job ${job.jobId}`],
    artifactsRoot: experiment?.artifacts[0] ?? null,
    logs: [`logs/*${job.jobId}*`],
    sourceType: "SLURM_ACTIVE",
    sourceLabel: "Active Slurm job",
    confidence: "high",
    freshness: ["R", "CG", "PD", "CF"].includes(job.state) ? "live" : "recent",
    contradictionFlags: [],
  };
}

function staleReasonForRuntimeState(state: Record<string, unknown> | null, activeJobIds: Set<string>, reachable: boolean) {
  if (!state) return null;
  const status = typeof state.status === "string" ? state.status.toLowerCase() : "";
  if (["stopped", "failed", "dead"].includes(status)) {
    return `runtime_state.json reports status=${status}`;
  }
  const jobId = state.job_id !== undefined && state.job_id !== null ? String(state.job_id) : null;
  if (jobId && !activeJobIds.has(jobId) && !reachable) {
    return `runtime_state.json references job ${jobId}, but it is not present in active Slurm jobs.`;
  }
  return null;
}

function workerSessionFromRuntime(
  state: Record<string, unknown>,
  intel: ServerIntelligenceSummary,
  reachable: boolean,
) {
  const jobId = state.job_id !== undefined && state.job_id !== null ? String(state.job_id) : null;
  const activeJobIds = new Set(intel.activeJobs.map((job) => job.jobId));
  const staleReason = staleReasonForRuntimeState(state, activeJobIds, reachable);
  const status = staleReason
    ? "stale"
    : reachable
      ? "worker_reachable"
      : jobId && activeJobIds.has(jobId)
        ? "worker_unreachable"
        : typeof state.status === "string" && state.status.toLowerCase() === "stopped"
          ? "stopped"
          : "running";

  return {
    id: `worker-${jobId ?? "runtime"}`,
    title: "Transformer Model Server",
    scope: "managed_worker" as const,
    launchMode: "persistent_service" as const,
    status,
    statusLabel:
      status === "worker_reachable"
        ? "WORKER REACHABLE"
        : status === "worker_unreachable"
          ? "WORKER UNREACHABLE"
          : status === "stale"
            ? "STALE RUNTIME STATE"
            : status === "stopped"
              ? "STOPPED"
              : "RUNNING",
    domain: "transformer",
    templateId: "start-model-server",
    experimentId: "transformer-model-server",
    experimentName: getExperimentDefinition("transformer-model-server")?.name ?? "Transformer Model Server",
    jobId,
    jobName: intel.modelServerJob?.JobName ?? "mlworkshop_model_server",
    node: typeof state.node === "string" ? state.node : intel.modelServer.node,
    partition: intel.modelServerJob?.Partition ?? intel.currentPartition ?? null,
    workerUrl: typeof state.url === "string" ? state.url : intel.modelServer.serverUrl,
    workerReachable: reachable,
    runtimeStateFresh: !staleReason,
    staleReason,
    startedAt: typeof state.started_at === "string" ? state.started_at : null,
    updatedAt: new Date().toISOString(),
    attachInstructions: jobId
      ? [`srun --jobid=${jobId} --pty bash -l`, "Use the allocated node for runtime maintenance; do not debug the model server on the login host."]
      : ["sbatch scripts/start_model_server.slurm"],
    artifactsRoot: "artifacts/runtime",
    logs: jobId ? [`logs/*${jobId}*`, runtimeStatePath().replace(`${repoRoot}/`, "")] : [runtimeStatePath().replace(`${repoRoot}/`, "")],
    sourceType: reachable ? "LIVE_RUNTIME" : "RUNTIME_STATE_FILE",
    sourceLabel: reachable ? "Live runtime" : "Runtime state file",
    confidence: reachable ? "high" : staleReason ? "low" : "moderate",
    freshness: reachable ? "live" : staleReason ? "stale" : "recent",
    contradictionFlags: staleReason ? [staleReason] : [],
  } satisfies HpcSession;
}

function physicsWorkerSessionFromRuntime(state: Record<string, unknown>): HpcSession {
  const experiment = getExperimentDefinition("start-physics-server");
  const statusValue = typeof state.status === "string" ? state.status.toLowerCase() : "offline";
  return {
    id: "worker-physics-runtime",
    title: "Physics Control Service",
    scope: "managed_worker",
    launchMode: "persistent_service",
    status: statusValue === "offline" ? "stopped" : statusValue === "running" ? "running" : "worker_reachable",
    statusLabel: statusValue.replaceAll("_", " ").toUpperCase(),
    domain: "physics_ai",
    templateId: "start-physics-worker",
    experimentId: "start-physics-server",
    experimentName: experiment?.name ?? "Physics Control Service",
    jobId: null,
    jobName: "mlworkshop_physics_server",
    node: typeof state.node === "string" ? state.node : "segfault",
    partition: null,
    workerUrl: typeof state.url === "string" ? state.url : null,
    workerReachable: typeof state.status === "string" && state.status !== "offline",
    runtimeStateFresh: true,
    staleReason: null,
    startedAt: typeof state.updated_at === "string" ? state.updated_at : null,
    updatedAt: new Date().toISOString(),
    attachInstructions: ["Use approved /physics-ai launches or start the service via sbatch scripts/start_physics_worker.slurm."],
    artifactsRoot: "artifacts/physics_ai",
    logs: [physicsRuntimeStatePath().replace(`${repoRoot}/`, "")],
    sourceType: statusValue === "offline" ? "RUNTIME_STATE_FILE" : "LIVE_RUNTIME",
    sourceLabel: statusValue === "offline" ? "Physics runtime state file" : "Physics control service",
    confidence: statusValue === "offline" ? "guarded" : "moderate",
    freshness: statusValue === "offline" ? "stale" : "recent",
    contradictionFlags: [],
  };
}

function physicsRunSession(run: ReturnType<typeof listPhysicsRuns>[number]): HpcSession {
  const experiment = getExperimentDefinition(run.experiment_id);
  const workerUrl = typeof run.worker_url === "string" ? run.worker_url : null;
  const runLogs = Array.isArray(run.logs) ? run.logs : [];
  return {
    id: `physics-run-${run.run_id}`,
    title: experiment?.name ?? run.experiment_id,
    scope: run.worker_id ? "managed_worker" : "slurm_allocation",
    launchMode: (run.execution_backend ?? run.launch_mode ?? "managed_worker") as HpcSession["launchMode"],
    status: run.job_id ? (workerUrl ? "worker_reachable" : "worker_unreachable") : "completed",
    statusLabel: run.job_id ? (workerUrl ? "WORKER REACHABLE" : "WORKER UNREACHABLE") : "COMPLETED",
    domain: "physics_ai",
    templateId: run.template_id ?? null,
    experimentId: run.experiment_id,
    experimentName: experiment?.name ?? run.experiment_id,
    jobId: run.job_id,
    jobName: run.experiment_id,
    node: run.node ?? null,
    partition: null,
    workerUrl,
    workerReachable: Boolean(workerUrl),
    runtimeStateFresh: true,
    staleReason: null,
    startedAt: run.created_at,
    updatedAt: run.updated_at,
    attachInstructions: run.job_id
      ? [`srun --jobid=${run.job_id} --pty bash -l`, "Inspect artifacts from the compute-node environment rather than the notebook host."]
      : ["Inspect artifacts and logs through /physics-ai and /ledger."],
    artifactsRoot: Object.values(run.artifact_paths ?? {})[0] ?? null,
    logs: runLogs.length > 0 ? runLogs : ["artifacts/runtime/physics_runtime_state.json"],
    sourceType: run.source_truth_label ?? run.source_type ?? "ARTIFACT_MANIFEST",
    sourceLabel: run.source_truth_label ?? run.source_type.replaceAll("_", " "),
    confidence: run.job_id || run.worker_id ? "moderate" : "guarded",
    freshness: run.job_id || run.worker_id ? "recent" : "stale",
    contradictionFlags: [],
  };
}

function persistSessions(sessions: HpcSession[]) {
  ensureSessionsDir();
  for (const session of sessions) {
    fs.writeFileSync(path.join(sessionsDir, `${session.id}.json`), JSON.stringify(session, null, 2), "utf8");
  }
  fs.writeFileSync(
    path.join(sessionsDir, "index.json"),
    JSON.stringify({
      generatedAt: new Date().toISOString(),
      sessions: sessions.map((session) => session.id),
    }, null, 2),
    "utf8",
  );
}

export async function getHpcSessionSummary(intel?: ServerIntelligenceSummary): Promise<HpcSessionSummary> {
  const serverIntel = intel ?? await getServerIntelligenceSummary();
  const runtime = await getLiveRuntimeInfo();
  const warnings = [...serverIntel.warnings];
  const runtimeJobId = runtime.state?.job_id !== undefined && runtime.state?.job_id !== null ? String(runtime.state.job_id) : null;

  const sessions = [
    ...serverIntel.activeJobs.map((job) => sessionFromJob(job, runtimeJobId)),
    ...serverIntel.queuedJobs
      .filter((job) => !serverIntel.activeJobs.some((active) => active.jobId === job.jobId))
      .map((job) => sessionFromJob(job, runtimeJobId)),
  ];

  if (runtime.state && !sessions.some((session) => session.jobId === runtimeJobId && session.scope === "managed_worker")) {
    sessions.unshift(workerSessionFromRuntime(runtime.state as Record<string, unknown>, serverIntel, runtime.reachable));
  } else if (runtime.state) {
    const worker = workerSessionFromRuntime(runtime.state as Record<string, unknown>, serverIntel, runtime.reachable);
    const withoutDuplicate = sessions.filter((session) => session.jobId !== worker.jobId || session.scope !== "managed_worker");
    withoutDuplicate.unshift(worker);
    sessions.splice(0, sessions.length, ...withoutDuplicate);
  }

  if (runtime.state && sessions[0]?.scope === "managed_worker" && sessions[0].status === "stale" && sessions[0].staleReason) {
    warnings.push(sessions[0].staleReason);
  }

  if (fs.existsSync(physicsRuntimeStatePath())) {
    try {
      const payload = JSON.parse(fs.readFileSync(physicsRuntimeStatePath(), "utf8")) as Record<string, unknown>;
      sessions.push(physicsWorkerSessionFromRuntime(payload));
    } catch {
      warnings.push("physics_runtime_state.json could not be parsed.");
    }
  }

  for (const run of listPhysicsRuns()) {
    if (run.job_id || run.worker_id || run.template_id) {
      const session = physicsRunSession(run);
      if (!sessions.some((item) => item.id === session.id)) sessions.push(session);
    }
  }

  persistSessions(sessions);

  return {
    generatedAt: new Date().toISOString(),
    controlHost: {
      hostname: serverIntel.hostname,
      nodeRole: serverIntel.localNodeRole,
    },
    sessions,
    activeSessionId: sessions.find((session) => session.scope === "managed_worker" && session.status === "worker_reachable")?.id
      ?? sessions.find((session) => session.status === "running")?.id
      ?? null,
    warnings,
  };
}

export function projectSessionSummaryByDomain(
  summary: HpcSessionSummary,
  domain: "transformer" | "physics_ai" | "hpc" | "ledger" | "all",
): HpcSessionSummary {
  if (domain === "all" || domain === "hpc" || domain === "ledger") return summary;
  const sessions = summary.sessions.filter((session) => session.domain === domain);
  return {
    ...summary,
    sessions,
    activeSessionId: sessions.find((session) => session.scope === "managed_worker" && session.status === "worker_reachable")?.id
      ?? sessions.find((session) => session.status === "running")?.id
      ?? null,
  };
}
