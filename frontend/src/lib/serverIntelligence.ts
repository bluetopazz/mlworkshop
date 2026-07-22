import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import { getLiveRuntimeInfo } from "@/lib/liveModelServer";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "serve_model_eval.py"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();

type CommandResult = {
  ok: boolean;
  stdout: string;
  stderr: string;
  error?: string;
};

export type SinfoRow = {
  partition: string;
  availability: string;
  nodes: number | null;
  gres: string;
  memoryMb: number | null;
  timeLimit: string;
  nodeList: string;
  gpuCount: number;
  gpuLabel: string | null;
};

export type SqueueRow = {
  jobId: string;
  state: string;
  partition: string;
  elapsed: string;
  reason: string;
  nodeList: string;
  jobName: string;
};

export type NvidiaRow = {
  name: string;
  memoryTotalMb: number | null;
  memoryUsedMb: number | null;
  utilizationGpu: number | null;
};

export type ServerIntelligenceSummary = {
  generatedAt: string;
  hostname: string | null;
  currentNode: string | null;
  currentPartition: string | null;
  cudaStatus: "ready" | "unavailable" | "unknown";
  modelServer: {
    jobId: string | null;
    node: string | null;
    status: string | null;
    health: string | null;
    reachable: boolean;
    queueDepth: number | null;
    uptimeSeconds: number | null;
    serverUrl: string | null;
    gpu: string | null;
    gpuMemoryUsed: number | null;
    gpuMemoryTotal: number | null;
    gpuMemoryFree: number | null;
    gpuUtilization: number | null;
    gpuStatsSource: string | null;
  };
  availableGpus: NvidiaRow[];
  localGpuVisibility: "visible" | "unavailable";
  localNodeRole: "login" | "compute" | "unknown";
  clusterInventory: {
    totalKnownGpus: number;
    gpuPartitions: Array<{ partition: string; gpuCount: number; gpuLabel: string | null; nodes: number | null; availability: string }>;
    activeGpuJobs: number;
    queuedGpuJobs: number;
  };
  partitions: SinfoRow[];
  activeJobs: SqueueRow[];
  queuedJobs: SqueueRow[];
  modelServerJob: Record<string, string> | null;
  warnings: string[];
};

type RawServerProbes = {
  hostname: CommandResult;
  sinfo: CommandResult;
  squeue: CommandResult;
  nvidia: CommandResult;
  scontrol: CommandResult;
};

type NormalizedRuntimeState = {
  jobId: string | null;
  currentNode: string | null;
  currentPartition: string | null;
  cudaStatus: ServerIntelligenceSummary["cudaStatus"];
  localNodeRole: ServerIntelligenceSummary["localNodeRole"];
  modelServer: ServerIntelligenceSummary["modelServer"];
  availableGpus: NvidiaRow[];
  activeJobs: SqueueRow[];
  queuedJobs: SqueueRow[];
  partitions: SinfoRow[];
  modelServerJob: Record<string, string> | null;
  clusterInventory: ServerIntelligenceSummary["clusterInventory"];
  warnings: string[];
};

function runCommand(command: string, args: string[], timeout = 4000): CommandResult {
  try {
    const stdout = execFileSync(command, args, {
      cwd: repoRoot,
      timeout,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    return { ok: true, stdout, stderr: "" };
  } catch (error) {
    const err = error as Error & { stdout?: string; stderr?: string };
    return {
      ok: false,
      stdout: err.stdout ?? "",
      stderr: err.stderr ?? "",
      error: err.message,
    };
  }
}

function parseGpuSpec(gres: string) {
  const match = gres.match(/gpu(?::([^:,]+))?:(\d+)/i);
  return {
    gpuCount: match ? Number(match[2]) : 0,
    gpuLabel: match?.[1] ?? (gres.toLowerCase().includes("gpu") ? "gpu" : null),
  };
}

function parseSinfo(text: string): SinfoRow[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .slice(1)
    .map((line) => line.split("|"))
    .filter((parts) => parts.length >= 7)
    .map(([partition, availability, nodes, gres, memoryMb, timeLimit, nodeList]) => {
      const gpuSpec = parseGpuSpec(gres);
      const normalizedPartition = partition.replace(/\*$/, "");
      return {
        partition: normalizedPartition,
        availability,
        nodes: Number.isFinite(Number(nodes)) ? Number(nodes) : null,
        gres,
        memoryMb: Number.isFinite(Number(memoryMb)) ? Number(memoryMb) : null,
        timeLimit,
        nodeList,
        gpuCount: gpuSpec.gpuCount,
        gpuLabel: gpuSpec.gpuLabel,
      };
    });
}

function parseSqueue(text: string): SqueueRow[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .slice(1)
    .map((line) => line.split("|"))
    .filter((parts) => parts.length >= 7)
    .map(([jobId, state, partition, elapsed, reason, nodeList, jobName]) => ({
      jobId,
      state,
      partition,
      elapsed,
      reason,
      nodeList,
      jobName,
    }));
}

function parseNvidiaSmi(text: string): NvidiaRow[] {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => line.split(",").map((item) => item.trim()))
    .filter((parts) => parts.length >= 4)
    .map(([name, memoryTotalMb, memoryUsedMb, utilizationGpu]) => ({
      name,
      memoryTotalMb: Number.isFinite(Number(memoryTotalMb)) ? Number(memoryTotalMb) : null,
      memoryUsedMb: Number.isFinite(Number(memoryUsedMb)) ? Number(memoryUsedMb) : null,
      utilizationGpu: Number.isFinite(Number(utilizationGpu)) ? Number(utilizationGpu) : null,
    }));
}

function parseScontrolJob(text: string): Record<string, string> | null {
  const normalized = text.replace(/\n/g, " ");
  const fields = ["JobId", "JobName", "Partition", "JobState", "RunTime", "NodeList", "Reason", "StdOut", "StdErr"];
  const result: Record<string, string> = {};
  for (const field of fields) {
    const match = normalized.match(new RegExp(`${field}=([^\\s]+)`));
    if (match) result[field] = match[1];
  }
  return Object.keys(result).length > 0 ? result : null;
}

function asString(value: unknown) {
  return typeof value === "string" && value ? value : null;
}

function asNumber(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function inferNodeRole(hostname: string | null) {
  if (!hostname) return "unknown" as const;
  if (hostname === "segfault") return "login" as const;
  if (hostname === "corruption") return "compute" as const;
  return "unknown" as const;
}

function collectRawProbes(jobId: string | null): RawServerProbes {
  return {
    hostname: runCommand("hostname", []),
    sinfo: runCommand("sinfo", ["-o", "%P|%a|%D|%G|%m|%l|%N"]),
    squeue: runCommand("squeue", ["-u", process.env.USER ?? "", "-o", "%i|%t|%P|%M|%R|%N|%j"]),
    nvidia: runCommand("nvidia-smi", ["--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]),
    scontrol: jobId ? runCommand("scontrol", ["show", "job", jobId]) : { ok: false, stdout: "", stderr: "" },
  };
}

function normalizeRuntimeState(liveInfo: Awaited<ReturnType<typeof getLiveRuntimeInfo>>, probes: RawServerProbes): NormalizedRuntimeState {
  const warnings: string[] = [];
  const hostNameValue = probes.hostname.ok ? probes.hostname.stdout.trim() : null;
  const jobId = liveInfo.state?.job_id ? String(liveInfo.state.job_id) : null;
  const health = liveInfo.health ?? {};
  const partitions = probes.sinfo.ok ? parseSinfo(probes.sinfo.stdout) : [];
  const jobs = probes.squeue.ok ? parseSqueue(probes.squeue.stdout) : [];
  const activeJobs = jobs.filter((job) => ["R", "CG"].includes(job.state));
  const queuedJobs = jobs.filter((job) => ["PD", "CF"].includes(job.state));
  const modelServerJob = probes.scontrol.ok ? parseScontrolJob(probes.scontrol.stdout) : null;
  const availableGpus = probes.nvidia.ok ? parseNvidiaSmi(probes.nvidia.stdout) : [];
  const currentPartition = modelServerJob?.Partition ?? activeJobs.find((job) => job.jobId === jobId)?.partition ?? null;

  if (!probes.sinfo.ok) warnings.push("sinfo unavailable in current runtime.");
  if (!probes.squeue.ok) warnings.push("squeue unavailable in current runtime.");

  const gpuPartitions = partitions
    .filter((row) => row.gpuCount > 0)
    .map((row) => ({
      partition: row.partition,
      gpuCount: row.gpuCount * Math.max(row.nodes ?? 1, 1),
      gpuLabel: row.gpuLabel,
      nodes: row.nodes,
      availability: row.availability,
    }));
  const totalKnownGpus = gpuPartitions.reduce((sum, row) => sum + row.gpuCount, 0);
  const activeGpuJobs = activeJobs.filter((job) => gpuPartitions.some((partition) => partition.partition === job.partition)).length;
  const queuedGpuJobs = queuedJobs.filter((job) => gpuPartitions.some((partition) => partition.partition === job.partition)).length;

  if (!probes.nvidia.ok && asString(health.gpu_name)) {
    warnings.push("Local login-node `nvidia-smi` is unavailable; GPU telemetry is being sourced from the live runtime on the allocated compute node.");
  } else if (!probes.nvidia.ok) {
    warnings.push("`nvidia-smi` is unavailable on the current node and no live runtime GPU telemetry was reachable.");
  }

  const liveGpu = asString(health.gpu_name) ?? asString(liveInfo.state?.gpu);
  const liveGpuMemoryUsed = asNumber(health.gpu_memory_used) ?? asNumber(liveInfo.state?.gpu_memory_used);
  const liveGpuMemoryTotal = asNumber(health.gpu_memory_total) ?? asNumber(liveInfo.state?.gpu_memory_total);
  const liveGpuMemoryFree = asNumber(health.gpu_memory_free) ?? asNumber(liveInfo.state?.gpu_memory_free);
  const liveGpuUtilization = asNumber(health.gpu_utilization) ?? asNumber(liveInfo.state?.gpu_utilization);
  const liveGpuStatsSource = asString(health.gpu_stats_source) ?? asString(liveInfo.state?.gpu_stats_source);
  const modelServerHealth = liveInfo.reachable
    ? (liveInfo.state?.health ? String(liveInfo.state.health) : null)
    : liveInfo.state?.status === "running"
      ? "unreachable"
      : null;

  if (!liveInfo.reachable && liveInfo.state?.status === "running") {
    warnings.push("The model server job is recorded as running, but it is not reachable from the control host.");
  }
  if ((liveInfo.state?.node ? String(liveInfo.state.node) : null) && !liveInfo.reachable && modelServerHealth === "unreachable") {
    warnings.push("Runtime truth is mixed: a compute node is known, but the live runtime endpoint is unreachable.");
  }

  return {
    jobId,
    currentNode: liveInfo.state?.node ? String(liveInfo.state.node) : hostNameValue,
    currentPartition,
    cudaStatus: health.gpu_available === true || (asString(liveInfo.state?.device)?.startsWith("cuda") ?? false) || availableGpus.length > 0
      ? "ready"
      : liveInfo.state || availableGpus.length === 0
        ? "unknown"
        : "unavailable",
    localNodeRole: inferNodeRole(hostNameValue),
    modelServer: {
      jobId,
      node: liveInfo.state?.node ? String(liveInfo.state.node) : null,
      status: liveInfo.state?.status ? String(liveInfo.state.status) : null,
      health: modelServerHealth,
      reachable: liveInfo.reachable,
      queueDepth: asNumber(health.queue_depth) ?? asNumber(liveInfo.state?.queue_depth),
      uptimeSeconds: asNumber(health.uptime_seconds) ?? asNumber(liveInfo.state?.uptime_seconds),
      serverUrl: liveInfo.url,
      gpu: liveGpu,
      gpuMemoryUsed: liveGpuMemoryUsed,
      gpuMemoryTotal: liveGpuMemoryTotal,
      gpuMemoryFree: liveGpuMemoryFree,
      gpuUtilization: liveGpuUtilization,
      gpuStatsSource: liveGpuStatsSource,
    },
    availableGpus,
    activeJobs,
    queuedJobs,
    partitions,
    modelServerJob,
    clusterInventory: {
      totalKnownGpus,
      gpuPartitions,
      activeGpuJobs,
      queuedGpuJobs,
    },
    warnings,
  };
}

export async function getServerIntelligenceSummary(): Promise<ServerIntelligenceSummary> {
  const liveInfo = await getLiveRuntimeInfo();
  const probes = collectRawProbes(liveInfo.state?.job_id ? String(liveInfo.state.job_id) : null);
  const normalized = normalizeRuntimeState(liveInfo, probes);
  const hostNameValue = probes.hostname.ok ? probes.hostname.stdout.trim() : null;

  return {
    generatedAt: new Date().toISOString(),
    hostname: hostNameValue,
    currentNode: normalized.currentNode,
    currentPartition: normalized.currentPartition,
    cudaStatus: normalized.cudaStatus,
    modelServer: normalized.modelServer,
    availableGpus: normalized.availableGpus,
    localGpuVisibility: probes.nvidia.ok ? "visible" : "unavailable",
    localNodeRole: normalized.localNodeRole,
    clusterInventory: normalized.clusterInventory,
    partitions: normalized.partitions,
    activeJobs: normalized.activeJobs,
    queuedJobs: normalized.queuedJobs,
    modelServerJob: normalized.modelServerJob,
    warnings: normalized.warnings,
  };
}
