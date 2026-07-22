import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { loadCanonicalStateSpaceRegistry } from "@/lib/stateSpaceRegistry";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "start_model_server.slurm"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
export const CANONICAL_REGISTRY_ARTIFACT_PATH = "artifacts/state_space/registry.json";
const repoAbsolute = repoRoot;

export type SlurmSubmitMode = "sbatch" | "manual";

export type SlurmJobResources = {
  gpuCount: number;
  memoryGb: number;
  timeLimit: string;
  cpus: number;
  partition: string;
  jobName: string;
  environmentName: string;
};

export type SlurmJobTemplate = {
  id: string;
  experimentId: string;
  name: string;
  description: string;
  scriptPath: string | null;
  category: "runtime" | "evaluation" | "training" | "interactive";
  launchMode: "interactive_manual" | "batch_slurm" | "managed_worker" | "persistent_service";
  artifacts: string[];
  safeToSubmit: boolean;
  submitMode: SlurmSubmitMode;
  commandPreview?: string | null;
  riskNote: string;
  defaults: SlurmJobResources;
};

type CommandResult = {
  ok: boolean;
  stdout: string;
  stderr: string;
  error?: string;
};

type SlurmRenderInput = Partial<SlurmJobResources> & {
  templateId?: string;
};

const templates: SlurmJobTemplate[] = [
  {
    id: "interactive-gpu-session",
    experimentId: "interactive-transformer-session",
    name: "Interactive GPU Session",
    description: "Preview an explicit `srun --pty` command for a hands-on GPU debugging shell.",
    scriptPath: null,
    category: "interactive",
    launchMode: "interactive_manual",
    artifacts: [],
    safeToSubmit: false,
    submitMode: "manual",
    riskNote: "This requests an interactive GPU shell and must be launched manually from a terminal.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "01:00:00",
      cpus: 4,
      partition: "ocf-hpc",
      jobName: "mlworkshop_interactive",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "start-model-server",
    experimentId: "transformer-model-server",
    name: "Persistent Model Server",
    description: "Launch the persistent GPU-backed live inference server.",
    scriptPath: "scripts/start_model_server.slurm",
    category: "runtime",
    launchMode: "persistent_service",
    artifacts: ["artifacts/runtime/runtime_state.json", "artifacts/runtime/server_url.txt"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This will request GPU resources and keep the checkpoint loaded until the Slurm job exits.",
    defaults: {
      gpuCount: 1,
      memoryGb: 32,
      timeLimit: "08:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_model_server",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-eval-suite",
    experimentId: "transformer-eval-smoke",
    name: "Eval Smoke Suite",
    description: "Generate fallback smoke artifacts and bounded eval traces.",
    scriptPath: "scripts/mlworkshop_eval_smoke.slurm",
    category: "evaluation",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/eval_runs/latest_smoke_eval.json"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This will run bounded GPU eval checks and write snapshot provenance artifacts.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "00:30:00",
      cpus: 4,
      partition: "ocf-hpc",
      jobName: "mlworkshop_eval_smoke",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-cloze-benchmark",
    experimentId: "transformer-cloze-benchmark",
    name: "Cloze Benchmark",
    description: "Run the cloze benchmark in a dedicated GPU allocation and save traces.",
    scriptPath: "scripts/run_cloze_benchmark.slurm",
    category: "evaluation",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/eval_runs/cloze/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This will request GPU resources and persist cloze trace artifacts.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "00:20:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_cloze",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-sentence-benchmark",
    experimentId: "transformer-sentence-benchmark",
    name: "Sentence Benchmark",
    description: "Run the sentence suite in a dedicated GPU allocation and save traces.",
    scriptPath: "scripts/run_sentence_benchmark.slurm",
    category: "evaluation",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/eval_runs/sentence_suite/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This will request GPU resources and persist sentence-suite trace artifacts.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "00:20:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_sentence",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-checkpoint-smoke",
    experimentId: "transformer-checkpoint-smoke",
    name: "Checkpoint Smoke Test",
    description: "Run the checkpoint load and forward-pass smoke test on compute.",
    scriptPath: "scripts/run_checkpoint_smoke.slurm",
    category: "evaluation",
    launchMode: "batch_slurm",
    artifacts: ["logs/checkpoint_smoke-<jobid>.out"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This will request GPU resources for a bounded checkpoint-load validation run.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "00:15:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_ckpt_smoke",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-posttraining-placeholder",
    experimentId: "transformer-posttraining-placeholder",
    name: "Post-Training Placeholder",
    description: "Reserve a named placeholder for future SFT/RLHF orchestration without starting real training logic.",
    scriptPath: "scripts/posttrain_placeholder.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/training_runs/posttrain_placeholder_<jobid>.json"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This template is a placeholder only. It does not launch real training, but it still requests scheduled resources.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "00:20:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_posttrain_placeholder",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-training-placeholder",
    experimentId: "transformer-training-placeholder",
    name: "Training Placeholder",
    description: "Reserve a safe placeholder for future training orchestration without launching a real optimization loop.",
    scriptPath: "scripts/training_placeholder.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/training_runs/training_placeholder_<jobid>.json"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This requests scheduled resources but only emits placeholder metadata. It does not start real training.",
    defaults: {
      gpuCount: 1,
      memoryGb: 32,
      timeLimit: "00:30:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_training_placeholder",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "start-physics-worker",
    experimentId: "start-physics-server",
    name: "Physics Control Service",
    description: "Launch the bounded Physics-AI FastAPI control service on the compute-node environment for approved experiment execution and comparisons.",
    scriptPath: "scripts/start_physics_worker.slurm",
    category: "runtime",
    launchMode: "persistent_service",
    artifacts: ["artifacts/runtime/physics_runtime_state.json"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "This starts the approved physics control service. It does not expose arbitrary shell execution.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "08:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_physics_worker",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-turbulence-baseline",
    experimentId: "run-turbulence-baseline",
    name: "Turbulence Baseline Forecaster",
    description: "Launch the approved turbulence baseline module runner on the node-local `torch-gpu` environment.",
    scriptPath: "scripts/run_turbulence_baseline.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/physics_ai/turbulence/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Bounded node-local execution path. Artifacts come from the module runner, not from notebook-host state.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "01:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_turbulence_baseline",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-turbulence-hybrid",
    experimentId: "run-turbulence-hybrid",
    name: "Turbulence Physical-AI Hybrid",
    description: "Launch the approved turbulence hybrid module runner on the node-local `torch-gpu` environment.",
    scriptPath: "scripts/run_turbulence_hybrid.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/physics_ai/turbulence/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Bounded node-local execution path. Artifacts come from the module runner, not from notebook-host state.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "01:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_turbulence_hybrid",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-mhd-baseline",
    experimentId: "run-mhd-baseline",
    name: "MHD Baseline Forecaster",
    description: "Launch the approved MHD baseline module runner on the node-local `torch-gpu` environment.",
    scriptPath: "scripts/run_mhd_baseline.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/physics_ai/mhd/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Bounded node-local execution path. Artifacts come from the module runner, not from notebook-host state.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "01:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_mhd_baseline",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-mhd-hybrid",
    experimentId: "run-mhd-hybrid",
    name: "MHD Physical-AI Hybrid",
    description: "Launch the approved MHD hybrid module runner on the node-local `torch-gpu` environment.",
    scriptPath: "scripts/run_mhd_hybrid.slurm",
    category: "training",
    launchMode: "batch_slurm",
    artifacts: ["artifacts/physics_ai/mhd/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Bounded node-local execution path. Artifacts come from the module runner, not from notebook-host state.",
    defaults: {
      gpuCount: 1,
      memoryGb: 24,
      timeLimit: "01:00:00",
      cpus: 4,
      partition: "",
      jobName: "mlworkshop_mhd_hybrid",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-well-fno-baseline",
    experimentId: "run-turbulence-gravity-cooling-fno",
    name: "Well FNO Published Baseline",
    description: "Import the published The Well FNO benchmark record for the selected dataset.",
    scriptPath: "scripts/start_physics_worker.slurm",
    category: "evaluation",
    launchMode: "managed_worker",
    artifacts: ["artifacts/physics_ai/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Imports published benchmark metrics only; no raw prediction volume is implied.",
    defaults: {
      gpuCount: 1,
      memoryGb: 16,
      timeLimit: "00:20:00",
      cpus: 2,
      partition: "",
      jobName: "mlworkshop_well_fno",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-well-tfno-baseline",
    experimentId: "run-turbulence-gravity-cooling-tfno",
    name: "Well TFNO Published Baseline",
    description: "Import the published The Well TFNO benchmark record for the selected dataset.",
    scriptPath: "scripts/start_physics_worker.slurm",
    category: "evaluation",
    launchMode: "managed_worker",
    artifacts: ["artifacts/physics_ai/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Imports published benchmark metrics only; no raw prediction volume is implied.",
    defaults: {
      gpuCount: 1,
      memoryGb: 16,
      timeLimit: "00:20:00",
      cpus: 2,
      partition: "",
      jobName: "mlworkshop_well_tfno",
      environmentName: "torch-gpu",
    },
  },
  {
    id: "run-well-unet-baseline",
    experimentId: "run-turbulence-gravity-cooling-unet",
    name: "Well U-Net Published Baseline",
    description: "Import the published The Well U-Net or ConvNext U-Net benchmark record for the selected dataset.",
    scriptPath: "scripts/start_physics_worker.slurm",
    category: "evaluation",
    launchMode: "managed_worker",
    artifacts: ["artifacts/physics_ai/"],
    safeToSubmit: true,
    submitMode: "sbatch",
    riskNote: "Imports published benchmark metrics only; no raw prediction volume is implied.",
    defaults: {
      gpuCount: 1,
      memoryGb: 16,
      timeLimit: "00:20:00",
      cpus: 2,
      partition: "",
      jobName: "mlworkshop_well_unet",
      environmentName: "torch-gpu",
    },
  },
];

function runCommand(command: string, args: string[]): CommandResult {
  try {
    const stdout = execFileSync(command, args, {
      cwd: repoRoot,
      encoding: "utf8",
      timeout: 8000,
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

function clampInteger(value: unknown, fallback: number, minValue: number) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return fallback;
  return Math.max(minValue, Math.round(numeric));
}

function normalizeResources(template: SlurmJobTemplate, overrides: SlurmRenderInput = {}): SlurmJobResources {
  return {
    gpuCount: clampInteger(overrides.gpuCount, template.defaults.gpuCount, 0),
    memoryGb: clampInteger(overrides.memoryGb, template.defaults.memoryGb, 1),
    timeLimit: typeof overrides.timeLimit === "string" && overrides.timeLimit.trim()
      ? overrides.timeLimit.trim()
      : template.defaults.timeLimit,
    cpus: clampInteger(overrides.cpus, template.defaults.cpus, 1),
    partition: typeof overrides.partition === "string" ? overrides.partition.trim() : template.defaults.partition,
    jobName: typeof overrides.jobName === "string" && overrides.jobName.trim()
      ? overrides.jobName.trim()
      : template.defaults.jobName,
    environmentName: typeof overrides.environmentName === "string" && overrides.environmentName.trim()
      ? overrides.environmentName.trim()
      : template.defaults.environmentName,
  };
}

function validateResources(resources: SlurmJobResources) {
  const errors: string[] = [];
  if (!/^\d{2}:\d{2}:\d{2}$/.test(resources.timeLimit)) errors.push("timeLimit must use HH:MM:SS.");
  if (!/^[A-Za-z0-9_.-]+$/.test(resources.jobName)) errors.push("jobName contains invalid characters.");
  if (!/^[A-Za-z0-9_.-]+$/.test(resources.environmentName)) errors.push("environmentName contains invalid characters.");
  return errors;
}

function replaceOrInsertDirective(script: string, flag: string, value: string) {
  const escapedFlag = flag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`^#SBATCH\\s+${escapedFlag}.*$`, "m");
  const joiner = flag.includes("=") || flag.endsWith(":") ? "" : " ";
  const directive = `#SBATCH ${flag}${joiner}${value}`;
  if (pattern.test(script)) return script.replace(pattern, directive);
  const lines = script.split(/\r?\n/);
  const insertAfter = lines.findIndex((line) => !line.startsWith("#!") && !line.startsWith("#SBATCH"));
  const index = insertAfter === -1 ? lines.length : insertAfter;
  lines.splice(index, 0, directive);
  return lines.join("\n");
}

function ensureTrailingNewline(value: string) {
  return value.endsWith("\n") ? value : `${value}\n`;
}

function renderInteractiveCommand(resources: SlurmJobResources) {
  const partition = resources.partition ? `-p ${resources.partition} ` : "";
  return [
    "# Interactive GPU session request",
    "export MAMBA_ROOT_PREFIX=\"$HOME/mamba\"",
    "eval \"$($HOME/micromamba/bin/micromamba shell hook --shell bash)\"",
    `srun --pty ${partition}--job-name=${resources.jobName} --gres=gpu:${resources.gpuCount} --cpus-per-task=${resources.cpus} --mem=${resources.memoryGb}G --time=${resources.timeLimit} bash -lc 'cd ${repoAbsolute} && micromamba activate ${resources.environmentName} && bash'`,
  ].join("\n");
}

function renderScript(template: SlurmJobTemplate, resources: SlurmJobResources) {
  if (template.submitMode === "manual") return renderInteractiveCommand(resources);
  const absolute = path.join(repoRoot, template.scriptPath ?? "");
  let script = fs.readFileSync(absolute, "utf8");
  script = replaceOrInsertDirective(script, "--job-name=", resources.jobName);
  script = replaceOrInsertDirective(script, "--gres=gpu:", String(resources.gpuCount));
  script = replaceOrInsertDirective(script, "--cpus-per-task=", String(resources.cpus));
  script = replaceOrInsertDirective(script, "--mem=", `${resources.memoryGb}G`);
  script = replaceOrInsertDirective(script, "--time=", resources.timeLimit);
  if (resources.partition) {
    if (/^#SBATCH\s+-p\s+/m.test(script)) {
      script = script.replace(/^#SBATCH\s+-p\s+.*$/m, `#SBATCH -p ${resources.partition}`);
    } else if (/^#SBATCH\s+--partition=/m.test(script)) {
      script = script.replace(/^#SBATCH\s+--partition=.*$/m, `#SBATCH --partition=${resources.partition}`);
    } else {
      script = replaceOrInsertDirective(script, "--partition=", resources.partition);
    }
  }
  script = script.replace(/micromamba activate\s+[^\s]+/g, `micromamba activate ${resources.environmentName}`);
  return ensureTrailingNewline(script);
}

function writeTemporaryScript(script: string, templateId: string) {
  const filename = `mlworkshop-${templateId}-${Date.now()}.slurm`;
  const tempPath = path.join(os.tmpdir(), filename);
  fs.writeFileSync(tempPath, script, { encoding: "utf8" });
  return tempPath;
}

type RenderPayload = {
  ok: boolean;
  template?: ReturnType<typeof enrichTemplate>;
  script?: string;
  resources?: SlurmJobResources;
  error?: string;
};

function enrichTemplate(template: SlurmJobTemplate) {
  const registry = loadCanonicalStateSpaceRegistry();
  const canonicalTemplate = Array.isArray(registry?.slurm_templates)
    ? (registry?.slurm_templates as Array<Record<string, unknown>>).find((item) => item.id === template.id)
    : null;
  return {
    ...template,
    exists: template.scriptPath ? fs.existsSync(path.join(repoRoot, template.scriptPath)) : true,
    canonicalSource: registry ? "artifacts/state_space/registry.json" : "frontend_static_registry",
    canonicalExperimentId: typeof canonicalTemplate?.experiment_id === "string" ? canonicalTemplate.experiment_id : template.experimentId,
  };
}

function findTemplate(templateId: string) {
  return templates.find((item) => item.id === templateId) ?? null;
}

export function listSlurmTemplates() {
  return templates.map(enrichTemplate);
}

export function renderJobTemplate(templateId: string, overrides: SlurmRenderInput = {}): RenderPayload {
  const template = findTemplate(templateId);
  if (!template) return { ok: false, error: `Unknown template: ${templateId}` };
  if (template.scriptPath && !fs.existsSync(path.join(repoRoot, template.scriptPath))) {
    return { ok: false, error: `Template script missing: ${template.scriptPath}` };
  }
  const resources = normalizeResources(template, overrides);
  const errors = validateResources(resources);
  if (errors.length > 0) return { ok: false, error: errors[0] };
  return {
    ok: true,
    template: enrichTemplate(template),
    script: renderScript(template, resources),
    resources,
  };
}

export function submitJobTemplate(templateId: string, overrides: SlurmRenderInput = {}) {
  const rendered = renderJobTemplate(templateId, overrides);
  if (!rendered.ok || !rendered.template || !rendered.script || !rendered.resources) return rendered;
  if (rendered.template.submitMode !== "sbatch" || !rendered.template.safeToSubmit) {
    return {
      ok: false,
      error: "This template must be launched manually. Render the script or command preview and run it explicitly.",
      template: rendered.template,
      script: rendered.script,
      resources: rendered.resources,
    };
  }

  const tempPath = writeTemporaryScript(rendered.script, templateId);
  const result = runCommand("sbatch", [tempPath]);
  if (!result.ok) {
    return {
      ok: false,
      error: result.error ?? (result.stderr || "sbatch failed"),
      template: rendered.template,
      script: rendered.script,
      resources: rendered.resources,
      tempPath,
    };
  }
  const match = result.stdout.match(/Submitted batch job (\d+)/);
  return {
    ok: true,
    template: rendered.template,
    script: rendered.script,
    resources: rendered.resources,
    stdout: result.stdout,
    jobId: match?.[1] ?? null,
    tempPath,
  };
}

export function queryJobStatus(jobId: string) {
  const squeue = runCommand("squeue", ["-j", jobId, "-o", "%i|%t|%P|%M|%R|%N|%j"]);
  const sacct = runCommand("sacct", ["-j", jobId, "--format=JobID,JobName,Partition,State,ExitCode,Elapsed,NodeList"]);
  return {
    ok: squeue.ok || sacct.ok,
    squeue: squeue.stdout,
    sacct: sacct.stdout,
    errors: [squeue.error, sacct.error].filter(Boolean),
  };
}

export function readJobLogs(jobId: string) {
  const logsDir = path.join(repoRoot, "logs");
  const entries = fs.existsSync(logsDir)
    ? fs.readdirSync(logsDir).filter((name) => name.includes(jobId))
    : [];
  const files = entries.map((name) => {
    const fullPath = path.join(logsDir, name);
    const lines = fs.readFileSync(fullPath, "utf8").split(/\r?\n/).filter(Boolean);
    return {
      path: path.relative(repoRoot, fullPath),
      lastLines: lines.slice(-20),
    };
  });
  return { ok: files.length > 0, files };
}

export function cancelJob(jobId: string, allowCancel: boolean) {
  if (!allowCancel) {
    return { ok: false, error: "Cancellation requires explicit allowCancel=true." };
  }
  const result = runCommand("scancel", [jobId]);
  return result.ok ? { ok: true, stdout: result.stdout } : { ok: false, error: result.error ?? result.stderr };
}
