export type ExperimentLaunchMode =
  | "interactive_manual"
  | "batch_slurm"
  | "managed_worker"
  | "persistent_service";

export type ExperimentDefinition = {
  id: string;
  name: string;
  domain: "transformer" | "physics_ai";
  type: string;
  launchModes: ExperimentLaunchMode[];
  templateIds: string[];
  frontendPage: "/hpc" | "/transformer" | "/ledger" | "/physics-ai";
  relatedNotebook: string | null;
  artifacts: string[];
  workerAction?: string | null;
  notes?: string | null;
};

export const CANONICAL_REGISTRY_ARTIFACT_PATH = "artifacts/state_space/registry.json";
export const CANONICAL_REGISTRY_SOURCE = "python_state_space_registry";

const experiments: ExperimentDefinition[] = [
  {
    id: "interactive-transformer-session",
    name: "Interactive Transformer Session",
    domain: "transformer",
    type: "interactive_session",
    launchModes: ["interactive_manual"],
    templateIds: ["interactive-gpu-session"],
    frontendPage: "/hpc",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: [],
    notes: "Manual Slurm shell for bounded interactive GPU work.",
  },
  {
    id: "transformer-model-server",
    name: "Transformer Model Server",
    domain: "transformer",
    type: "runtime",
    launchModes: ["managed_worker", "persistent_service", "batch_slurm"],
    templateIds: ["start-model-server"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["artifacts/runtime/runtime_state.json", "artifacts/runtime/server_url.txt"],
    workerAction: "serve-model-eval",
    notes: "Persistent GPU-backed inference harness.",
  },
  {
    id: "transformer-eval-smoke",
    name: "Transformer Eval Smoke Suite",
    domain: "transformer",
    type: "evaluation",
    launchModes: ["batch_slurm"],
    templateIds: ["run-eval-suite"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["artifacts/eval_runs/latest_smoke_eval.json"],
  },
  {
    id: "transformer-cloze-benchmark",
    name: "Transformer Cloze Benchmark",
    domain: "transformer",
    type: "evaluation",
    launchModes: ["batch_slurm"],
    templateIds: ["run-cloze-benchmark"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["artifacts/eval_runs/cloze/"],
  },
  {
    id: "transformer-sentence-benchmark",
    name: "Transformer Sentence Benchmark",
    domain: "transformer",
    type: "evaluation",
    launchModes: ["batch_slurm"],
    templateIds: ["run-sentence-benchmark"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["artifacts/eval_runs/sentence_suite/"],
  },
  {
    id: "transformer-checkpoint-smoke",
    name: "Transformer Checkpoint Smoke Test",
    domain: "transformer",
    type: "evaluation",
    launchModes: ["batch_slurm"],
    templateIds: ["run-checkpoint-smoke"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["logs/checkpoint_smoke-<jobid>.out"],
  },
  {
    id: "transformer-posttraining-placeholder",
    name: "Transformer Post-Training Placeholder",
    domain: "transformer",
    type: "training_placeholder",
    launchModes: ["batch_slurm"],
    templateIds: ["run-posttraining-placeholder"],
    frontendPage: "/transformer",
    relatedNotebook: "posttrain_eval.ipynb",
    artifacts: ["artifacts/training_runs/posttrain_placeholder_<jobid>.json"],
  },
  {
    id: "transformer-training-placeholder",
    name: "Transformer Training Placeholder",
    domain: "transformer",
    type: "training_placeholder",
    launchModes: ["batch_slurm"],
    templateIds: ["run-training-placeholder"],
    frontendPage: "/transformer",
    relatedNotebook: "transformer.ipynb",
    artifacts: ["artifacts/training_runs/training_placeholder_<jobid>.json"],
  },
  {
    id: "start-physics-server",
    name: "Physics Control Service",
    domain: "physics_ai",
    type: "runtime",
    launchModes: ["persistent_service", "managed_worker", "batch_slurm"],
    templateIds: ["start-physics-worker"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/runtime/physics_runtime_state.json"],
    workerAction: "serve-physics-ai",
    notes: "Persistent bounded control service for approved physics experiment runs.",
  },
  {
    id: "run-turbulence-baseline",
    name: "Turbulence Baseline Forecaster",
    domain: "physics_ai",
    type: "experiment",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-turbulence-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: "turbulence.ipynb",
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "run-turbulence-baseline",
  },
  {
    id: "run-turbulence-hybrid",
    name: "Turbulence Physical-AI Hybrid",
    domain: "physics_ai",
    type: "experiment",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-turbulence-hybrid"],
    frontendPage: "/physics-ai",
    relatedNotebook: "turbulence.ipynb",
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "run-turbulence-hybrid",
  },
  {
    id: "run-mhd-baseline",
    name: "MHD Baseline Forecaster",
    domain: "physics_ai",
    type: "experiment",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-mhd-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: "MHD_64.ipynb",
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "run-mhd-baseline",
  },
  {
    id: "run-mhd-hybrid",
    name: "MHD Physical-AI Hybrid",
    domain: "physics_ai",
    type: "experiment",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-mhd-hybrid"],
    frontendPage: "/physics-ai",
    relatedNotebook: "MHD_64.ipynb",
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "run-mhd-hybrid",
  },
  {
    id: "run-mhd-64-fno",
    name: "MHD FNO Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-fno-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "import-MHD_64-fno",
  },
  {
    id: "run-mhd-64-tfno",
    name: "MHD TFNO Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-tfno-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "import-MHD_64-tfno",
  },
  {
    id: "run-mhd-64-unet",
    name: "MHD U-Net Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-unet-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "import-MHD_64-unet",
  },
  {
    id: "run-mhd-64-cnext_unet",
    name: "MHD ConvNext U-Net Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-unet-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/mhd/"],
    workerAction: "import-MHD_64-cnext_unet",
  },
  {
    id: "run-turbulence-gravity-cooling-fno",
    name: "Turbulence FNO Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-fno-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "import-turbulence_gravity_cooling-fno",
  },
  {
    id: "run-turbulence-gravity-cooling-tfno",
    name: "Turbulence TFNO Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-tfno-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "import-turbulence_gravity_cooling-tfno",
  },
  {
    id: "run-turbulence-gravity-cooling-unet",
    name: "Turbulence U-Net Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-unet-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "import-turbulence_gravity_cooling-unet",
  },
  {
    id: "run-turbulence-gravity-cooling-cnext_unet",
    name: "Turbulence ConvNext U-Net Published Baseline",
    domain: "physics_ai",
    type: "benchmark_reference",
    launchModes: ["managed_worker", "batch_slurm"],
    templateIds: ["run-well-unet-baseline"],
    frontendPage: "/physics-ai",
    relatedNotebook: null,
    artifacts: ["artifacts/physics_ai/turbulence/"],
    workerAction: "import-turbulence_gravity_cooling-cnext_unet",
  },
];

export function listExperiments() {
  return experiments.map((experiment) => ({ ...experiment }));
}

export function getExperimentDefinition(experimentId: string | null | undefined) {
  if (!experimentId) return null;
  return experiments.find((experiment) => experiment.id === experimentId) ?? null;
}

export function getExperimentForTemplate(templateId: string | null | undefined) {
  if (!templateId) return null;
  return experiments.find((experiment) => experiment.templateIds.includes(templateId)) ?? null;
}
