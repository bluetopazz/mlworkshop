import fs from "node:fs";
import path from "node:path";

export type StreamStatus =
  | "active_remote_training"
  | "notebook_research_stream"
  | "prototype"
  | "needs_review";

export type NotebookSummary = {
  path: string;
  title: string | null;
  headings: string[];
  markdownCellCount: number;
  codeCellCount: number;
  outputsPresent: boolean;
  referencedConfigs: string[];
  warnings: string[];
};

export type ResearchStream = {
  id: string;
  name: string;
  status: StreamStatus;
  coreQuestion: string;
  sourceFiles: string[];
  notebook: NotebookSummary | null;
  configFiles: string[];
  modelFamilies: string[];
  physicsConstraints: string[];
  diagnostics: string[];
  artifacts: string[];
  risks: string[];
  nextActions: string[];
  maturity: string;
};

export type ResearchStreamSummary = {
  generatedAt: string;
  repoRoot: string;
  streams: ResearchStream[];
  warnings: string[];
  safety: {
    metadataOnly: true;
    notebookOutputsIngested: false;
    checkpointDownloadDisabled: true;
    remoteJobControlDisabled: true;
    mode: string;
  };
};

const repoRoot = path.resolve(process.cwd(), "..");

const streamRegistry = [
  {
    id: "transformer_systems",
    name: "Transformer Training",
    status: "active_remote_training" as const,
    coreQuestion:
      "How does a locally built decoder-only transformer behave across tokenization, FSDP training, metrics, and post-run evaluation?",
    sourceFiles: [
      "transformer.ipynb",
      "transformer_experiment_plan.md",
      "transformer_review.md",
      "arcticpenguin.slurm",
      "transformer_lab/",
      "hpc_sync/",
    ],
    notebookPath: "transformer.ipynb",
    configFiles: ["arcticpenguin.slurm"],
    modelFamilies: ["decoder-only transformer", "FSDP distributed training", "post-training scaffold"],
    physicsConstraints: [],
    diagnostics: ["train loss", "validation loss", "gradient norm", "learning rate", "tokens/sec", "memory"],
    artifacts: ["hpc_sync/", "artifacts_transformer/imports/latest_summary.json"],
    risks: [
      "Remote Slurm run is only visible through manually copied artifacts.",
      "Post-run evaluation should wait for checkpoint integrity validation.",
    ],
    nextActions: [
      "Keep manual hpc_sync snapshots fresh while the run continues.",
      "Prepare broad educational, repo science, systems LM, and instruction eval slices.",
    ],
    maturity: "active training observability",
  },
  {
    id: "turbulence_forecasting",
    name: "Turbulence / Scientific Forecasting",
    status: "notebook_research_stream" as const,
    coreQuestion:
      "Can scientific forecasting models preserve interpretable 3D field structure better than generic tensor predictors?",
    sourceFiles: ["turbulence.ipynb", "turbulence_gravity_cooling.yaml"],
    notebookPath: "turbulence.ipynb",
    configFiles: ["turbulence_gravity_cooling.yaml"],
    modelFamilies: ["classical forecaster", "composite hybrid PINN-style forecaster"],
    physicsConstraints: ["named field semantics", "flow-aware penalties", "structure-aware loss terms"],
    diagnostics: ["field-level errors", "visual sample audits", "classical vs hybrid metrics"],
    artifacts: ["notebook-local outputs only; do not ingest outputs by default"],
    risks: [
      "Notebook outputs can be large and remain metadata-only.",
      "Physics penalties are research scaffolds, not a full solver guarantee.",
    ],
    nextActions: [
      "Extract model/loss/evaluation definitions into importable modules after the intelligence surface stabilizes.",
      "Define reusable comparison reports for classical vs hybrid runs.",
    ],
    maturity: "exploratory notebook with strong research identity",
  },
  {
    id: "mhd_hybrid_pinn",
    name: "MHD / Hybrid PINN-Style Modeling",
    status: "notebook_research_stream" as const,
    coreQuestion:
      "How far can hybrid PINN-style regularization improve MHD forecasting without pretending to be a full physical simulator?",
    sourceFiles: ["MHD_64.ipynb", "MHD_64.yaml"],
    notebookPath: "MHD_64.ipynb",
    configFiles: ["MHD_64.yaml"],
    modelFamilies: ["MHD forecaster", "hybrid MHD PINN-style model"],
    physicsConstraints: ["divergence penalty", "induction-like residual", "density/velocity/magnetic field semantics"],
    diagnostics: ["component metrics", "physics residual audit", "hybrid-vs-classical comparison"],
    artifacts: ["notebook-local outputs only; do not ingest outputs by default"],
    risks: [
      "Hybrid constraints are approximate and should be labeled as physics-inspired.",
      "The cockpit should not imply solver-grade validation before deeper numerical checks.",
    ],
    nextActions: [
      "Create a concise MHD model card with variables, constraints, losses, and failure modes.",
      "Add benchmark-ready summary artifacts after notebook evaluation cells are stabilized.",
    ],
    maturity: "physics-aware notebook research stream",
  },
  {
    id: "scientific_modeling_agent",
    name: "Agentic Scientific Modeling",
    status: "prototype" as const,
    coreQuestion:
      "Can a bounded agent route scientific modeling problems among expert families using structure-aware criteria?",
    sourceFiles: ["scienceagentv1.ipynb", "agents.md"],
    notebookPath: "scienceagentv1.ipynb",
    configFiles: [],
    modelFamilies: ["PINN", "FNO", "HNN", "LNN", "critic-guided model selection"],
    physicsConstraints: ["PDE/ODE problem framing", "expert-family inductive biases", "scientific acceptance criteria"],
    diagnostics: ["critic score", "domain-specific metrics", "accept/reject decision traces"],
    artifacts: ["notebook-local prototypes only"],
    risks: [
      "Agentic routing must stay bounded and evidence-based.",
      "Prototype should not be mistaken for autonomous scientific discovery.",
    ],
    nextActions: [
      "Convert expert registry and critic criteria into a small importable module.",
      "Define controlled benchmark problems for model-family routing.",
    ],
    maturity: "notebook-contained prototype",
  },
];

function sourceText(source: unknown) {
  if (Array.isArray(source)) return source.join("");
  return typeof source === "string" ? source : "";
}

function extractHeadings(markdown: string) {
  return markdown
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.startsWith("#"))
    .map((line) => line.replace(/^#+/, "").trim())
    .filter(Boolean)
    .map((line) => line.slice(0, 180));
}

export function summarizeNotebook(filePath: string, root = repoRoot): NotebookSummary {
  const relativePath = path.relative(root, filePath) || path.basename(filePath);
  const summary: NotebookSummary = {
    path: relativePath,
    title: null,
    headings: [],
    markdownCellCount: 0,
    codeCellCount: 0,
    outputsPresent: false,
    referencedConfigs: [],
    warnings: [],
  };

  if (!fs.existsSync(filePath)) {
    summary.warnings.push("Notebook missing.");
    return summary;
  }

  let payload: unknown;
  try {
    payload = JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    summary.warnings.push("Notebook could not be parsed as JSON.");
    return summary;
  }

  const cells = payload && typeof payload === "object" && "cells" in payload ? payload.cells : null;
  if (!Array.isArray(cells)) {
    summary.warnings.push("Notebook has no cells list.");
    return summary;
  }

  const referencedConfigs = new Set<string>();
  for (const cell of cells) {
    if (!cell || typeof cell !== "object") continue;
    const cellObject = cell as Record<string, unknown>;
    const text = sourceText(cellObject.source);
    if (cellObject.cell_type === "markdown") {
      summary.markdownCellCount += 1;
      summary.headings.push(...extractHeadings(text));
    } else if (cellObject.cell_type === "code") {
      summary.codeCellCount += 1;
      if (Array.isArray(cellObject.outputs) && cellObject.outputs.length > 0) {
        summary.outputsPresent = true;
      }
      for (const token of ["MHD_64.yaml", "turbulence_gravity_cooling.yaml", "arcticpenguin.slurm"]) {
        if (text.includes(token)) referencedConfigs.add(token);
      }
    }
  }

  summary.headings = summary.headings.slice(0, 24);
  summary.title = summary.headings[0] ?? path.basename(filePath, ".ipynb");
  summary.referencedConfigs = [...referencedConfigs].sort();
  if (summary.outputsPresent) {
    summary.warnings.push("Notebook outputs detected; output contents were not ingested.");
  }
  return summary;
}

export function getResearchStreamSummary(root = repoRoot): ResearchStreamSummary {
  const warnings: string[] = [];
  const streams = streamRegistry.map((stream): ResearchStream => {
    const notebook = summarizeNotebook(path.join(root, stream.notebookPath), root);
    const configFiles = stream.configFiles.filter((file) => fs.existsSync(path.join(root, file)));
    const missingConfigs = stream.configFiles.filter((file) => !fs.existsSync(path.join(root, file)));
    warnings.push(...notebook.warnings.map((warning) => `${stream.id}: ${warning}`));
    if (missingConfigs.length > 0) {
      warnings.push(`${stream.id}: missing config file(s): ${missingConfigs.join(", ")}`);
    }
    return {
      id: stream.id,
      name: stream.name,
      status: stream.status,
      coreQuestion: stream.coreQuestion,
      sourceFiles: stream.sourceFiles,
      notebook,
      configFiles,
      modelFamilies: stream.modelFamilies,
      physicsConstraints: stream.physicsConstraints,
      diagnostics: stream.diagnostics,
      artifacts: stream.artifacts,
      risks: stream.risks,
      nextActions: stream.nextActions,
      maturity: stream.maturity,
    };
  });

  return {
    generatedAt: new Date().toISOString(),
    repoRoot: root,
    streams,
    warnings,
    safety: {
      metadataOnly: true,
      notebookOutputsIngested: false,
      checkpointDownloadDisabled: true,
      remoteJobControlDisabled: true,
      mode: "repo-local research metadata and manually synced run artifacts only",
    },
  };
}
