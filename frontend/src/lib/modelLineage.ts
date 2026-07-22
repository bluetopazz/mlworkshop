import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const lineagePath = path.join(repoRoot, "artifacts", "model_registry", "model_lineage.json");

export type ModelLineageNode = {
  id: string;
  label: string;
  stage: string;
  checkpointPath: string | null;
  step: number | null;
  status: "active" | "planned" | "archived";
  dataset: string | null;
  hyperparameters: string[];
  evalScore: string | null;
  notes: string[];
  parentId: string | null;
  traceLinks: string[];
};

export type ModelLineageArtifact = {
  generatedAt: string;
  activeModelId: string;
  nodes: ModelLineageNode[];
};

function defaultLineage(): ModelLineageArtifact {
  return {
    generatedAt: new Date().toISOString(),
    activeModelId: "small_frontier_dense/base_pretrain/checkpoint_latest",
    nodes: [],
  };
}

export function getModelLineage() {
  if (!fs.existsSync(lineagePath)) return defaultLineage();
  try {
    const payload = JSON.parse(fs.readFileSync(lineagePath, "utf8")) as Partial<ModelLineageArtifact>;
    return {
      generatedAt: typeof payload.generatedAt === "string" ? payload.generatedAt : new Date().toISOString(),
      activeModelId: typeof payload.activeModelId === "string" ? payload.activeModelId : "small_frontier_dense/base_pretrain/checkpoint_latest",
      nodes: Array.isArray(payload.nodes) ? payload.nodes as ModelLineageNode[] : [],
    };
  } catch {
    return defaultLineage();
  }
}
