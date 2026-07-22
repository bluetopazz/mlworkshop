import fs from "node:fs";
import path from "node:path";

import { getModelArtifactSummary } from "@/lib/modelArtifacts";
import { getModelLineage } from "@/lib/modelLineage";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts_transformer"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();

export type RegistryEntry = {
  id: string;
  label: string;
  stage: string;
  checkpointPath: string | null;
  tokenizerPath: string | null;
  configPath: string | null;
  step: number | null;
  evalStatus: string;
  serverCompatible: boolean;
  notes: string[];
  metrics: {
    generationTraces: number;
    nextTokenTraces: number;
    clozeRuns: number;
    sentenceSuites: number;
  };
  status: "available" | "planned";
  parentId?: string | null;
  dataset?: string | null;
  hyperparameters?: string[];
  evalScore?: string | null;
};

function traceCount(kind: string) {
  const dir = path.join(repoRoot, "artifacts", "eval_runs", kind);
  return fs.existsSync(dir) ? fs.readdirSync(dir).filter((name) => name.endsWith(".json")).length : 0;
}

export function getModelRegistry() {
  const summary = getModelArtifactSummary();
  const artifact = summary.artifacts[0];
  const lineage = getModelLineage();
  const lineageNode = lineage.nodes.find((node) => node.id === (artifact?.id ?? "small_frontier_dense/base_pretrain/checkpoint_latest"));
  const base: RegistryEntry = {
    id: artifact?.id ?? "small_frontier_dense/base_pretrain/checkpoint_latest",
    label: "Base Model",
    stage: artifact?.stage ?? "base_pretrain",
    checkpointPath: artifact?.path ?? null,
    tokenizerPath: artifact?.tokenizerModelPath ?? null,
    configPath: artifact?.configBundlePath ?? null,
    step: artifact?.step ?? null,
    evalStatus: artifact?.evalStatus ?? "unknown",
    serverCompatible: Boolean(artifact?.exists && artifact?.tokenizerStatus === "present"),
    notes: [
      "Live GPU server verified against this checkpoint.",
      "Primary comparison anchor for future post-training variants.",
    ],
    metrics: {
      generationTraces: traceCount("generation"),
      nextTokenTraces: traceCount("next_token"),
      clozeRuns: traceCount("cloze"),
      sentenceSuites: traceCount("sentence_suite"),
    },
    status: "available",
    parentId: lineageNode?.parentId ?? null,
    dataset: lineageNode?.dataset ?? null,
    hyperparameters: lineageNode?.hyperparameters ?? [],
    evalScore: lineageNode?.evalScore ?? null,
  };

  const plannedIds = new Set([base.id]);
  const plannedFromLineage = lineage.nodes
    .filter((node) => node.id !== base.id)
    .map((node) => {
      plannedIds.add(node.id);
      return {
        id: node.id,
        label: node.label,
        stage: node.stage,
        checkpointPath: node.checkpointPath,
        tokenizerPath: base.tokenizerPath,
        configPath: base.configPath,
        step: node.step,
        evalStatus: node.evalScore ?? "not_registered",
        serverCompatible: false,
        notes: node.notes,
        metrics: {
          generationTraces: 0,
          nextTokenTraces: 0,
          clozeRuns: 0,
          sentenceSuites: 0,
        },
        status: node.status === "active" ? "available" as const : "planned" as const,
        parentId: node.parentId,
        dataset: node.dataset,
        hyperparameters: node.hyperparameters,
        evalScore: node.evalScore,
      };
    });

  const planned = [
    ["future_reward_model", "Reward Model", "reward_model"],
    ["future_experiment_checkpoint", "Experiment Checkpoint", "experiment"],
  ]
    .filter(([id]) => !plannedIds.has(id))
    .map(([id, label, stage]) => ({
      id,
      label,
      stage,
      checkpointPath: null,
      tokenizerPath: base.tokenizerPath,
      configPath: base.configPath,
      step: null,
      evalStatus: "not_registered",
      serverCompatible: false,
      notes: ["Registry slot reserved for future import.", "No checkpoint registered yet."],
      metrics: {
        generationTraces: 0,
        nextTokenTraces: 0,
        clozeRuns: 0,
        sentenceSuites: 0,
      },
      status: "planned" as const,
      parentId: base.id,
      dataset: null,
      hyperparameters: [],
      evalScore: null,
    }));

  return {
    generatedAt: new Date().toISOString(),
    activeModelId: base.id,
    entries: [base, ...plannedFromLineage, ...planned],
    lineage,
  };
}
