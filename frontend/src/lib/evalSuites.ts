import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const suitesPath = path.join(repoRoot, "artifacts", "eval_suites", "suite_definitions.json");

export type EvalSuiteDefinition = {
  id: string;
  label: string;
  category: string;
  prompts: Array<{ prompt: string; expected?: string; tags?: string[] }>;
  scoring: string;
};

export type EvalSuiteRunArtifact = {
  id: string;
  suite_id: string;
  label: string;
  model_id: string;
  source: string;
  timestamp: string;
  accuracy: number | null;
  top_5_accuracy: number | null;
  avg_confidence: number | null;
  failures: number | null;
  trace_path: string;
};

function readSuites(): EvalSuiteDefinition[] {
  if (!fs.existsSync(suitesPath)) return [];
  try {
    const payload = JSON.parse(fs.readFileSync(suitesPath, "utf8"));
    return Array.isArray(payload?.suites) ? payload.suites as EvalSuiteDefinition[] : [];
  } catch {
    return [];
  }
}

function traceCounts() {
  const root = path.join(repoRoot, "artifacts", "eval_runs");
  const count = (name: string) => {
    const dir = path.join(root, name);
    return fs.existsSync(dir) ? fs.readdirSync(dir).filter((file) => file.endsWith(".json")).length : 0;
  };
  return {
    generation: count("generation"),
    nextToken: count("next_token"),
    cloze: count("cloze"),
    sentenceSuite: count("sentence_suite"),
  };
}

function readSuiteRuns() {
  const runsDir = path.join(repoRoot, "artifacts", "eval_runs", "suites");
  if (!fs.existsSync(runsDir)) return [];
  return fs.readdirSync(runsDir)
    .filter((file) => file.endsWith(".json"))
    .sort()
    .reverse()
    .map((file) => {
      try {
        const payload = JSON.parse(fs.readFileSync(path.join(runsDir, file), "utf8")) as EvalSuiteRunArtifact;
        return payload;
      } catch {
        return null;
      }
    })
    .filter((item): item is EvalSuiteRunArtifact => Boolean(item));
}

export function getEvalSuiteSummary() {
  const suites = readSuites();
  const traces = traceCounts();
  const suiteRuns = readSuiteRuns();
  return {
    generatedAt: new Date().toISOString(),
    suites,
    traceCounts: traces,
    categories: [...new Set(suites.map((suite) => suite.category))],
    suiteRuns,
  };
}
