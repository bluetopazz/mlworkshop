import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const geometryPath = path.join(repoRoot, "artifacts", "model_geometry", "sample_geometry.json");

export type GeometryPoint = {
  token: string;
  tokenId: number;
  x: number;
  y: number;
  z: number;
  position: number;
  probability: number;
  cluster: string;
};

export type GeometryArtifact = {
  schemaVersion: string;
  label: string;
  sourceModel: string;
  exploratory: boolean;
  prompts: Array<{
    id: string;
    label: string;
    layer: number;
    colorByOptions: string[];
    points: GeometryPoint[];
  }>;
};

export function getGeometryArtifact(): GeometryArtifact | null {
  if (!fs.existsSync(geometryPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(geometryPath, "utf8")) as GeometryArtifact;
  } catch {
    return null;
  }
}
