import fs from "node:fs";
import path from "node:path";

import { CANONICAL_REGISTRY_ARTIFACT_PATH } from "@/lib/experimentRegistry";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts")) ? cwd : path.resolve(cwd, "..");
}

export function loadCanonicalStateSpaceRegistry() {
  const repoRoot = resolveRepoRoot();
  const registryPath = path.join(repoRoot, CANONICAL_REGISTRY_ARTIFACT_PATH);
  if (!fs.existsSync(registryPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(registryPath, "utf8")) as Record<string, unknown>;
  } catch {
    return null;
  }
}
