import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "scripts", "serve_model_eval.py"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const runtimeDir = path.join(repoRoot, "artifacts", "runtime");
const runtimeStatePath = path.join(runtimeDir, "runtime_state.json");
const serverUrlPath = path.join(runtimeDir, "server_url.txt");

export type LiveRuntimeState = {
  job_id?: string | number | null;
  node?: string | null;
  port?: number | null;
  url?: string | null;
  status?: string | null;
  checkpoint_step?: number | null;
  started_at?: string | null;
  gpu?: string | null;
  device?: string | null;
  health?: string | null;
  uptime_seconds?: number | null;
  gpu_memory_used?: number | null;
  gpu_memory_total?: number | null;
  gpu_memory_free?: number | null;
  gpu_utilization?: number | null;
  gpu_stats_source?: string | null;
  queue_depth?: number | null;
  latest_error?: string | null;
};

function readRuntimeState(): LiveRuntimeState | null {
  if (!fs.existsSync(runtimeStatePath)) return null;
  try {
    const payload = JSON.parse(fs.readFileSync(runtimeStatePath, "utf8"));
    return payload && typeof payload === "object" ? payload as LiveRuntimeState : null;
  } catch {
    return null;
  }
}

function readServerUrl(): string | null {
  if (!fs.existsSync(serverUrlPath)) return null;
  const value = fs.readFileSync(serverUrlPath, "utf8").trim();
  return value || null;
}

function runtimeUrl(state: LiveRuntimeState | null) {
  return (typeof state?.url === "string" && state.url) || readServerUrl();
}

async function fetchJson(url: string, init?: RequestInit, timeoutMs = 3000) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...init, signal: controller.signal, cache: "no-store" });
    const payload = await response.json().catch(() => null);
    return { ok: response.ok, status: response.status, payload };
  } finally {
    clearTimeout(timeout);
  }
}

export async function getLiveRuntimeInfo() {
  const state = readRuntimeState();
  const url = runtimeUrl(state);
  if (!state || !url) {
    return { state, url: null, health: null, reachable: false };
  }
  try {
    const health = await fetchJson(`${url}/health`, undefined, 3000);
    return {
      state,
      url,
      health: health.payload && typeof health.payload === "object" ? health.payload as Record<string, unknown> : null,
      reachable: health.ok,
    };
  } catch {
    return { state, url, health: null, reachable: false };
  }
}

export async function getLiveRuntimeStatus() {
  const info = await getLiveRuntimeInfo();
  if (!info.reachable || !info.url) return null;
  try {
    const status = await fetchJson(`${info.url}/status`, undefined, 3000);
    return status.ok && status.payload && typeof status.payload === "object" ? status.payload as Record<string, unknown> : null;
  } catch {
    return null;
  }
}

export async function callLiveRuntime(pathname: string, payload: Record<string, unknown> = {}) {
  const info = await getLiveRuntimeInfo();
  if (!info.reachable || !info.url) {
    return { ok: false, error: "Live runtime is unavailable.", result: null, runtime: info };
  }
  const timeoutMs = pathname === "/generate"
    ? 30000
    : pathname === "/sentence-suite"
      ? 30000
      : pathname === "/cloze"
        ? 15000
        : 10000;
  try {
    const result = await fetchJson(`${info.url}${pathname}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }, timeoutMs);
    return {
      ok: result.ok,
      error: result.ok ? null : String((result.payload as Record<string, unknown> | null)?.error ?? "Live runtime request failed."),
      result: result.payload,
      runtime: info,
    };
  } catch (error) {
    return {
      ok: false,
      error: error instanceof Error ? error.message : "Live runtime request failed.",
      result: null,
      runtime: info,
    };
  }
}

export function runtimeStatePaths() {
  return {
    runtimeStatePath: "artifacts/runtime/runtime_state.json",
    serverUrlPath: "artifacts/runtime/server_url.txt",
    startCommand: "sbatch scripts/start_model_server.slurm",
  };
}
