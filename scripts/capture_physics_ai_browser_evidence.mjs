import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import WebSocket from "../frontend/node_modules/next/dist/compiled/ws/index.js";

const repoRoot = "/home/b/bl/bluetopazzz/mlworkshop";
const outDir = path.join(repoRoot, "artifacts", "physics_ai", "browser_evidence");
const chromePath = "/usr/bin/google-chrome";
const debugPort = 9222;

async function sleep(ms) {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function ensureDir() {
  await fs.mkdir(outDir, { recursive: true });
}

async function fetchJson(url, retries = 30) {
  for (let i = 0; i < retries; i += 1) {
    try {
      const response = await fetch(url);
      if (response.ok) return response.json();
    } catch {}
    await sleep(250);
  }
  throw new Error(`Failed to fetch ${url}`);
}

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (typeof message.id === "number" && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(message.error.message));
        else resolve(message.result);
      }
    };
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    this.ws.send(JSON.stringify(payload));
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
    });
  }
}

function jsString(value) {
  return JSON.stringify(value);
}

async function clickButtonText(cdp, sessionId, scopeSelector, text) {
  const expression = `
    (() => {
      const scope = document.querySelector(${jsString(scopeSelector)});
      const normalized = ${jsString(text.toLowerCase())};
      const buttons = scope
        ? Array.from(scope.querySelectorAll('button'))
        : Array.from(document.querySelectorAll('button'));
      const button = buttons.find((node) => {
        const value = node.textContent?.trim().toLowerCase() ?? '';
        return value === normalized || value.includes(normalized);
      });
      if (!button) return { ok: false, buttons: buttons.map((node) => node.textContent?.trim()) };
      button.click();
      return { ok: true };
    })()
  `;
  const result = await cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
  if (!result?.result?.value?.ok) throw new Error(`Could not click button ${text}: ${JSON.stringify(result?.result?.value)}`);
}

async function selectByLabelText(cdp, sessionId, labelText, optionMatcher) {
  const expression = `
    (() => {
      const labels = Array.from(document.querySelectorAll('label.filterControl'));
      const label = labels.find((node) => node.textContent?.includes(${jsString(labelText)}));
      if (!label) return { ok: false, reason: 'label' };
      const select = label.querySelector('select');
      if (!select) return { ok: false, reason: 'select' };
      const options = Array.from(select.options);
      const option = options.find((node) => node.label === ${jsString(optionMatcher)} || node.textContent?.trim() === ${jsString(optionMatcher)} || node.label?.includes(${jsString(optionMatcher)}));
      if (!option) return { ok: false, reason: 'option', options: options.map((node) => node.label) };
      select.value = option.value;
      select.dispatchEvent(new Event('input', { bubbles: true }));
      select.dispatchEvent(new Event('change', { bubbles: true }));
      return { ok: true };
    })()
  `;
  const result = await cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
  if (!result?.result?.value?.ok) {
    throw new Error(`Could not select ${optionMatcher} for ${labelText}: ${JSON.stringify(result?.result?.value)}`);
  }
}

async function selectMatchingRun(cdp, sessionId, needle) {
  const expression = `
    (() => {
      const labels = Array.from(document.querySelectorAll('label.filterControl'));
      const label = labels.find((node) => node.textContent?.includes('Run'));
      if (!label) return { ok: false, reason: 'label' };
      const select = label.querySelector('select');
      if (!select) return { ok: false, reason: 'select' };
      const options = Array.from(select.options);
      const option = options.find((node) => node.label.toLowerCase().includes(${jsString(needle.toLowerCase())}));
      if (!option) return { ok: false, reason: 'option', options: options.map((node) => node.label) };
      select.value = option.value;
      select.dispatchEvent(new Event('input', { bubbles: true }));
      select.dispatchEvent(new Event('change', { bubbles: true }));
      return { ok: true, chosen: option.label };
    })()
  `;
  return cdp.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
}

async function waitForSelector(cdp, sessionId, selector, retries = 30) {
  for (let i = 0; i < retries; i += 1) {
    const result = await cdp.send("Runtime.evaluate", {
      expression: `Boolean(document.querySelector(${jsString(selector)}))`,
      returnByValue: true,
    }, sessionId);
    if (result?.result?.value) return;
    await sleep(300);
  }
  throw new Error(`Selector not found: ${selector}`);
}

async function elementRect(cdp, sessionId, selector) {
  const result = await cdp.send("Runtime.evaluate", {
    expression: `(() => {
      const el = document.querySelector(${jsString(selector)});
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      return { x: rect.x, y: rect.y, width: rect.width, height: rect.height };
    })()`,
    returnByValue: true,
  }, sessionId);
  return result?.result?.value ?? null;
}

async function screenshot(cdp, sessionId, fileName, clip = undefined) {
  const { data } = await cdp.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: true,
    fromSurface: true,
    clip,
  }, sessionId);
  await fs.writeFile(path.join(outDir, fileName), Buffer.from(data, "base64"));
}

async function main() {
  await ensureDir();
  const chrome = spawn(chromePath, [
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    `--remote-debugging-port=${debugPort}`,
    "--window-size=1680,1400",
    "about:blank",
  ], { stdio: "ignore" });

  try {
    const version = await fetchJson(`http://127.0.0.1:${debugPort}/json/version`);
    const ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = reject;
    });
    const cdp = new CdpClient(ws);
    const { targetId } = await cdp.send("Target.createTarget", { url: "http://127.0.0.1:3000/physics-ai" });
    const attached = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    const sessionId = attached.sessionId;

    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 1680,
      height: 2200,
      deviceScaleFactor: 1,
      mobile: false,
    }, sessionId);
    await waitForSelector(cdp, sessionId, ".physicsWorkbench");
    await sleep(2000);

    await clickButtonText(cdp, sessionId, ".physicsWorkbench > .roomTabs", "Architecture");
    await waitForSelector(cdp, sessionId, ".neuralArchitectureSvg");
    await sleep(1200);
    const workbenchRect = await elementRect(cdp, sessionId, ".physicsWorkbench");
    await screenshot(cdp, sessionId, "architecture_tensor_geometry.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".neuralArchitectureToolbar .neuralArchitectureLegend", "Graph DAG");
    await sleep(1000);
    await screenshot(cdp, sessionId, "architecture_graph_dag.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".neuralArchitectureToolbar .neuralArchitectureLegend", "Physics Coupling");
    await sleep(1000);
    await screenshot(cdp, sessionId, "architecture_physics_coupling.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".neuralArchitectureToolbar .neuralArchitectureLegend", "Expanded Blocks");
    await sleep(1000);
    await screenshot(cdp, sessionId, "architecture_expanded_blocks.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".neuralArchitectureToolbar .neuralArchitectureLegend", "Tensor Geometry");
    await sleep(1000);
    await screenshot(cdp, sessionId, "architecture_operator_flow.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await selectByLabelText(cdp, sessionId, "Dataset", "MHD_64");
    await sleep(900);
    await selectByLabelText(cdp, sessionId, "Operator", "CompositeHybridMHDPINN3D");
    await sleep(1400);
    await screenshot(cdp, sessionId, "architecture_operator_flow_mhd.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1220, scale: 1 } : undefined);

    await selectByLabelText(cdp, sessionId, "Dataset", "turbulence_gravity_cooling");
    await sleep(900);
    await selectByLabelText(cdp, sessionId, "Operator", "CompositeHybridPINN3D");
    await sleep(1200);

    await clickButtonText(cdp, sessionId, ".architectureSectionTabs", "Activations");
    await waitForSelector(cdp, sessionId, ".physicsHeatmap");
    await sleep(1200);
    await screenshot(cdp, sessionId, "architecture_activations.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1040, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".architectureSectionTabs", "Latent Geometry");
    await waitForSelector(cdp, sessionId, ".physicsChart");
    await sleep(1200);
    await screenshot(cdp, sessionId, "architecture_latent_geometry.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1280, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".physicsWorkbench > .roomTabs", "Comparison");
    await waitForSelector(cdp, sessionId, ".comparisonGrid .physicsHeatmap");
    await sleep(1200);
    await screenshot(cdp, sessionId, "comparison_turbulence.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1420, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".physicsWorkbench > .roomTabs", "Visualization");
    await waitForSelector(cdp, sessionId, ".flowFieldScene");
    await sleep(1200);
    await screenshot(cdp, sessionId, "visualization_turbulence_flow.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1460, scale: 1 } : undefined);

    await clickButtonText(cdp, sessionId, ".physicsWorkbench > .roomTabs", "Comparison");
    await sleep(1000);
    await selectByLabelText(cdp, sessionId, "Dataset", "MHD_64");
    await sleep(1200);
    await clickButtonText(cdp, sessionId, ".physicsWorkbench > .roomTabs", "Visualization");
    await waitForSelector(cdp, sessionId, ".flowFieldScene");
    await sleep(1200);
    await selectMatchingRun(cdp, sessionId, "mhd");
    await sleep(1200);
    await selectByLabelText(cdp, sessionId, "Field", "magnetic_magnitude");
    await sleep(800);
    await selectByLabelText(cdp, sessionId, "Flow basis", "magnetic");
    await sleep(1200);
    await screenshot(cdp, sessionId, "visualization_mhd_magnetic_flow.png", workbenchRect ? { x: workbenchRect.x, y: workbenchRect.y, width: workbenchRect.width, height: 1460, scale: 1 } : undefined);

    const dom = await cdp.send("Runtime.evaluate", {
      expression: "document.documentElement.outerHTML",
      returnByValue: true,
    }, sessionId);
    await fs.writeFile(path.join(outDir, "physics_ai_dom_snapshot.html"), dom.result.value, "utf8");
    ws.close();
  } finally {
    chrome.kill("SIGKILL");
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
