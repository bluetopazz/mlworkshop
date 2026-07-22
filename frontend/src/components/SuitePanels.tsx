import type { HpcSyncSummary, RunImport, TrainingMetricRow } from "@/lib/hpcSync";
import type { SmokeEvalSnapshot } from "@/lib/evalArtifacts";
import type { HpcSessionSummary } from "@/lib/hpcSessions";
import type { HpcRecommendation } from "@/lib/hpcRecommendations";
import type { PhysicsRunManifest } from "@/lib/physicsAi";
import type { ResearchStream, ResearchStreamSummary } from "@/lib/researchStreams";
import type { ServerIntelligenceSummary } from "@/lib/serverIntelligence";
import { SectionHeader, StatusBadge } from "@/components/WorkbenchPrimitives";

export function formatNumber(value: number | null | undefined, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
}

export function formatDate(value: string | null | undefined) {
  if (!value) return "Not synced";
  return new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

export function formatBytes(value: number | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  return `${(value / 1024 ** 2).toFixed(1)} MiB`;
}

export function metricNumber(row: TrainingMetricRow, key: string) {
  const value = row[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function Sparkline({ rows, field }: { rows: TrainingMetricRow[]; field: string }) {
  const points = rows
    .map((row) => ({ x: metricNumber(row, "step"), y: metricNumber(row, field) }))
    .filter((point): point is { x: number; y: number } => point.x !== null && point.y !== null)
    .slice(-160);

  if (points.length < 2) {
    return <div className="emptyChart">Waiting for at least two metric rows.</div>;
  }

  const minX = Math.min(...points.map((point) => point.x));
  const maxX = Math.max(...points.map((point) => point.x));
  const minY = Math.min(...points.map((point) => point.y));
  const maxY = Math.max(...points.map((point) => point.y));
  const width = 520;
  const height = 160;
  const pad = 18;

  const pathData = points
    .map((point) => {
      const x = pad + ((point.x - minX) / Math.max(maxX - minX, 1)) * (width - pad * 2);
      const y = height - pad - ((point.y - minY) / Math.max(maxY - minY, 1)) * (height - pad * 2);
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");

  return (
    <svg className="sparkline" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${field} trend`}>
      <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} />
      <line x1={pad} y1={pad} x2={pad} y2={height - pad} />
      <polyline points={pathData} />
      <text x={pad} y={height - 4}>step {formatNumber(minX, 0)}</text>
      <text x={width - pad - 88} y={height - 4}>step {formatNumber(maxX, 0)}</text>
      <text x={pad + 4} y={pad + 12}>{formatNumber(maxY)}</text>
      <text x={pad + 4} y={height - pad - 6}>{formatNumber(minY)}</text>
    </svg>
  );
}

export function HealthBadge({ health }: { health: RunImport["health"] }) {
  return <StatusBadge className={`health-${health}`}>{health.replace("-", " ")}</StatusBadge>;
}

export function StreamStatusBadge({ status }: { status: ResearchStream["status"] }) {
  return <StatusBadge className={`stream-${status}`}>{status.replaceAll("_", " ")}</StatusBadge>;
}

export function PanelHeader({
  eyebrow,
  title,
  subtitle,
  status,
}: {
  eyebrow: string;
  title: string;
  subtitle: string;
  status?: string;
}) {
  return <SectionHeader eyebrow={eyebrow} title={title} subtitle={subtitle} status={status} />;
}

export function MiniList({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="miniList">
      <p className="micro">{title}</p>
      {items.length === 0 ? (
        <p className="mutedLine">None declared for this stream.</p>
      ) : (
        <ul>
          {items.slice(0, 5).map((item) => <li key={item}>{item}</li>)}
        </ul>
      )}
    </div>
  );
}

export function StreamMap({ summary }: { summary: ResearchStreamSummary }) {
  return (
    <section className="panel" id="streams">
      <PanelHeader
        eyebrow="RESEARCH STREAM MAP"
        title="Four-Stream Intelligence Surface"
        subtitle="Repo-derived stream cards linking transformer training, scientific ML, and agentic modeling surfaces."
        status="STREAM INDEX"
      />
      <div className="streamGrid">
        {summary.streams.map((stream) => (
          <article key={stream.id}>
            <div className="cardTop">
              <p className="micro">{stream.maturity}</p>
              <StreamStatusBadge status={stream.status} />
            </div>
            <h3>{stream.name}</h3>
            <p>{stream.coreQuestion}</p>
            <dl className="compactDetails">
              <div><dt>Notebook</dt><dd>{stream.notebook?.path ?? "Unavailable"}</dd></div>
              <div><dt>Diagnostics</dt><dd>{stream.diagnostics.length}</dd></div>
              <div><dt>Models</dt><dd>{stream.modelFamilies.length}</dd></div>
            </dl>
          </article>
        ))}
      </div>
    </section>
  );
}

export function RunLedger({ summary, snapshot }: { summary: HpcSyncSummary; snapshot: SmokeEvalSnapshot | null }) {
  return (
    <section className="panel" id="ledger">
      <PanelHeader
        eyebrow="RUN IMPORT LEDGER"
        title="Manual HPC Sync History"
        subtitle="Each row is a local snapshot copied from the remote Slurm environment. This is not live telemetry."
        status="READ ONLY"
      />
      {summary.imports.length === 0 ? (
        <div className="emptyState">
          <h3>No imported runs yet.</h3>
          <p>Expected sync root: <code>{summary.syncRoot}</code></p>
          <p>Copy `arcticpenguin-&lt;jobid&gt;.out` and `metrics.jsonl` into `hpc_sync/&lt;snapshot-name&gt;/` to populate the training observatory.</p>
          {snapshot ? <p className="warningText">Latest fallback smoke artifact: {typeof snapshot.job?.job_id === "string" || typeof snapshot.job?.job_id === "number" ? String(snapshot.job.job_id) : "unknown"}.</p> : null}
        </div>
      ) : (
        <div className="ledgerGrid">
          {summary.imports.map((item) => (
            <article className="ledgerCard" key={item.id}>
              <div className="cardTop">
                <div>
                  <p className="micro">Snapshot</p>
                  <h3>{item.id}</h3>
                </div>
                <HealthBadge health={item.health} />
              </div>
              <dl>
                <div><dt>Latest Step</dt><dd>{formatNumber(item.metrics?.latestStep, 0)}</dd></div>
                <div><dt>Job</dt><dd>{item.log?.jobId ?? "Not detected"}</dd></div>
                <div><dt>Last Synced</dt><dd>{formatDate(item.sourceMtime)}</dd></div>
              </dl>
              {item.warnings.length > 0 ? <p className="warningText">{item.warnings[0]}</p> : null}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

export function HpcSessionPanel({ summary, compact = false }: { summary: HpcSessionSummary; compact?: boolean }) {
  const sessions = compact ? summary.sessions.slice(0, 2) : summary.sessions;
  return (
    <section className="panel" id="hpc-sessions">
      <PanelHeader
        eyebrow={compact ? "ACTIVE SESSION LINKAGE" : "HPC SESSION REGISTRY"}
        title={compact ? "Current Session and Worker Context" : "Session Registry and Worker Truth"}
        subtitle={compact
          ? "Control host, Slurm allocations, and the live worker are surfaced from one canonical session summary."
          : "Distinguish the login host from active Slurm allocations and managed workers. Runtime state is marked stale when the file no longer reflects reachable or active compute."}
        status={`${summary.sessions.length} SESSION${summary.sessions.length === 1 ? "" : "S"}`}
      />
      <div className={compact ? "twoColumn" : "ledgerGrid"}>
        <article className="modelCard">
          <p className="micro">Control plane</p>
          <dl className="detailList">
            <div><dt>Host</dt><dd>{summary.controlHost.hostname ?? "Unknown"}</dd></div>
            <div><dt>Role</dt><dd>{summary.controlHost.nodeRole}</dd></div>
            <div><dt>Generated</dt><dd>{formatDate(summary.generatedAt)}</dd></div>
          </dl>
        </article>
        <article className="modelCard">
          <p className="micro">Session summary</p>
          {sessions.length === 0 ? <div className="emptyChart">No active or persisted Slurm-backed sessions detected.</div> : (
            <div className="evalResultList">
              {sessions.map((session) => (
                <div key={session.id} className="sessionCard">
                  <p className="mutedLine"><strong>{session.title}</strong> · {session.statusLabel}</p>
                  <p className="mutedLine">{session.scope.replaceAll("_", " ")} · {session.launchMode.replaceAll("_", " ")}</p>
                  <p className="mutedLine">Job {session.jobId ?? "unknown"} · Node {session.node ?? "pending"} · {session.workerReachable ? "reachable" : "not reachable"}</p>
                  {session.experimentName ? <p className="mutedLine">Experiment: {session.experimentName}</p> : null}
                  {session.staleReason ? <p className="warningText">{session.staleReason}</p> : null}
                </div>
              ))}
            </div>
          )}
        </article>
      </div>
      {!compact && summary.warnings.length > 0 ? (
        <article className="modelCard">
          <p className="micro">Session warnings</p>
          {summary.warnings.map((warning) => <p className="warningText" key={warning}>{warning}</p>)}
        </article>
      ) : null}
    </section>
  );
}

export function SessionLinkagePanel({ summary }: { summary: HpcSessionSummary }) {
  const active = summary.sessions.find((session) => session.id === summary.activeSessionId) ?? summary.sessions[0] ?? null;
  return (
    <section className="panel" id="session-linkage">
      <PanelHeader
        eyebrow="SESSION / JOB LINKAGE"
        title="Transformer Runtime Provenance"
        subtitle="The transformer room now points at a canonical session object instead of reading raw runtime files independently."
        status={active?.statusLabel ?? "NO SESSION"}
      />
      {active ? (
        <div className="threeColumn">
          <article className="modelCard">
            <p className="micro">Session identity</p>
            <p className="mutedLine">{active.title}</p>
            <p className="mutedLine">Session {active.id}</p>
            <p className="mutedLine">Experiment {active.experimentName ?? "Unmapped"}</p>
          </article>
          <article className="modelCard">
            <p className="micro">Compute linkage</p>
            <p className="mutedLine">Job {active.jobId ?? "Unknown"}</p>
            <p className="mutedLine">Node {active.node ?? "Pending"}</p>
            <p className="mutedLine">Worker {active.workerUrl ?? "Not exposed"}</p>
          </article>
          <article className="modelCard">
            <p className="micro">Truth source</p>
            <p className="mutedLine">{active.workerReachable ? "Worker reachable from control host" : "Worker not reachable from control host"}</p>
            <p className="mutedLine">{active.runtimeStateFresh ? "runtime_state.json is fresh" : "runtime_state.json is stale"}</p>
            {active.staleReason ? <p className="warningText">{active.staleReason}</p> : null}
          </article>
        </div>
      ) : (
        <div className="emptyChart">No transformer-linked session is available yet. Launch the model server from the HPC page to create a worker-backed session.</div>
      )}
    </section>
  );
}

export function PhysicsRuntimePanel({
  runtime,
  runs,
}: {
  runtime: Record<string, unknown>;
  runs: PhysicsRunManifest[];
}) {
  return (
    <section className="panel" id="physics-runtime">
      <PanelHeader
        eyebrow="PHYSICS RUNTIME"
        title="Physics Control Service and Run Provenance"
        subtitle="Truthful runtime state for the bounded Physics-AI workbench. Node-local module runs and published Well baselines are surfaced as explicit provenance records."
        status={String(runtime.status ?? "offline").toUpperCase()}
      />
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Service state</p>
          <p className="mutedLine">Status: {String(runtime.status ?? "offline")}</p>
          <p className="mutedLine">Node: {String(runtime.node ?? "segfault")}</p>
          <p className="mutedLine">URL: {String(runtime.url ?? "http://127.0.0.1:8031")}</p>
        </article>
        <article className="modelCard">
          <p className="micro">Recent physics runs</p>
          {runs.length === 0 ? <div className="emptyChart">No physics runs have been executed or registered yet.</div> : (
            <div className="evalResultList">
              {runs.slice(0, 8).map((run) => (
                <p className="mutedLine" key={run.run_id}>
                  {run.dataset_id} · {run.experiment_id} · {run.source_type.replaceAll("_", " ")}
                </p>
              ))}
            </div>
          )}
        </article>
      </div>
    </section>
  );
}

export function Observatory({ summary, snapshot }: { summary: HpcSyncSummary; snapshot: SmokeEvalSnapshot | null }) {
  const latest = summary.latestImport;
  const metrics = latest?.metrics;
  const rows = latest?.metrics?.rows ?? [];
  return (
    <section className="panel" id="observatory">
      <PanelHeader
        eyebrow="TRAINING OBSERVATORY"
        title="Training Telemetry and Stability"
        subtitle="Loss, throughput, memory, and learning-rate views from the latest synced training metrics."
        status="SNAPSHOT BASED"
      />
      <div className="metricGrid">
        <div className="metricTile"><span>Latest step</span><strong>{formatNumber(metrics?.latestStep ?? (typeof snapshot?.model?.checkpoint_step === "number" ? snapshot.model.checkpoint_step : null), 0)}</strong></div>
        <div className="metricTile"><span>Train loss</span><strong>{formatNumber(metrics?.latestTrainLoss)}</strong></div>
        <div className="metricTile"><span>Val loss</span><strong>{formatNumber(metrics?.latestValLoss)}</strong></div>
        <div className="metricTile"><span>Grad norm</span><strong>{formatNumber(metrics?.latestGradNorm)}</strong></div>
        <div className="metricTile"><span>Tokens / sec</span><strong>{formatNumber(metrics?.latestTokensPerSec)}</strong></div>
        <div className="metricTile"><span>Memory GiB</span><strong>{formatNumber(metrics?.latestMemoryGib)}</strong></div>
      </div>
      {rows.length === 0 ? (
        <div className="emptyState">
          <h3>No copied training metrics yet.</h3>
          <p>Sync `metrics.jsonl` into `hpc_sync/` to populate the training observatory.</p>
        </div>
      ) : (
        <>
          <div className="chartGrid">
            <article><h3>Train Loss</h3><Sparkline rows={rows} field="train_loss" /></article>
            <article><h3>Gradient Norm</h3><Sparkline rows={rows} field="grad_norm" /></article>
            <article><h3>Throughput</h3><Sparkline rows={rows} field="tokens_per_sec" /></article>
            <article><h3>Learning Rate</h3><Sparkline rows={rows} field="lr" /></article>
          </div>
          <div className="alertBlock">
            <h3>Instability Alerts</h3>
            <p>{(metrics && metrics.latestValLoss !== null && metrics.latestTrainLoss !== null && metrics.latestValLoss > metrics.latestTrainLoss * 1.25)
              ? "Validation loss is materially above train loss; inspect generalization gap."
              : "No immediate loss-gap alert from the latest synced metrics row."}</p>
          </div>
        </>
      )}
    </section>
  );
}

export function SlurmReader({ latest, smokeLog }: { latest: RunImport | null; smokeLog: { path: string; lineCount: number; lastLines: string[] } | null }) {
  const log = latest?.log;
  const lines = log?.lastLines.length ? log.lastLines : smokeLog?.lastLines.length ? smokeLog.lastLines : ["No copied training .out log is available under hpc_sync yet."];
  return (
    <section className="panel" id="slurm">
      <PanelHeader
        eyebrow="SLURM LOG READER"
        title="Job Logs and Remote Evidence"
        subtitle="Metadata and tail lines extracted from copied `.out` logs and local smoke/runtime logs."
        status="LOG SURFACE"
      />
      <div className="twoColumn">
        <dl className="detailList">
          <div><dt>Job ID</dt><dd>{log?.jobId ?? "Not detected"}</dd></div>
          <div><dt>Host</dt><dd>{log?.host ?? "Not detected"}</dd></div>
          <div><dt>Start</dt><dd>{log?.start ?? "Not detected"}</dd></div>
          <div><dt>End</dt><dd>{log?.end ?? "Not detected"}</dd></div>
          <div><dt>CUDA</dt><dd>{log?.cudaVisibleDevices ?? "Not detected"}</dd></div>
        </dl>
        <div className="logBox">
          {lines.map((line, index) => <code key={`${line}-${index}`}>{line}</code>)}
        </div>
      </div>
    </section>
  );
}

export function PhysicsAiObservatory({ streams }: { streams: ResearchStream[] }) {
  const physicsStreams = streams.filter((stream) => ["turbulence_forecasting", "mhd_hybrid_pinn"].includes(stream.id));
  return (
    <section className="panel" id="physics-ai">
      <PanelHeader eyebrow="PHYSICS-AI OBSERVATORY" title="Scientific ML Streams" subtitle="Turbulence, MHD, and hybrid model research surfaces." status="RESEARCH LAB" />
      <div className="observatoryGrid">
        {physicsStreams.map((stream) => (
          <article className="researchCard" key={stream.id}>
            <div className="cardTop">
              <div><p className="micro">{stream.notebook?.title ?? stream.notebook?.path ?? "Notebook"}</p><h3>{stream.name}</h3></div>
              <StreamStatusBadge status={stream.status} />
            </div>
            <p>{stream.coreQuestion}</p>
            <div className="threeMiniColumns">
              <MiniList title="Physics constraints" items={stream.physicsConstraints} />
              <MiniList title="Diagnostics" items={stream.diagnostics} />
              <MiniList title="Risks" items={stream.risks} />
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

export function HybridModelPanel({ stream }: { stream: ResearchStream | undefined }) {
  return (
    <section className="panel" id="hybrid">
      <PanelHeader eyebrow="PINN / HYBRID MODEL PANEL" title="Physics-Inspired Modeling Surface" subtitle="Hybrid PINN-style research with honest boundaries around solver validity." status="APPROXIMATE CONSTRAINTS" />
      {stream ? (
        <div className="hybridLayout">
          <article className="researchCard emphasisCard">
            <p className="micro">Core research question</p>
            <h3>{stream.name}</h3>
            <p>{stream.coreQuestion}</p>
            <p className="warningText">Boundary: {stream.risks[1]}</p>
          </article>
          <MiniList title="Model families" items={stream.modelFamilies} />
          <MiniList title="Physics constraints" items={stream.physicsConstraints} />
          <MiniList title="Next actions" items={stream.nextActions} />
        </div>
      ) : <div className="emptyState"><h3>MHD stream unavailable.</h3></div>}
    </section>
  );
}

export function ScientificAgentPanel({ stream }: { stream: ResearchStream | undefined }) {
  return (
    <section className="panel" id="agentic">
      <PanelHeader eyebrow="SCIENTIFIC AGENT PANEL" title="Bounded Model-Family Routing" subtitle="Controlled scientific modeling prototype, not autonomous discovery." status="PROTOTYPE" />
      {stream ? (
        <div className="agentPanelGrid">
          <article className="researchCard">
            <p className="micro">Question</p>
            <h3>{stream.name}</h3>
            <p>{stream.coreQuestion}</p>
          </article>
          <MiniList title="Expert families" items={stream.modelFamilies} />
          <MiniList title="Acceptance signals" items={stream.diagnostics} />
          <MiniList title="Open gaps" items={stream.risks.concat(stream.nextActions)} />
        </div>
      ) : <div className="emptyState"><h3>Scientific agent stream unavailable.</h3></div>}
    </section>
  );
}

export function ServerIntelligencePanel({ intel }: { intel: ServerIntelligenceSummary }) {
  return (
    <section className="panel" id="server-intelligence">
      <PanelHeader eyebrow="SERVER INTELLIGENCE" title="GPU Runtime and Cluster State" subtitle="Live runtime, queue state, and GPU/server context for ML Workshop." status={intel.modelServer.health?.toUpperCase() ?? "UNKNOWN"} />
      <div className="metricGrid">
        <div className="metricTile"><span>Current node</span><strong>{intel.currentNode ?? "Unavailable"}</strong></div>
        <div className="metricTile"><span>Partition</span><strong>{intel.currentPartition ?? "Unavailable"}</strong></div>
        <div className="metricTile"><span>Model server job</span><strong>{intel.modelServer.jobId ?? "Unavailable"}</strong></div>
        <div className="metricTile"><span>Queue depth</span><strong>{formatNumber(intel.modelServer.queueDepth, 0)}</strong></div>
        <div className="metricTile"><span>Uptime</span><strong>{formatNumber(intel.modelServer.uptimeSeconds, 0)}</strong></div>
        <div className="metricTile"><span>CUDA</span><strong>{intel.cudaStatus}</strong></div>
        <div className="metricTile"><span>Known cluster GPUs</span><strong>{intel.clusterInventory.totalKnownGpus}</strong></div>
        <div className="metricTile"><span>GPU jobs</span><strong>{intel.clusterInventory.activeGpuJobs} / {intel.clusterInventory.queuedGpuJobs}</strong></div>
      </div>
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Model Server</p>
          <dl className="compactDetails">
            <div><dt>Host role</dt><dd>{intel.localNodeRole}</dd></div>
            <div><dt>Host GPU visibility</dt><dd>{intel.localGpuVisibility}</dd></div>
            <div><dt>Node</dt><dd>{intel.modelServer.node ?? "Unavailable"}</dd></div>
            <div><dt>Health</dt><dd>{intel.modelServer.health ?? "Unavailable"}</dd></div>
            <div><dt>Reachable</dt><dd>{String(intel.modelServer.reachable)}</dd></div>
            <div><dt>GPU</dt><dd>{intel.modelServer.gpu ?? "Unavailable"}</dd></div>
            <div><dt>GPU memory used</dt><dd>{formatBytes(intel.modelServer.gpuMemoryUsed)}</dd></div>
            <div><dt>GPU memory total</dt><dd>{formatBytes(intel.modelServer.gpuMemoryTotal)}</dd></div>
            <div><dt>GPU memory free</dt><dd>{formatBytes(intel.modelServer.gpuMemoryFree)}</dd></div>
            <div><dt>GPU utilization</dt><dd>{formatNumber(intel.modelServer.gpuUtilization, 0)}%</dd></div>
            <div><dt>Telemetry source</dt><dd>{intel.modelServer.gpuStatsSource ?? "Unavailable"}</dd></div>
            <div><dt>Server URL</dt><dd title={intel.modelServer.serverUrl ?? undefined} className="truncatePath">{intel.modelServer.serverUrl ?? "Unavailable"}</dd></div>
          </dl>
        </article>
        <article className="modelCard">
          <p className="micro">GPU Visibility and Cluster Inventory</p>
          {intel.availableGpus.length === 0 ? <div className="emptyChart">No local `nvidia-smi` data on this host. Cluster inventory and live runtime telemetry are shown instead.</div> : (
            <div className="evalResultList">
              {intel.availableGpus.map((gpu, index) => (
                <article className="evalResultCard" key={`${gpu.name}-${index}`}>
                  <div className="cardTop"><div><p className="micro">GPU</p><h3>{gpu.name}</h3></div><span className="badge model-ok">{gpu.utilizationGpu ?? 0}%</span></div>
                  <dl className="compactDetails">
                    <div><dt>Total</dt><dd>{formatNumber(gpu.memoryTotalMb, 0)} MiB</dd></div>
                    <div><dt>Used</dt><dd>{formatNumber(gpu.memoryUsedMb, 0)} MiB</dd></div>
                  </dl>
                </article>
              ))}
            </div>
          )}
          <div className="evalResultList">
            {intel.clusterInventory.gpuPartitions.map((partition) => (
              <article className="evalResultCard" key={`${partition.partition}-${partition.gpuLabel ?? "gpu"}`}>
                <div className="cardTop">
                  <div>
                    <p className="micro">Partition</p>
                    <h3>{partition.partition}</h3>
                  </div>
                  <span className="badge model-warn">{partition.gpuCount} GPUs</span>
                </div>
                <dl className="compactDetails">
                  <div><dt>GPU type</dt><dd>{partition.gpuLabel ?? "gpu"}</dd></div>
                  <div><dt>Nodes</dt><dd>{formatNumber(partition.nodes, 0)}</dd></div>
                  <div><dt>Availability</dt><dd>{partition.availability}</dd></div>
                </dl>
              </article>
            ))}
          </div>
        </article>
      </div>
      {intel.warnings.length > 0 ? <p className="warningText">{intel.warnings[0]}</p> : null}
    </section>
  );
}

export function HpcRecommendationPanel({ recommendations }: { recommendations: HpcRecommendation[] }) {
  return (
    <section className="panel">
      <PanelHeader eyebrow="HPC RECOMMENDATION ENGINE" title="Transparent Operational Guidance" subtitle="Simple queue and runtime heuristics derived from live cluster and runtime state." status={`${recommendations.length} SIGNALS`} />
      <div className="streamGrid">
        {recommendations.map((item) => (
          <article key={`${item.headline}-${item.detail}`}>
            <div className="cardTop">
              <p className="micro">Recommendation</p>
              <span className={`badge ${item.posture === "green" ? "model-ok" : item.posture === "red" ? "model-risk" : "model-warn"}`}>{item.posture}</span>
            </div>
            <h3>{item.headline}</h3>
            <p>{item.detail}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

export function EvalSuiteCatalog({ summary }: { summary: { suites: Array<{ id: string; label: string; category: string; prompts: Array<{ prompt: string }>; scoring: string }>; suiteRuns?: Array<{ id: string; label: string; accuracy: number | null; top_5_accuracy: number | null; source: string; timestamp: string }> } }) {
  return (
    <section className="panel" id="suite-catalog">
      <PanelHeader eyebrow="POST-TRAINING EVAL SUITES" title="Suite Definitions and Categories" subtitle="Curated prompt families for coherence, factual completion, instruction following, science, systems, and lab-style probing." status={`${summary.suites.length} SUITES`} />
      <div className="streamGrid">
        {summary.suites.map((suite) => (
          <article key={suite.id}>
            <div className="cardTop"><p className="micro">{suite.category}</p><span className="badge model-warn">{suite.prompts.length} prompts</span></div>
            <h3>{suite.label}</h3>
            <p>Scoring: {suite.scoring}</p>
            <p className="mutedLine">{suite.prompts[0]?.prompt ?? "No prompts defined."}</p>
          </article>
        ))}
      </div>
      <div className="twoColumn topGap">
        <article className="modelCard">
          <p className="micro">Suite run history</p>
          {summary.suiteRuns?.length ? summary.suiteRuns.slice(0, 6).map((run) => (
            <p className="mutedLine truncatePath" title={run.id} key={run.id}>{run.label} · acc {formatNumber(run.accuracy !== null ? run.accuracy * 100 : null, 1)}% · top-5 {formatNumber(run.top_5_accuracy !== null ? run.top_5_accuracy * 100 : null, 1)}%</p>
          )) : <div className="emptyChart">No saved suite-run artifacts yet under `artifacts/eval_runs/suites/`.</div>}
        </article>
        <article className="modelCard">
          <p className="micro">Operational note</p>
          <p className="mutedLine">Live eval actions remain primary. Saved suite-run artifacts exist for time-series comparison and provenance, not as a replacement for live inference.</p>
        </article>
      </div>
    </section>
  );
}

export function DiagnosticsPanel({ diagnostics }: { diagnostics: { totals: { traces: number; generations: number; nextTokens: number; failures: number }; lengthSummary: { average: number }; confidenceRows: Array<{ prompt: string; confidence: number; entropy: number; margin: number }>; diversityRows: Array<{ prompt: string; diversity: number; generatedOutput: string }>; failureRows: Array<Record<string, unknown>> } }) {
  return (
    <section className="panel" id="diagnostics">
      <PanelHeader eyebrow="ADVANCED MODEL DIAGNOSTICS" title="Trace-Level Behavior Diagnostics" subtitle="Confidence, entropy, diversity, length, and failure surfaces derived from saved live traces." status={`${diagnostics.totals.traces} TRACES`} />
      <div className="metricGrid">
        <div className="metricTile"><span>Generations</span><strong>{diagnostics.totals.generations}</strong></div>
        <div className="metricTile"><span>Next-token traces</span><strong>{diagnostics.totals.nextTokens}</strong></div>
        <div className="metricTile"><span>Failures</span><strong>{diagnostics.totals.failures}</strong></div>
        <div className="metricTile"><span>Avg output length</span><strong>{formatNumber(diagnostics.lengthSummary.average, 1)}</strong></div>
      </div>
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Confidence / Entropy</p>
          <div className="evalResultList">
            {diagnostics.confidenceRows.slice(-6).map((row) => (
              <article className="evalResultCard" key={`${row.prompt}-${row.confidence}`}>
                <div className="cardTop"><div><p className="micro">Prompt</p><h3>{row.prompt}</h3></div><span className="badge model-ok">{(row.confidence * 100).toFixed(1)}%</span></div>
                <dl className="compactDetails">
                  <div><dt>Entropy</dt><dd>{formatNumber(row.entropy)}</dd></div>
                  <div><dt>Margin</dt><dd>{formatNumber(row.margin)}</dd></div>
                </dl>
              </article>
            ))}
          </div>
        </article>
        <article className="modelCard">
          <p className="micro">Diversity / Failure Clustering</p>
          <div className="evalResultList">
            {diagnostics.diversityRows.slice(-6).map((row) => (
              <article className="evalResultCard" key={`${row.prompt}-${row.diversity}`}>
                <div className="cardTop"><div><p className="micro">Generation</p><h3>{row.prompt}</h3></div><span className="badge model-warn">{(row.diversity * 100).toFixed(1)}%</span></div>
                <p className="mutedLine">{row.generatedOutput.slice(0, 120)}</p>
              </article>
            ))}
            {diagnostics.failureRows.length === 0 ? <div className="emptyChart">No failed traces in the current trace window.</div> : null}
          </div>
        </article>
      </div>
    </section>
  );
}
