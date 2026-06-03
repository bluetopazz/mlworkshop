import { getHpcSyncSummary, latestMetricRows, type HpcSyncSummary, type RunImport, type TrainingMetricRow } from "@/lib/hpcSync";
import { BaseModelConsole } from "@/components/BaseModelConsole";
import { ModelEvalWorkbench } from "@/components/ModelEvalWorkbench";
import { getModelArtifactSummary } from "@/lib/modelArtifacts";
import { getResearchStreamSummary, type ResearchStream, type ResearchStreamSummary } from "@/lib/researchStreams";

export const dynamic = "force-dynamic";

const readinessItems = [
  "Use the Base Model Registry smoke test before qualitative evaluation.",
  "Recover the exact SentencePiece tokenizer before text prompt testing.",
  "Run broad educational, repo-science, systems LM, and instruction/reasoning eval slices.",
  "Capture representative generations before tuning prompts or post-training.",
  "Compare train/val curves and instability gaps against run notes.",
  "Write a completed-run report before launching the next experiment.",
];

function formatNumber(value: number | null | undefined, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
}

function formatDate(value: string | null | undefined) {
  if (!value) return "Not synced";
  return new Intl.DateTimeFormat("en-US", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

function metricNumber(row: TrainingMetricRow, key: string) {
  const value = row[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function Sparkline({ rows, field }: { rows: TrainingMetricRow[]; field: string }) {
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

function HealthBadge({ health }: { health: RunImport["health"] }) {
  return <span className={`badge health-${health}`}>{health.replace("-", " ")}</span>;
}

function StreamStatusBadge({ status }: { status: ResearchStream["status"] }) {
  return <span className={`badge stream-${status}`}>{status.replaceAll("_", " ")}</span>;
}

function PanelHeader({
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
  return (
    <header className="panelHeader">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h2>{title}</h2>
        <p className="subtitle">{subtitle}</p>
      </div>
      {status ? <span className="statusPill">{status}</span> : null}
    </header>
  );
}

function MiniList({ title, items }: { title: string; items: string[] }) {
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

function RunLedger({ summary }: { summary: HpcSyncSummary }) {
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
          <p>Copy `arcticpenguin-&lt;jobid&gt;.out` and `metrics.jsonl` into `hpc_sync/&lt;snapshot-name&gt;/`.</p>
          <code>python scripts/summarize_hpc_sync.py --sync-root hpc_sync</code>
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
                <div>
                  <dt>Latest Step</dt>
                  <dd>{formatNumber(item.metrics?.latestStep, 0)}</dd>
                </div>
                <div>
                  <dt>Job</dt>
                  <dd>{item.log?.jobId ?? "Not detected"}</dd>
                </div>
                <div>
                  <dt>Last Synced</dt>
                  <dd>{formatDate(item.sourceMtime)}</dd>
                </div>
              </dl>
              {item.warnings.length > 0 ? (
                <p className="warningText">{item.warnings[0]}</p>
              ) : null}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function Observatory({ summary }: { summary: HpcSyncSummary }) {
  const latest = summary.latestImport;
  const metrics = latest?.metrics;
  const rows = latestMetricRows(summary);

  return (
    <section className="panel" id="observatory">
      <PanelHeader
        eyebrow="TRAINING OBSERVATORY"
        title="Latest Known Transformer State"
        subtitle="Loss, throughput, gradient, and memory views from the most recent manually synced metrics file."
        status="SNAPSHOT BASED"
      />
      <div className="metricGrid">
        <div className="metricTile">
          <span>Latest step</span>
          <strong>{formatNumber(metrics?.latestStep, 0)}</strong>
        </div>
        <div className="metricTile">
          <span>Train loss</span>
          <strong>{formatNumber(metrics?.latestTrainLoss)}</strong>
        </div>
        <div className="metricTile">
          <span>Val loss</span>
          <strong>{formatNumber(metrics?.latestValLoss)}</strong>
        </div>
        <div className="metricTile">
          <span>Tokens / sec</span>
          <strong>{formatNumber(metrics?.latestTokensPerSec, 0)}</strong>
        </div>
      </div>
      <div className="chartGrid">
        <article>
          <h3>Train Loss</h3>
          <Sparkline rows={rows} field="train_loss" />
        </article>
        <article>
          <h3>Gradient Norm</h3>
          <Sparkline rows={rows} field="grad_norm" />
        </article>
      </div>
    </section>
  );
}

function SlurmReader({ latest }: { latest: RunImport | null }) {
  const log = latest?.log;
  return (
    <section className="panel" id="slurm">
      <PanelHeader
        eyebrow="SLURM LOG READER"
        title="Remote Job Evidence"
        subtitle="Metadata and tail lines extracted from copied `.out` logs. No remote commands are run."
        status="NO SSH"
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
          {(log?.lastLines.length ? log.lastLines : ["No copied Slurm log available yet."]).map((line, index) => (
            <code key={`${line}-${index}`}>{line}</code>
          ))}
        </div>
      </div>
      {log?.errors.length ? (
        <div className="alertBlock">
          <h3>Errors detected</h3>
          {log.errors.slice(0, 4).map((error) => <p key={error}>{error}</p>)}
        </div>
      ) : null}
    </section>
  );
}

function PostRunReadiness() {
  return (
    <section className="panel" id="postrun">
      <PanelHeader
        eyebrow="POST-RUN READINESS"
        title="Evaluation Prep"
        subtitle="The cockpit prepares the next scientific step without touching checkpoints or launching jobs."
        status="CHECKLIST"
      />
      <div className="checklist">
        {readinessItems.map((item, index) => (
          <div key={item}>
            <span>{String(index + 1).padStart(2, "0")}</span>
            <p>{item}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function StreamMap({ summary }: { summary: ResearchStreamSummary }) {
  return (
    <section className="panel" id="streams">
      <PanelHeader
        eyebrow="RESEARCH STREAM MAP"
        title="Four-Stream Intelligence Surface"
        subtitle="A repo-derived map of the transformer, turbulence, MHD/PINN, and scientific-agent streams. Notebook outputs are detected but not ingested."
        status="METADATA ONLY"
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
              <div><dt>Cells</dt><dd>{stream.notebook ? `${stream.notebook.markdownCellCount} markdown / ${stream.notebook.codeCellCount} code` : "Unavailable"}</dd></div>
              <div><dt>Configs</dt><dd>{stream.configFiles.length ? stream.configFiles.join(", ") : "None detected"}</dd></div>
            </dl>
          </article>
        ))}
      </div>
    </section>
  );
}

function PhysicsAiObservatory({ streams }: { streams: ResearchStream[] }) {
  const physicsStreams = streams.filter((stream) => ["turbulence_forecasting", "mhd_hybrid_pinn"].includes(stream.id));
  return (
    <section className="panel" id="physics-ai">
      <PanelHeader
        eyebrow="PHYSICS-AI OBSERVATORY"
        title="Turbulence and MHD Research State"
        subtitle="A structured view of the scientific forecasting notebooks, their physical variables, diagnostics, and current metadata health."
        status="NOTEBOOK METADATA"
      />
      <div className="observatoryGrid">
        {physicsStreams.map((stream) => (
          <article className="researchCard" key={stream.id}>
            <div className="cardTop">
              <div>
                <p className="micro">{stream.notebook?.title ?? stream.notebook?.path ?? "Notebook"}</p>
                <h3>{stream.name}</h3>
              </div>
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

function HybridModelPanel({ stream }: { stream: ResearchStream | undefined }) {
  return (
    <section className="panel" id="hybrid">
      <PanelHeader
        eyebrow="PINN / HYBRID MODEL PANEL"
        title="Physics-Inspired Modeling Surface"
        subtitle="The MHD stream is framed honestly as hybrid PINN-style research: useful inductive bias, not solver-grade physical validation."
        status="APPROXIMATE CONSTRAINTS"
      />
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
      ) : (
        <div className="emptyState">
          <h3>MHD stream unavailable.</h3>
          <p>The stream registry did not return `mhd_hybrid_pinn`.</p>
        </div>
      )}
    </section>
  );
}

function ScientificAgentPanel({ stream }: { stream: ResearchStream | undefined }) {
  return (
    <section className="panel" id="agentic">
      <PanelHeader
        eyebrow="SCIENTIFIC AGENT PANEL"
        title="Bounded Model-Family Routing"
        subtitle="The agentic stream is treated as a controlled scientific modeling prototype, not an autonomous discovery machine."
        status="PROTOTYPE"
      />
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
      ) : (
        <div className="emptyState">
          <h3>Scientific agent stream unavailable.</h3>
          <p>The stream registry did not return `scientific_modeling_agent`.</p>
        </div>
      )}
    </section>
  );
}

export default function Home() {
  const summary = getHpcSyncSummary();
  const streamSummary = getResearchStreamSummary();
  const modelSummary = getModelArtifactSummary();
  const latest = summary.latestImport;
  const mhdStream = streamSummary.streams.find((stream) => stream.id === "mhd_hybrid_pinn");
  const agentStream = streamSummary.streams.find((stream) => stream.id === "scientific_modeling_agent");

  return (
    <main>
      <nav className="topNav" aria-label="ML Workshop cockpit navigation">
        <a href="#streams">Streams</a>
        <a href="#base-model">Base Model</a>
        <a href="#eval-workbench">Evals</a>
        <a href="#ledger">Ledger</a>
        <a href="#observatory">Observatory</a>
        <a href="#physics-ai">Physics-AI</a>
        <a href="#hybrid">PINNs</a>
        <a href="#agentic">Agent</a>
        <a href="#slurm">Slurm</a>
        <a href="#postrun">Post-run</a>
      </nav>

      <section className="hero">
        <div className="heroCopy">
          <p className="eyebrow">RONNIE&apos;S LAB / ML WORKSHOP</p>
          <h1>ML Workshop Intelligence Cockpit</h1>
          <p className="thesis">
            A snapshot-based research operations surface for remote Slurm transformer training, scientific ML notebooks, and post-run evaluation planning.
          </p>
          <div className="heroActions">
            <span>Manual HPC sync</span>
            <span>No SSH</span>
            <span>No job control</span>
            <span>Manual checkpoint import</span>
            <span>Bounded model tests</span>
          </div>
        </div>
        <aside className="heroInstrument">
          <p className="micro">Latest known run</p>
          <HealthBadge health={latest?.health ?? "unknown"} />
          <dl>
            <div><dt>Step</dt><dd>{formatNumber(latest?.metrics?.latestStep, 0)}</dd></div>
            <div><dt>Stage</dt><dd>{latest?.metrics?.latestStage ?? "Not synced"}</dd></div>
            <div><dt>Last synced</dt><dd>{formatDate(latest?.sourceMtime)}</dd></div>
            <div><dt>Sync root</dt><dd>{summary.syncRoot}</dd></div>
            <div><dt>Research streams</dt><dd>{streamSummary.streams.length} registered</dd></div>
            <div><dt>Base checkpoint</dt><dd>{modelSummary.artifacts[0]?.exists ? "Imported locally" : "Missing"}</dd></div>
          </dl>
          {summary.warnings.length > 0 ? <p className="warningText">{summary.warnings[0]}</p> : null}
        </aside>
      </section>

      <StreamMap summary={streamSummary} />
      <BaseModelConsole summary={modelSummary} />
      <ModelEvalWorkbench summary={modelSummary} />
      <RunLedger summary={summary} />
      <Observatory summary={summary} />
      <PhysicsAiObservatory streams={streamSummary.streams} />
      <HybridModelPanel stream={mhdStream} />
      <ScientificAgentPanel stream={agentStream} />
      <SlurmReader latest={latest} />
      <PostRunReadiness />
    </main>
  );
}
