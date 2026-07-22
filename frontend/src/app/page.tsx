import Link from "next/link";

import { StreamMap, formatNumber, PanelHeader } from "@/components/SuitePanels";
import { MetricCard, PageHeader, Panel, PanelBody, StatusBadge } from "@/components/WorkbenchPrimitives";
import { getDiagnosticsSummary } from "@/lib/evalDiagnostics";
import { getLatestSmokeEvalSnapshot, latestSmokeLabel } from "@/lib/evalArtifacts";
import { getModelArtifactSummary } from "@/lib/modelArtifacts";
import { getModelRegistry } from "@/lib/modelRegistry";
import { getResearchStreamSummary } from "@/lib/researchStreams";
import { getServerIntelligenceSummary } from "@/lib/serverIntelligence";

export const dynamic = "force-dynamic";

function QuickActions() {
  const actions = [
    { href: "/transformer", label: "Open Transformer Lab" },
    { href: "/hpc", label: "Open HPC Control" },
    { href: "/transformer#suite-catalog", label: "Run Eval Suite" },
    { href: "/hpc#slurm-control", label: "Launch Model Server" },
    { href: "/physics-ai", label: "Open Physics-AI" },
  ];
  return (
    <div className="heroActions missionActionRow">
      {actions.map((action) => (
        <Link key={action.href} href={action.href} className="actionButton actionButton-secondary routeActionLink">
          {action.label}
        </Link>
      ))}
    </div>
  );
}

export default async function Home() {
  const server = await getServerIntelligenceSummary();
  const modelSummary = getModelArtifactSummary();
  const registry = getModelRegistry();
  const streams = getResearchStreamSummary();
  const smoke = getLatestSmokeEvalSnapshot();
  const diagnostics = getDiagnosticsSummary();
  const artifact = modelSummary.artifacts[0];
  const warnings: string[] = [];

  if (!server.modelServer.jobId) warnings.push("Live model runtime is offline.");
  if (!artifact?.tokenizerModelPath) warnings.push("Tokenizer metadata is incomplete.");
  if (diagnostics.totals.generations === 0) warnings.push("No live generation traces saved yet.");
  if (!smoke) warnings.push("No smoke provenance artifact available.");

  return (
    <main className="suiteMain">
      <PageHeader
        eyebrow="ML WORKSHOP / MISSION CONTROL"
        title="Frontier ML Intelligence Workbench"
        subtitle="Mission control for live model runtime, transformer evaluation, cluster operations, scientific ML comparison, and artifact memory."
        status={server.modelServer.jobId ? "Live GPU Runtime" : "Snapshot-Backed Control Plane"}
        actions={<QuickActions />}
      />

      <div className="statusStrip">
        <MetricCard label="GPU status" value={server.modelServer.health ?? "offline"} note={server.modelServer.jobId ? "managed runtime" : "no active runtime"} tone={server.modelServer.jobId ? "ok" : "warn"} />
        <MetricCard label="Active node" value={server.currentNode ?? "Unavailable"} note={server.currentPartition ?? "unknown partition"} />
        <MetricCard label="Current model" value={registry.activeModelId} note="registry source of truth" />
        <MetricCard label="Latest eval" value={server.modelServer.jobId ? "LIVE GPU" : smoke ? latestSmokeLabel(smoke) : "Unavailable"} note={`queue ${formatNumber(server.modelServer.queueDepth, 0)}`} />
        <MetricCard label="Active jobs" value={server.activeJobs.length} note="slurm + runtime view" />
      </div>

      <div className="missionGrid">
        <Panel variant="primary" className="heroCopy missionHeroPanel">
          <PanelBody>
            <div className="missionHeaderRow">
              <StatusBadge tone={warnings.length ? "warn" : "ok"} pulse={Boolean(server.modelServer.jobId)}>
                {warnings.length ? `${warnings.length} attention item${warnings.length === 1 ? "" : "s"}` : "System clear"}
              </StatusBadge>
              <StatusBadge tone="default">Ronnie&apos;s Lab Native</StatusBadge>
            </div>
            <p className="eyebrow">Operator Focus</p>
            <h2 className="missionTitle">Fast situational awareness for inference, compute, and scientific ML.</h2>
            <p className="thesis">
              The workbench is optimized for live model control, honest HPC state, physics comparison, and provenance without degrading the research signal with dashboard noise.
            </p>
            <QuickActions />
          </PanelBody>
        </Panel>

        <Panel variant="interactive" className="heroInstrument missionInstrumentPanel">
          <PanelBody>
            <p className="micro">Runtime Summary</p>
            <dl>
              <div><dt>GPU status</dt><dd>{server.modelServer.health ?? "offline"}</dd></div>
              <div><dt>Active node</dt><dd>{server.currentNode ?? "Unavailable"}</dd></div>
              <div><dt>Active model</dt><dd>{registry.activeModelId}</dd></div>
              <div><dt>Queue depth</dt><dd>{formatNumber(server.modelServer.queueDepth, 0)}</dd></div>
              <div><dt>Active jobs</dt><dd>{server.activeJobs.length}</dd></div>
              <div><dt>Latest eval</dt><dd>{server.modelServer.jobId ? "LIVE GPU" : smoke ? latestSmokeLabel(smoke) : "Unavailable"}</dd></div>
            </dl>
          </PanelBody>
        </Panel>
      </div>

      <Panel>
        <PanelHeader
          eyebrow="MODEL SUMMARY"
          title="Current Model State"
          subtitle="Checkpoint readiness, latest known evaluation posture, and high-level performance context."
          status={server.modelServer.jobId ? "LIVE" : "FALLBACK"}
        />
        <div className="metricGrid">
          <div className="metricTile"><span>Checkpoint</span><strong>{artifact?.path ? "Imported" : "Missing"}</strong></div>
          <div className="metricTile"><span>Step</span><strong>{formatNumber(artifact?.step, 0)}</strong></div>
          <div className="metricTile"><span>Eval traces</span><strong>{diagnostics.totals.traces}</strong></div>
          <div className="metricTile"><span>Readiness</span><strong>{server.modelServer.health ?? artifact?.evalStatus ?? "unknown"}</strong></div>
        </div>
      </Panel>

      <StreamMap summary={streams} />

      <Panel>
        <PanelHeader
          eyebrow="ATTENTION NEEDED"
          title="Warnings and Gaps"
          subtitle="Operational issues that need human attention before the next push."
          status={warnings.length ? `${warnings.length} FLAGS` : "CLEAR"}
        />
        <div className="streamGrid">
          {warnings.length === 0 ? (
            <article><h3>No critical warnings.</h3><p>Live runtime, artifacts, and traces are all present.</p></article>
          ) : warnings.map((warning) => (
            <article key={warning}>
              <h3>Attention</h3>
              <p>{warning}</p>
            </article>
          ))}
        </div>
      </Panel>
    </main>
  );
}
