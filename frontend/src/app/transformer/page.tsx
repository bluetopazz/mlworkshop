import { BaseModelConsole } from "@/components/BaseModelConsole";
import { GeometryLab } from "@/components/GeometryLab";
import { ModelEvalWorkbench } from "@/components/ModelEvalWorkbench";
import { ModelRegistryWorkbench } from "@/components/ModelRegistryWorkbench";
import { TransformerRoom } from "@/components/TransformerRoom";
import { DiagnosticsPanel, EvalSuiteCatalog, Observatory, SessionLinkagePanel, SlurmReader } from "@/components/SuitePanels";
import { MetricCard, PageHeader } from "@/components/WorkbenchPrimitives";
import { getDiagnosticsSummary } from "@/lib/evalDiagnostics";
import { getLatestSmokeEvalSnapshot, latestSmokeLogSummary } from "@/lib/evalArtifacts";
import { getEvalSuiteSummary } from "@/lib/evalSuites";
import { getHpcSessionSummary, projectSessionSummaryByDomain } from "@/lib/hpcSessions";
import { getHpcSyncSummary } from "@/lib/hpcSync";
import { getModelArtifactSummary } from "@/lib/modelArtifacts";
import { getResultsPayload, getStatusPayload } from "@/lib/modelEvalGateway";
import { getGeometryArtifact } from "@/lib/modelGeometry";
import { getModelRegistry } from "@/lib/modelRegistry";
import { getServerIntelligenceSummary } from "@/lib/serverIntelligence";

export const dynamic = "force-dynamic";

export default async function TransformerPage({
  searchParams,
}: {
  searchParams?: Promise<Record<string, string | string[] | undefined>>;
}) {
  const resolvedSearchParams = searchParams ? await searchParams : {};
  const initialTab = typeof resolvedSearchParams?.tab === "string" ? resolvedSearchParams.tab : undefined;
  const modelSummary = getModelArtifactSummary();
  const registry = getModelRegistry();
  const suiteSummary = getEvalSuiteSummary();
  const diagnostics = getDiagnosticsSummary();
  const geometry = getGeometryArtifact();
  const server = await getServerIntelligenceSummary();
  const sessions = projectSessionSummaryByDomain(await getHpcSessionSummary(server), "transformer");
  const statusPayload = await getStatusPayload();
  const resultsPayload = await getResultsPayload();
  const hpcSummary = getHpcSyncSummary();
  const smokeSnapshot = getLatestSmokeEvalSnapshot();
  const smokeLog = latestSmokeLogSummary();
  const evalStatus = statusPayload.result as Record<string, unknown>;
  const evalHealth = evalStatus.health && typeof evalStatus.health === "object"
    ? evalStatus.health as Record<string, unknown>
    : null;
  const evalQueueDepth = typeof evalHealth?.queue_depth === "number" ? evalHealth.queue_depth : null;

  return (
    <main className="suiteMain">
      <PageHeader
        eyebrow="TRANSFORMER LAB"
        title="LLM Engineering Command Room"
        subtitle="The primary transformer workbench for live generation, next-token inspection, eval suites, diagnostics, interpretability, and imported training evidence."
        status={typeof evalStatus.source_label === "string" ? evalStatus.source_label : server.modelServer.jobId ? "LIVE GPU" : "OFFLINE"}
      />
      <div className="statusStrip">
        <MetricCard label="Model server" value={server.modelServer.health ?? String(evalStatus.status ?? "offline")} tone={server.modelServer.jobId ? "ok" : "warn"} />
        <MetricCard label="GPU" value={server.modelServer.gpu ?? "Unavailable"} note={String(evalStatus.device ?? "runtime unknown")} />
        <MetricCard label="Queue depth" value={server.modelServer.queueDepth ?? evalQueueDepth ?? "Unavailable"} note="live runtime / fallback" />
        <MetricCard label="Latency source" value={typeof evalStatus.source_label === "string" ? evalStatus.source_label : server.modelServer.jobId ? "live runtime" : "snapshot fallback"} />
      </div>
      <SessionLinkagePanel summary={sessions} />
      <TransformerRoom
        initialTab={initialTab}
        tabs={[
          {
            id: "overview",
            label: "Overview",
            eyebrow: "MODEL OVERVIEW",
            description: "Registry, checkpoint summary, and current readiness anchors for the active transformer program.",
            content: (
              <>
                <ModelRegistryWorkbench entries={registry.entries} activeModelId={registry.activeModelId} lineage={registry.lineage} />
                <BaseModelConsole summary={modelSummary} />
              </>
            ),
          },
          {
            id: "playground",
            label: "Playground",
            eyebrow: "FREE GENERATION LAB",
            description: "Live GPU prompt exploration, decoding controls, and interactive generation output.",
            content: (
              <ModelEvalWorkbench
                summary={modelSummary}
                initialRuntime={statusPayload.result as Record<string, unknown>}
                initialResults={resultsPayload.result as Record<string, unknown>}
                focus="playground"
              />
            ),
          },
          {
            id: "evals",
            label: "Evals",
            eyebrow: "BENCHMARKS AND SUITES",
            description: "Next-token inspection, cloze, sentence probes, and saved suite definitions with run history.",
            content: (
              <>
                <ModelEvalWorkbench
                  summary={modelSummary}
                  initialRuntime={statusPayload.result as Record<string, unknown>}
                  initialResults={resultsPayload.result as Record<string, unknown>}
                  focus="evals"
                />
                <EvalSuiteCatalog summary={suiteSummary} />
              </>
            ),
          },
          {
            id: "diagnostics",
            label: "Diagnostics",
            eyebrow: "BEHAVIOR OBSERVABILITY",
            description: "Trace-derived entropy, confidence, diversity, and failure-surface views.",
            content: <DiagnosticsPanel diagnostics={diagnostics} />,
          },
          {
            id: "interpretability",
            label: "Interpretability",
            eyebrow: "GEOMETRY LAB",
            description: "Exploratory projection and token-trajectory inspection. This is a scaffold, not a claim of validated topology.",
            content: <GeometryLab artifact={geometry} />,
          },
          {
            id: "training",
            label: "Training",
            eyebrow: "TRAINING OBSERVATORY",
            description: "Imported training telemetry, checkpoint timeline, and copied Slurm runtime evidence.",
            content: (
              <>
                <Observatory summary={hpcSummary} snapshot={smokeSnapshot} />
                <SlurmReader latest={hpcSummary.latestImport} smokeLog={smokeLog} />
              </>
            ),
          },
        ]}
      />
    </main>
  );
}
