import { SlurmWorkbench } from "@/components/SlurmWorkbench";
import { HpcRecommendationPanel, HpcSessionPanel, Observatory, PhysicsRuntimePanel, RunLedger, ServerIntelligencePanel, SlurmReader } from "@/components/SuitePanels";
import { MetricCard, PageHeader } from "@/components/WorkbenchPrimitives";
import { getLatestSmokeEvalSnapshot, latestSmokeLogSummary } from "@/lib/evalArtifacts";
import { getHpcSessionSummary } from "@/lib/hpcSessions";
import { getHpcSyncSummary } from "@/lib/hpcSync";
import { getHpcRecommendations } from "@/lib/hpcRecommendations";
import { getPhysicsWorkbenchSummary } from "@/lib/physicsAi";
import { getServerIntelligenceSummary } from "@/lib/serverIntelligence";
import { listSlurmTemplates } from "@/lib/slurmJobs";

export const dynamic = "force-dynamic";

export default async function HpcPage() {
  const intel = await getServerIntelligenceSummary();
  const sessions = await getHpcSessionSummary(intel);
  const summary = getHpcSyncSummary();
  const smokeSnapshot = getLatestSmokeEvalSnapshot();
  const smokeLog = latestSmokeLogSummary();
  const templates = listSlurmTemplates();
  const recommendations = getHpcRecommendations(intel);
  const physics = getPhysicsWorkbenchSummary();

  return (
    <main className="suiteMain">
      <PageHeader
        eyebrow="HPC CONTROL"
        title="Cluster Operations Center"
        subtitle="Compute observability, session truth, Slurm template control, physics runtime linkage, and copied training evidence."
        status={intel.modelServer.health?.toUpperCase() ?? "UNKNOWN"}
      />
      <div className="statusStrip">
        <MetricCard label="Runtime" value={intel.modelServer.health?.toUpperCase() ?? "UNKNOWN"} tone={intel.modelServer.jobId ? "ok" : "warn"} />
        <MetricCard label="Current node" value={intel.currentNode ?? "Unavailable"} note={intel.currentPartition ?? "unknown partition"} />
        <MetricCard label="GPU jobs" value={`${intel.clusterInventory.activeGpuJobs} / ${intel.clusterInventory.queuedGpuJobs}`} note="active / queued" />
        <MetricCard label="Physics runs" value={physics.runs.length} note={String(physics.runtime.status ?? "offline")} />
      </div>
      <ServerIntelligencePanel intel={intel} />
      <HpcSessionPanel summary={sessions} />
      <PhysicsRuntimePanel runtime={physics.runtime} runs={physics.runs} />
      <HpcRecommendationPanel recommendations={recommendations} />
      <SlurmWorkbench initialTemplates={templates} />
      <Observatory summary={summary} snapshot={smokeSnapshot} />
      <SlurmReader latest={summary.latestImport} smokeLog={smokeLog} />
      <RunLedger summary={summary} snapshot={smokeSnapshot} />
    </main>
  );
}
