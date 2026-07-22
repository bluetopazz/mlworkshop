import { PhysicsAiWorkbench } from "@/components/PhysicsAiWorkbench";
import { MetricCard, PageHeader } from "@/components/WorkbenchPrimitives";
import { getPhysicsRun, getPhysicsWorkbenchSummary } from "@/lib/physicsAi";
import { getResearchStreamSummary } from "@/lib/researchStreams";

export const dynamic = "force-dynamic";

export default function PhysicsAiPage() {
  const summary = getPhysicsWorkbenchSummary();
  const streams = getResearchStreamSummary();
  const runDetails = summary.runs
    .slice(0, 8)
    .map((run) => getPhysicsRun(run.run_id))
    .filter((run): run is NonNullable<typeof run> => run !== null);

  return (
    <main className="suiteMain">
      <PageHeader
        eyebrow="PHYSICS-AI LAB"
        title="Scientific ML Runtime and Comparison Room"
        subtitle="Bounded experiment control, benchmark provenance, field visualizations, diagnostic comparison, and run memory for turbulence and MHD."
        status="PHYSICS ML"
      />
      <div className="statusStrip">
        <MetricCard label="Runtime" value={String(summary.runtime.status ?? "offline")} tone={summary.runtime.status === "healthy" || summary.runtime.status === "running" ? "ok" : "warn"} />
        <MetricCard label="Latest turbulence" value={summary.datasetSummaries.turbulence_gravity_cooling?.best_model ?? "Unavailable"} note={summary.datasetSummaries.turbulence_gravity_cooling?.failure_mode ?? "no failure note"} />
        <MetricCard label="Latest MHD" value={summary.datasetSummaries.MHD_64?.best_model ?? "Unavailable"} note={summary.datasetSummaries.MHD_64?.failure_mode ?? "no failure note"} />
        <MetricCard label="Comparisons" value={summary.comparisons.length} note={`${summary.runs.length} runs`} />
      </div>
      <PhysicsAiWorkbench summary={summary} runDetails={runDetails} streams={streams.streams} />
    </main>
  );
}
