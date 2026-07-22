import { getLatestSmokeEvalSnapshot, latestSmokeLabel } from "@/lib/evalArtifacts";
import { getHpcSyncSummary } from "@/lib/hpcSync";
import { loadLedgerEvents, partitionLedgerEvents } from "@/lib/ledgerIndex";
import { getModelLineage } from "@/lib/modelLineage";
import { getPhysicsWorkbenchSummary } from "@/lib/physicsAi";
import { getResearchNotes } from "@/lib/researchNotes";

export const dynamic = "force-dynamic";

export async function GET() {
  const smoke = getLatestSmokeEvalSnapshot();
  const summary = getHpcSyncSummary();
  const lineage = getModelLineage();
  const notes = getResearchNotes();
  const physics = getPhysicsWorkbenchSummary();
  const ledgerEvents = loadLedgerEvents();
  const { liveEvents, reports } = partitionLedgerEvents(ledgerEvents);
  const traces = {
    generation: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:generation")).map((event) => event.path ?? event.id).slice(0, 8),
    next_token: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:next_token")).map((event) => event.path ?? event.id).slice(0, 8),
    cloze: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:cloze")).map((event) => event.path ?? event.id).slice(0, 8),
    sentence_suite: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:sentence_suite")).map((event) => event.path ?? event.id).slice(0, 8),
  };
  return Response.json({
    ok: true,
    result: {
      traces,
      ledger_events: liveEvents,
      reports: reports,
      imports: summary.imports,
      research_notes: notes.notes,
      lineage: lineage.nodes,
      runtime_sessions: liveEvents.filter((event) => event.event_type === "model_runtime").map((event) => event.path ?? event.id),
      physics_runs: physics.runs,
      physics_comparisons: physics.comparisons,
      slurm_logs: liveEvents.filter((event) => event.event_type === "slurm_submission").map((event) => event.path ?? event.id),
      latest_smoke_label: smoke ? latestSmokeLabel(smoke) : null,
      latest_smoke_timestamp: smoke?.generated_at ?? null,
    },
  }, { status: 200 });
}
