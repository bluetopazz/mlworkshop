import { LedgerWorkbench } from "@/components/LedgerWorkbench";
import { ResearchNotesPanel } from "@/components/ResearchNotesPanel";
import { PanelHeader, formatDate } from "@/components/SuitePanels";
import { MetricCard, PageHeader } from "@/components/WorkbenchPrimitives";
import { getLatestSmokeEvalSnapshot, latestSmokeLabel } from "@/lib/evalArtifacts";
import { getHpcSessionSummary } from "@/lib/hpcSessions";
import { getHpcSyncSummary } from "@/lib/hpcSync";
import { loadLedgerEvents, partitionLedgerEvents } from "@/lib/ledgerIndex";
import { getModelLineage } from "@/lib/modelLineage";
import { getPhysicsWorkbenchSummary } from "@/lib/physicsAi";
import { getResearchNotes } from "@/lib/researchNotes";

export const dynamic = "force-dynamic";

export default async function LedgerPage() {
  const smoke = getLatestSmokeEvalSnapshot();
  const summary = getHpcSyncSummary();
  const lineage = getModelLineage();
  const notes = getResearchNotes();
  const sessionSummary = await getHpcSessionSummary();
  const physics = getPhysicsWorkbenchSummary();
  const ledgerEvents = loadLedgerEvents();
  const { liveEvents, reports } = partitionLedgerEvents(ledgerEvents);
  const traces = {
    generation: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:generation")).map((event) => event.path ?? event.id).slice(0, 8),
    nextToken: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:next_token")).map((event) => event.path ?? event.id).slice(0, 8),
    cloze: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:cloze")).map((event) => event.path ?? event.id).slice(0, 8),
    sentence: liveEvents.filter((event) => event.event_type === "eval_trace" && event.id.startsWith("eval_trace:sentence_suite")).map((event) => event.path ?? event.id).slice(0, 8),
  };
  const slurmLogs = liveEvents.filter((event) => event.event_type === "slurm_submission").map((event) => event.path ?? event.id).slice(0, 8);
  const reportNames = reports.map((event) => event.title);

  return (
    <main className="suiteMain">
      <PageHeader
        eyebrow="LEDGER / ARTIFACTS"
        title="History, Provenance, and Trace Memory"
        subtitle="Saved generations, eval traces, imported run artifacts, runtime sessions, report lineage, and scientific ML comparisons."
        status="PROVENANCE"
      />
      <div className="statusStrip">
        <MetricCard label="Generation traces" value={traces.generation.length} />
        <MetricCard label="Next-token traces" value={traces.nextToken.length} />
        <MetricCard label="Cloze runs" value={traces.cloze.length} />
        <MetricCard label="Sentence suites" value={traces.sentence.length} />
        <MetricCard label="Physics comparisons" value={physics.comparisons.length} note={`${liveEvents.length} live events`} />
      </div>

      <LedgerWorkbench
        traces={traces}
        reports={reportNames}
        ledgerEvents={liveEvents}
        imports={summary.imports}
        smokeLabel={smoke ? latestSmokeLabel(smoke) : null}
        notes={notes.notes}
        lineageNodes={lineage.nodes}
        runtimeSessions={sessionSummary.sessions}
        controlHost={sessionSummary.controlHost}
        slurmLogs={slurmLogs}
        physicsRuns={physics.runs}
        physicsComparisons={physics.comparisons}
      />

      <section className="panel">
        <PanelHeader
          eyebrow="RUN ARTIFACTS"
          title="Imported Sync Runs and Reports"
          subtitle="Imported training snapshots and written reports."
          status={`${summary.imports.length} IMPORTS`}
        />
        <div className="twoColumn">
          <article className="modelCard">
            <p className="micro">Imported run artifacts</p>
            {summary.imports.length === 0 ? <div className="emptyChart">No imported run snapshots yet.</div> : summary.imports.map((item) => <p className="mutedLine truncatePath" title={item.id} key={item.id}>{item.id} · {formatDate(item.sourceMtime)}</p>)}
          </article>
          <article className="modelCard">
            <p className="micro">Reports</p>
            {reportNames.length === 0 ? <div className="emptyChart">No archived reports detected.</div> : reportNames.map((report) => <p className="mutedLine truncatePath" title={report} key={report}>{report}</p>)}
          </article>
        </div>
      </section>
      <ResearchNotesPanel initialNotes={notes.notes} />
    </main>
  );
}
