"use client";

import { useMemo, useState } from "react";

import type { HpcSession } from "@/lib/hpcSessions";
import type { LedgerEventRecord } from "@/lib/ledgerIndex";
import type { PhysicsComparison, PhysicsRunManifest } from "@/lib/physicsAi";

type LedgerTraceMap = Record<string, string[]>;

type Note = {
  id: string;
  timestamp: string;
  title: string;
  hypothesis: string;
  observation: string;
  failure: string;
  followUp: string;
  tags: string[];
  promptCategory: string;
  targetType: string;
  targetId: string;
};

type LineageNode = {
  id: string;
  label: string;
  stage: string;
  status: string;
};

type LedgerWorkbenchProps = {
  traces: LedgerTraceMap;
  reports: string[];
  ledgerEvents?: LedgerEventRecord[];
  imports: Array<{ id: string; sourceMtime?: string | null; health?: string }>;
  smokeLabel: string | null;
  notes: Note[];
  lineageNodes: LineageNode[];
  runtimeSessions: HpcSession[];
  controlHost: { hostname: string | null; nodeRole: "login" | "compute" | "unknown" };
  slurmLogs: string[];
  physicsRuns?: PhysicsRunManifest[];
  physicsComparisons?: PhysicsComparison[];
};

function flattenTraces(traces: LedgerTraceMap) {
  return Object.entries(traces).flatMap(([type, files]) => files.map((file) => ({ type, file })));
}

export function LedgerWorkbench({
  traces,
  reports,
  ledgerEvents = [],
  imports,
  smokeLabel,
  notes,
  lineageNodes,
  runtimeSessions,
  controlHost,
  slurmLogs,
  physicsRuns = [],
  physicsComparisons = [],
}: LedgerWorkbenchProps) {
  const [filter, setFilter] = useState("all");
  const [source, setSource] = useState("all");
  const rows = useMemo(() => flattenTraces(traces), [traces]);
  const filteredRows = rows.filter((row) => (filter === "all" || row.type === filter) && (source === "all" || (source === "smoke" ? row.file.includes("smoke") : !row.file.includes("smoke"))));
  const operationalLedgerEvents = ledgerEvents.filter((event) => event.operational).slice(0, 12);

  return (
    <section className="panel">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">LEDGER WORKBENCH</p>
          <h2>Trace, Artifact, and Memory Browser</h2>
          <p className="subtitle">Filter recent traces, reports, runtime sessions, lineage artifacts, and research notes from one provenance-first room.</p>
        </div>
        <span className="statusPill">{smokeLabel ?? "LIVE MEMORY"}</span>
      </header>

      <div className="filterBar">
        <label className="filterControl">
          <span>Type</span>
          <select value={filter} onChange={(event) => setFilter(event.target.value)}>
            <option value="all">All traces</option>
            {Object.keys(traces).map((type) => <option value={type} key={type}>{type}</option>)}
          </select>
        </label>
        <label className="filterControl">
          <span>Source</span>
          <select value={source} onChange={(event) => setSource(event.target.value)}>
            <option value="all">All sources</option>
            <option value="live">Live traces</option>
            <option value="smoke">Smoke eval provenance</option>
          </select>
        </label>
      </div>

      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Filtered traces</p>
          {filteredRows.length === 0 ? <div className="emptyChart">No traces match the current filters.</div> : (
            <div className="evalResultList">
              {filteredRows.slice(0, 20).map((row) => <p className="mutedLine truncatePath" title={row.file} key={row.file}>{row.type} · {row.file}</p>)}
            </div>
          )}
        </article>
        <article className="modelCard">
          <p className="micro">Operational ledger and runtime sessions</p>
          <div className="evalResultList">
            {operationalLedgerEvents.map((event) => (
              <p className="mutedLine truncatePath" title={event.path ?? event.id} key={event.id}>
                {event.event_type} · {event.title} · {event.domain}
              </p>
            ))}
            <p className="mutedLine">Control host · {controlHost.hostname ?? "unknown"} · {controlHost.nodeRole}</p>
            {runtimeSessions.map((session) => (
              <p className="mutedLine truncatePath" title={`${session.title} · ${session.statusLabel}`} key={session.id}>
                {session.title} · job {session.jobId ?? "unknown"} · {session.node ?? "pending"} · {session.statusLabel}
              </p>
            ))}
            {slurmLogs.map((log) => <p className="mutedLine truncatePath" title={log} key={log}>{log}</p>)}
          </div>
        </article>
      </div>

      <div className="threeColumn">
        <article className="modelCard">
          <p className="micro">Reports / archive</p>
          {reports.length === 0 ? <div className="emptyChart">No archived reports detected.</div> : reports.slice(0, 10).map((report) => (
            <p className="mutedLine truncatePath" title={report} key={report}>{report}</p>
          ))}
        </article>
        <article className="modelCard">
          <p className="micro">Imported runs</p>
          {imports.length === 0 ? <div className="emptyChart">No imported run artifacts.</div> : imports.map((item) => <p className="mutedLine truncatePath" key={item.id}>{item.id} · {item.health ?? "unknown"}</p>)}
        </article>
        <article className="modelCard">
          <p className="micro">Model lineage</p>
          {lineageNodes.map((node) => <p className="mutedLine truncatePath" key={node.id}>{node.label} · {node.stage} · {node.status}</p>)}
        </article>
        <article className="modelCard">
          <p className="micro">Session provenance</p>
          {runtimeSessions.length === 0 ? <div className="emptyChart">No persisted session records yet.</div> : runtimeSessions.map((session) => (
            <p className="mutedLine truncatePath" title={session.workerUrl ?? session.artifactsRoot ?? session.id} key={session.id}>
              {session.experimentName ?? session.title} · {session.scope.replaceAll("_", " ")} · {session.runtimeStateFresh ? "fresh" : "stale"}
            </p>
          ))}
        </article>
        <article className="modelCard">
          <p className="micro">Physics runs</p>
          {physicsRuns.length === 0 ? <div className="emptyChart">No physics run artifacts yet.</div> : physicsRuns.slice(0, 8).map((run) => (
            <p className="mutedLine truncatePath" title={run.experiment_id} key={run.run_id}>
              {run.dataset_id} · {run.experiment_id} · {run.source_type}
            </p>
          ))}
        </article>
        <article className="modelCard">
          <p className="micro">Physics comparisons</p>
          {physicsComparisons.length === 0 ? <div className="emptyChart">No physics comparisons yet.</div> : physicsComparisons.slice(0, 8).map((comparison) => (
            <p className="mutedLine truncatePath" title={comparison.comparison_id} key={comparison.comparison_id}>
              {comparison.dataset_id} · {comparison.comparison_id}
            </p>
          ))}
        </article>
        <article className="modelCard">
          <p className="micro">Research notes</p>
          {notes.length === 0 ? <div className="emptyChart">No notes saved yet.</div> : notes.slice(0, 8).map((note) => <p className="mutedLine truncatePath" title={note.title} key={note.id}>{note.title} · {note.targetType} · {note.promptCategory}</p>)}
        </article>
      </div>
    </section>
  );
}
