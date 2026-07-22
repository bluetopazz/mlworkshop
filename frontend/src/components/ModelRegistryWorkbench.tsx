"use client";

import { useState } from "react";

type RegistryEntry = {
  id: string;
  label: string;
  stage: string;
  checkpointPath: string | null;
  tokenizerPath: string | null;
  configPath: string | null;
  step: number | null;
  evalStatus: string;
  serverCompatible: boolean;
  notes: string[];
  metrics: {
    generationTraces: number;
    nextTokenTraces: number;
    clozeRuns: number;
    sentenceSuites: number;
  };
  status: "available" | "planned";
  parentId?: string | null;
  dataset?: string | null;
  hyperparameters?: string[];
  evalScore?: string | null;
};

type LineageNode = {
  id: string;
  label: string;
  stage: string;
  status: string;
  parentId: string | null;
  notes: string[];
};

export function ModelRegistryWorkbench({
  entries,
  activeModelId,
  lineage,
}: {
  entries: RegistryEntry[];
  activeModelId: string;
  lineage?: { nodes: LineageNode[] };
}) {
  const [selected, setSelected] = useState<string>(activeModelId);
  const [compareTarget, setCompareTarget] = useState<string>(entries.find((item) => item.id !== activeModelId)?.id ?? activeModelId);
  const [comparePrompt, setComparePrompt] = useState("Explain why the sky is blue.");
  const entry = entries.find((item) => item.id === selected) ?? entries[0];
  const compareEntry = entries.find((item) => item.id === compareTarget) ?? null;

  return (
    <section className="panel" id="model-registry">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">MODEL REGISTRY</p>
          <h2>Base and Future Post-Training Slots</h2>
          <p className="subtitle">Track checkpoint lineage, compatibility, traces, and evaluation status across base and future imported models.</p>
        </div>
        <span className="statusPill">{entry?.status?.toUpperCase() ?? "REGISTRY"}</span>
      </header>
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Model Selector</p>
          <select className="evalTextInput" value={selected} onChange={(event) => setSelected(event.target.value)}>
            {entries.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}
          </select>
          <div className="metricGrid evalDashboardMetrics">
            {entries.map((item) => (
              <div className="metricTile" key={item.id}>
                <span>{item.label}</span>
                <strong>{item.status === "available" ? "ready" : "planned"}</strong>
              </div>
            ))}
          </div>
        </article>
        {entry ? (
          <article className="modelCard">
            <p className="micro">{entry.label}</p>
            <h3>{entry.id}</h3>
            <dl className="compactDetails">
              <div><dt>Stage</dt><dd>{entry.stage}</dd></div>
              <div><dt>Checkpoint</dt><dd>{entry.checkpointPath ?? "Not registered"}</dd></div>
              <div><dt>Tokenizer</dt><dd>{entry.tokenizerPath ?? "Not registered"}</dd></div>
              <div><dt>Config</dt><dd>{entry.configPath ?? "Not registered"}</dd></div>
              <div><dt>Step</dt><dd>{entry.step ?? "Unavailable"}</dd></div>
              <div><dt>Eval status</dt><dd>{entry.evalStatus}</dd></div>
              <div><dt>Eval score</dt><dd>{entry.evalScore ?? "Unavailable"}</dd></div>
              <div><dt>Server compatible</dt><dd>{String(entry.serverCompatible)}</dd></div>
              <div><dt>Parent</dt><dd>{entry.parentId ?? "root"}</dd></div>
              <div><dt>Dataset</dt><dd>{entry.dataset ?? "Not registered"}</dd></div>
              <div><dt>Generation traces</dt><dd>{entry.metrics.generationTraces}</dd></div>
              <div><dt>Next-token traces</dt><dd>{entry.metrics.nextTokenTraces}</dd></div>
            </dl>
            {entry.hyperparameters?.length ? <p className="mutedLine">Hyperparameters: {entry.hyperparameters.join(" · ")}</p> : null}
            {entry.notes.map((note) => <p className="mutedLine" key={note}>{note}</p>)}
          </article>
        ) : null}
      </div>

      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Compare Mode</p>
          <input className="evalTextInput" value={comparePrompt} onChange={(event) => setComparePrompt(event.target.value)} />
          <div className="twoColumn compactSplit">
            <select className="evalTextInput" value={selected} onChange={(event) => setSelected(event.target.value)}>
              {entries.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}
            </select>
            <select className="evalTextInput" value={compareTarget} onChange={(event) => setCompareTarget(event.target.value)}>
              {entries.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}
            </select>
          </div>
          <div className="comparisonGrid">
            <article className="evalResultCard">
              <p className="micro">Model A</p>
              <h3>{entry?.label ?? "Unknown"}</h3>
              <p className="mutedLine">{comparePrompt}</p>
              <p className="mutedLine">{entry?.status === "available" ? "Ready for live comparison." : "Not yet registered."}</p>
            </article>
            <article className="evalResultCard">
              <p className="micro">Model B</p>
              <h3>{compareEntry?.label ?? "Unknown"}</h3>
              <p className="mutedLine">{comparePrompt}</p>
              <p className="mutedLine">{compareEntry?.status === "available" && compareEntry.id !== entry?.id ? "Second live model comparison can run once a second compatible server is registered." : "Future model slot only; no fake comparison shown."}</p>
            </article>
          </div>
        </article>
        <article className="modelCard">
          <p className="micro">Model Lineage</p>
          {lineage?.nodes?.length ? (
            <div className="lineageList">
              {lineage.nodes.map((node) => (
                <article className="evalResultCard" key={node.id}>
                  <div className="cardTop">
                    <div>
                      <p className="micro">{node.stage}</p>
                      <h3>{node.label}</h3>
                    </div>
                    <span className={`badge ${node.status === "active" ? "model-ok" : "model-warn"}`}>{node.status}</span>
                  </div>
                  <p className="mutedLine">Parent: {node.parentId ?? "root"}</p>
                  {node.notes[0] ? <p className="mutedLine">{node.notes[0]}</p> : null}
                </article>
              ))}
            </div>
          ) : <div className="emptyChart">No lineage graph available.</div>}
        </article>
      </div>
    </section>
  );
}
