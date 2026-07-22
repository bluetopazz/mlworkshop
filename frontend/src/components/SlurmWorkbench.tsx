"use client";

import { useEffect, useMemo, useState } from "react";

import { ActionButton, CodeBlock, StatusBadge } from "@/components/WorkbenchPrimitives";
import { getExperimentDefinition } from "@/lib/experimentRegistry";

type SlurmTemplate = {
  id: string;
  experimentId: string;
  name: string;
  description: string;
  scriptPath: string | null;
  category: string;
  launchMode: string;
  artifacts: string[];
  safeToSubmit: boolean;
  submitMode: "sbatch" | "manual";
  riskNote: string;
  exists: boolean;
  defaults: {
    gpuCount: number;
    memoryGb: number;
    timeLimit: string;
    cpus: number;
    partition: string;
    jobName: string;
    environmentName: string;
  };
};

type ActionState = {
  message: string | null;
  script: string | null;
  status: string | null;
  logs: string[];
};

type ResourceState = {
  gpuCount: number;
  memoryGb: number;
  timeLimit: string;
  cpus: number;
  partition: string;
  jobName: string;
  environmentName: string;
};

const emptyResources: ResourceState = {
  gpuCount: 1,
  memoryGb: 24,
  timeLimit: "00:30:00",
  cpus: 4,
  partition: "",
  jobName: "mlworkshop_job",
  environmentName: "torch-gpu",
};

function resourcePayload(resources: ResourceState) {
  return {
    gpuCount: resources.gpuCount,
    memoryGb: resources.memoryGb,
    timeLimit: resources.timeLimit,
    cpus: resources.cpus,
    partition: resources.partition,
    jobName: resources.jobName,
    environmentName: resources.environmentName,
  };
}

export function SlurmWorkbench({ initialTemplates }: { initialTemplates: SlurmTemplate[] }) {
  const [templates, setTemplates] = useState<SlurmTemplate[]>(initialTemplates);
  const [selected, setSelected] = useState<string>(initialTemplates[0]?.id ?? "");
  const [resources, setResources] = useState<ResourceState>(initialTemplates[0]?.defaults ?? emptyResources);
  const [jobId, setJobId] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [state, setState] = useState<ActionState>({ message: null, script: null, status: null, logs: [] });

  useEffect(() => {
    fetch("/api/slurm")
      .then((response) => response.json())
      .then((payload) => {
        if (Array.isArray(payload.templates)) setTemplates(payload.templates);
      })
      .catch(() => undefined);
  }, []);

  const template = useMemo(() => templates.find((item) => item.id === selected), [selected, templates]);
  const experiment = useMemo(() => getExperimentDefinition(template?.experimentId), [template?.experimentId]);

  async function run(action: string) {
    setBusy(action);
    try {
      const response = await fetch("/api/slurm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action,
          templateId: selected,
          jobId,
          ...resourcePayload(resources),
        }),
      });
      const payload = await response.json();
      if (action === "render") {
        setState({
          message: payload.error ?? payload.template?.riskNote ?? null,
          script: payload.script ?? null,
          status: payload.resources ? `Resources: ${payload.resources.gpuCount} GPU · ${payload.resources.cpus} CPU · ${payload.resources.memoryGb}G · ${payload.resources.timeLimit}` : null,
          logs: [],
        });
      } else if (action === "submit") {
        setJobId(payload.jobId ?? "");
        setState({
          message: payload.ok ? `Submitted job ${payload.jobId ?? "unknown"}` : payload.error ?? "Submission failed.",
          script: payload.script ?? null,
          status: payload.stdout ?? null,
          logs: [],
        });
      } else if (action === "status") {
        setState({
          message: payload.ok ? `Status fetched for ${jobId}` : payload.error ?? "Status lookup failed.",
          script: null,
          status: payload.squeue || payload.sacct || null,
          logs: [],
        });
      } else if (action === "logs") {
        setState({
          message: payload.ok ? `Read ${payload.files?.length ?? 0} log file(s) for ${jobId}` : payload.error ?? "No logs found.",
          script: null,
          status: null,
          logs: Array.isArray(payload.files) ? payload.files.flatMap((file: { path: string; lastLines: string[] }) => [`# ${file.path}`, ...file.lastLines]) : [],
        });
      }
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="panel" id="slurm-control">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">HPC JOB LAUNCHER</p>
          <h2>Explicit Slurm Request Surface</h2>
          <p className="subtitle">Preview the exact job request, then submit approved templates with bounded resource controls. No arbitrary shell execution is exposed through the cockpit.</p>
        </div>
        <span className="statusPill">EXPLICIT ONLY</span>
      </header>
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Launcher Controls</p>
          <select className="evalTextInput" value={selected} onChange={(event) => {
            const next = templates.find((item) => item.id === event.target.value);
            setSelected(event.target.value);
            if (next) setResources(next.defaults);
            setState({ message: null, script: null, status: null, logs: [] });
          }}>
            {templates.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}
          </select>
          {template ? (
            <>
              <p>{template.description}</p>
              <p className="warningText">{template.riskNote}</p>
              {experiment ? (
                <dl className="detailList compactDetailList">
                  <div><dt>Experiment</dt><dd>{experiment.name}</dd></div>
                  <div><dt>Domain</dt><dd>{experiment.domain}</dd></div>
                  <div><dt>Launch mode</dt><dd>{template.launchMode.replaceAll("_", " ")}</dd></div>
                </dl>
              ) : null}
              <div className="slurmMetaRow">
                <StatusBadge tone={template.safeToSubmit ? "ok" : "warn"}>{template.submitMode}</StatusBadge>
                <StatusBadge tone="default">{template.exists ? "template present" : "manual render"}</StatusBadge>
              </div>
              <p className="mutedLine" title={template.scriptPath ?? "manual command preview"}>
                Template: {template.scriptPath ?? "manual interactive command"}
              </p>
              <div className="launcherGrid">
                <label className="evalControl">
                  <span>GPUs</span>
                  <input type="number" min={0} value={resources.gpuCount} onChange={(event) => setResources((prev) => ({ ...prev, gpuCount: Number(event.target.value) || 0 }))} />
                  <strong>{resources.gpuCount}</strong>
                </label>
                <label className="evalControl">
                  <span>Memory</span>
                  <input type="number" min={1} value={resources.memoryGb} onChange={(event) => setResources((prev) => ({ ...prev, memoryGb: Number(event.target.value) || 1 }))} />
                  <strong>{resources.memoryGb}G</strong>
                </label>
                <label className="evalControl">
                  <span>CPUs</span>
                  <input type="number" min={1} value={resources.cpus} onChange={(event) => setResources((prev) => ({ ...prev, cpus: Number(event.target.value) || 1 }))} />
                  <strong>{resources.cpus}</strong>
                </label>
                <label className="evalControl launcherTextControl">
                  <span>Time</span>
                  <input type="text" value={resources.timeLimit} onChange={(event) => setResources((prev) => ({ ...prev, timeLimit: event.target.value }))} />
                  <strong>{resources.timeLimit}</strong>
                </label>
              </div>
              <input className="evalTextInput" placeholder="Partition (optional)" value={resources.partition} onChange={(event) => setResources((prev) => ({ ...prev, partition: event.target.value }))} />
              <input className="evalTextInput" placeholder="Job name" value={resources.jobName} onChange={(event) => setResources((prev) => ({ ...prev, jobName: event.target.value }))} />
              <input className="evalTextInput" placeholder="Environment name" value={resources.environmentName} onChange={(event) => setResources((prev) => ({ ...prev, environmentName: event.target.value }))} />
            </>
          ) : null}
          <div className="evalButtonRow">
            <ActionButton type="button" tone="secondary" disabled={!selected || busy !== null} busy={busy === "render"} onClick={() => run("render")}>
              {busy === "render" ? "Rendering..." : "Dry run / render script"}
            </ActionButton>
            <ActionButton type="button" disabled={!selected || busy !== null || template?.submitMode !== "sbatch"} busy={busy === "submit"} onClick={() => run("submit")}>
              {busy === "submit" ? "Submitting..." : template?.submitMode === "sbatch" ? "Submit job" : "Manual only"}
            </ActionButton>
          </div>
          <p className="mutedLine">This requests cluster resources. It does not modify checkpoints.</p>
          {template?.submitMode !== "sbatch" ? <p className="mutedLine">Interactive GPU sessions are preview-only here. Run the rendered `srun --pty` command manually.</p> : null}
          {state.message ? <p className="warningText">{state.message}</p> : null}
          {state.status ? <CodeBlock>{state.status}</CodeBlock> : null}
        </article>
        <article className="modelCard">
          <p className="micro">Rendered Request</p>
          {state.script ? <CodeBlock>{state.script}</CodeBlock> : <div className="emptyChart">Render a template to inspect the exact Slurm script or interactive command before submission.</div>}
          <div className="jobInspector">
            <p className="micro">Submitted Job Inspector</p>
            <input className="evalTextInput" placeholder="Job ID" value={jobId} onChange={(event) => setJobId(event.target.value)} />
            <div className="evalButtonRow">
              <ActionButton type="button" tone="ghost" disabled={!jobId || busy !== null} busy={busy === "status"} onClick={() => run("status")}>
                {busy === "status" ? "Loading..." : "Show status"}
              </ActionButton>
              <ActionButton type="button" tone="ghost" disabled={!jobId || busy !== null} busy={busy === "logs"} onClick={() => run("logs")}>
                {busy === "logs" ? "Reading..." : "Show logs"}
              </ActionButton>
            </div>
            {state.logs.length > 0 ? <CodeBlock>{state.logs.join("\n")}</CodeBlock> : null}
          </div>
        </article>
      </div>
    </section>
  );
}
