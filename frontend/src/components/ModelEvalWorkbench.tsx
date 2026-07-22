"use client";

import { useEffect, useMemo, useState } from "react";

import type { ModelArtifactSummary } from "@/lib/modelArtifacts";

type EvalConfig = {
  temperature: number;
  topK: number;
  topP: number;
  maxNewTokens: number;
  seed: number;
  repetitionPenalty: number;
  deterministic: boolean;
};

type EvalRecord = {
  id?: string;
  timestamp?: string;
  test_type?: string;
  testType?: string;
  status?: string;
  prompt?: string;
  expected_answer?: string | null;
  expectedAnswer?: string | null;
  generated_output?: string | null;
  generatedOutput?: string | null;
  top_tokens?: TokenPrediction[];
  topTokens?: TokenPrediction[];
  inference_config?: Record<string, unknown>;
  latency_ms?: number | null;
  latencyMs?: number | null;
  warnings?: string[];
  errors?: string[];
  metadata?: Record<string, unknown>;
  source?: string;
  sourceLabel?: string;
  runtime_source?: string;
};

type TokenPrediction = {
  rank?: number;
  token_id?: number;
  tokenId?: number;
  piece?: string;
  decoded?: string;
  probability?: number;
  log_probability?: number;
};

type ResultsSummary = {
  total_traces?: number;
  generation_count?: number;
  next_token_count?: number;
  cloze_count?: number;
  sentence_suite_count?: number;
  failure_count?: number;
};

type ResultsPayload = {
  results?: EvalRecord[];
  snapshot_records?: EvalRecord[];
  summary?: ResultsSummary;
};

type EvalSuiteRun = {
  status?: string;
  count?: number;
  results?: EvalRecord[];
  summary?: Record<string, unknown>;
  source?: string;
  sourceLabel?: string;
  timestamp?: string;
  warnings?: string[];
  errors?: string[];
};

const sentencePrompts = [
  "The sun rose over the",
  "In the middle of the night, she",
  "The scientist opened the notebook and",
  "A machine learning model learns by",
  "The city was quiet because",
];

const clozeCases = [
  ["The capital of France is", "Paris"],
  ["The opposite of hot is", "cold"],
  ["A dog says", "bark"],
  ["The sky is blue and grass is", "green"],
  ["At night, the moon is in the", "sky"],
  ["Two plus two equals", "four"],
];

function compactNumber(value: unknown, digits = 3) {
  return typeof value === "number" && Number.isFinite(value)
    ? new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value)
    : "Unavailable";
}

function asTokens(record: EvalRecord | null): TokenPrediction[] {
  if (!record) return [];
  const direct = record.top_tokens ?? record.topTokens;
  if (Array.isArray(direct) && direct.length > 0) return direct;
  const metadataTokens = record.metadata?.top_tokens ?? record.metadata?.topTokens;
  return Array.isArray(metadataTokens) ? metadataTokens as TokenPrediction[] : [];
}

function generatedText(record: EvalRecord | null) {
  if (!record) return "";
  return record.generated_output ?? record.generatedOutput ?? "";
}

function sourceText(record: EvalRecord | null) {
  return record?.sourceLabel ?? (record?.source === "slurm_artifact" ? "Latest Slurm artifact" : record?.source === "live" ? "Live API result" : "Unavailable");
}

function suiteSourceText(run: EvalSuiteRun | null) {
  return run?.sourceLabel ?? (run?.source === "slurm_artifact" ? "Latest Slurm artifact" : run?.source === "live" ? "LIVE GPU" : "Unavailable");
}

function expectedText(record: EvalRecord) {
  return record.expected_answer ?? record.expectedAnswer ?? "";
}

function latencyText(record: EvalRecord | null) {
  const value = record?.latency_ms ?? record?.latencyMs;
  return typeof value === "number" ? `${Math.round(value)} ms` : "Unavailable";
}

function resultTimestamp(record: EvalRecord | null) {
  return record?.timestamp ?? "Unavailable";
}

function revealChunks(text: string) {
  return text.split(/(\s+)/).filter((chunk) => chunk.length > 0);
}

function statusTone(status: string | undefined) {
  if (status === "ok" || status === "ready") return "model-ok";
  if (status === "error" || status === "blocked" || status === "unavailable") return "model-risk";
  return "model-warn";
}

function modelCfgNumber(summary: ModelArtifactSummary, key: string) {
  const value = summary.artifacts[0]?.modelCfg?.[key];
  return typeof value === "number" ? value : null;
}

async function postEval(path: string, body: Record<string, unknown> = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok || !payload.ok) {
    throw new Error(payload.error ?? payload.result?.errors?.[0] ?? "Evaluation request failed.");
  }
  return payload.result;
}

function EvalState({ record }: { record: EvalRecord | null }) {
  if (!record) return null;
  const warnings = record.warnings ?? [];
  const errors = record.errors ?? [];
  if (warnings.length > 0) {
    return (
      <div className="evalUnavailable">
        <strong>{record.source === "slurm_artifact" ? "Snapshot result" : "Runtime note"}</strong>
        <p>{warnings[0]}</p>
      </div>
    );
  }
  if (record.status === "unavailable") {
    return (
      <div className="evalUnavailable">
        <strong>Unavailable</strong>
        <p>{warnings[0] ?? "This evaluation path is not ready."}</p>
      </div>
    );
  }
  if (record.status === "error") {
    return (
      <div className="evalUnavailable">
        <strong>Error</strong>
        <p>{errors[0] ?? "Evaluation failed."}</p>
      </div>
    );
  }
  return null;
}

function ProbabilityBars({ tokens }: { tokens: TokenPrediction[] }) {
  const valid = tokens.filter((token) => typeof token.probability === "number" && Number.isFinite(token.probability));
  if (valid.length === 0) {
    return (
      <div className="emptyChart">
        No token probabilities available.
      </div>
    );
  }
  const max = Math.max(...valid.map((token) => token.probability ?? 0), 1e-9);
  return (
    <div className="probabilityList">
      {valid.slice(0, 20).map((token, index) => {
        const probability = token.probability ?? 0;
        return (
          <div className="probabilityRow" key={`${token.token_id ?? token.tokenId}-${index}`}>
            <div>
              <span>{token.rank ?? index + 1}</span>
              <strong>{token.decoded || token.piece || "[empty]"}</strong>
              <code>{token.piece ?? "piece unavailable"} · id {token.token_id ?? token.tokenId ?? "?"}</code>
            </div>
            <div className="probabilityTrack">
              <i style={{ width: `${Math.max(4, (probability / max) * 100)}%` }} />
            </div>
            <em>{(probability * 100).toFixed(2)}%</em>
          </div>
        );
      })}
    </div>
  );
}

function ConfigControl({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="evalControl">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
      <strong>{value}</strong>
    </label>
  );
}

function OutputSkeleton() {
  return (
    <div className="streamingShell" aria-hidden="true">
      <div className="streamingLine shimmerBlock" />
      <div className="streamingLine shimmerBlock short" />
      <div className="streamingLine shimmerBlock" />
    </div>
  );
}

function SuiteState({ run }: { run: EvalSuiteRun | null }) {
  if (!run) return null;
  const warnings = run.warnings ?? [];
  const errors = run.errors ?? [];
  if (errors.length > 0) {
    return (
      <div className="evalUnavailable">
        <strong>Error</strong>
        <p>{errors[0]}</p>
      </div>
    );
  }
  if (warnings.length > 0) {
    return (
      <div className="evalUnavailable">
        <strong>Runtime note</strong>
        <p>{warnings[0]}</p>
      </div>
    );
  }
  return null;
}

function ResultCard({ record }: { record: EvalRecord }) {
  const tokens = asTokens(record);
  const heuristics = record.metadata?.heuristics as Record<string, unknown> | undefined;
  return (
    <article className="evalResultCard">
      <div className="cardTop">
        <div>
          <p className="micro">{record.test_type ?? record.testType ?? "eval"}</p>
          <h3>{record.prompt || "Untitled evaluation"}</h3>
        </div>
        <span className={`badge ${statusTone(record.status)}`}>{record.status ?? "unknown"}</span>
      </div>
      {expectedText(record) ? <p className="mutedLine">Expected: {expectedText(record)}</p> : null}
      {generatedText(record) ? <pre className="evalOutput">{generatedText(record)}</pre> : null}
      {tokens.length ? <ProbabilityBars tokens={tokens.slice(0, 5)} /> : null}
      <dl className="compactDetails">
        <div><dt>Latency</dt><dd>{latencyText(record)}</dd></div>
        <div><dt>Timestamp</dt><dd>{record.timestamp ?? "Unavailable"}</dd></div>
        <div><dt>Source</dt><dd>{sourceText(record)}</dd></div>
        {typeof record.metadata?.confidence === "number" ? <div><dt>Confidence</dt><dd>{compactNumber(Number(record.metadata.confidence) * 100)}%</dd></div> : null}
        {typeof record.metadata?.top_1_margin === "number" ? <div><dt>Top-1 margin</dt><dd>{compactNumber(Number(record.metadata.top_1_margin) * 100)}%</dd></div> : null}
        {typeof heuristics?.word_count === "number" ? <div><dt>Length</dt><dd>{compactNumber(heuristics.word_count, 0)} words</dd></div> : null}
        {typeof heuristics?.repetition_score === "number" ? <div><dt>Repetition</dt><dd>{compactNumber(Number(heuristics.repetition_score) * 100)}%</dd></div> : null}
        {typeof heuristics?.termination_quality === "string" ? <div><dt>Termination</dt><dd>{String(heuristics.termination_quality)}</dd></div> : null}
      </dl>
    </article>
  );
}

export function ModelEvalWorkbench({
  summary,
  initialRuntime,
  initialResults,
  focus = "all",
}: {
  summary: ModelArtifactSummary;
  initialRuntime: Record<string, unknown> | null;
  initialResults: ResultsPayload | null;
  focus?: "all" | "playground" | "evals";
}) {
  const artifact = summary.artifacts[0];
  const [config, setConfig] = useState<EvalConfig>({
    temperature: 0.8,
    topK: 20,
    topP: 0.95,
    maxNewTokens: 48,
    seed: 42,
    repetitionPenalty: 1,
    deterministic: false,
  });
  const [runtime, setRuntime] = useState<Record<string, unknown> | null>(initialRuntime);
  const [prompt, setPrompt] = useState("The scientist opened the notebook and");
  const [expected, setExpected] = useState("");
  const [nextPrompt, setNextPrompt] = useState("Paris is the capital of");
  const [generation, setGeneration] = useState<EvalRecord | null>(null);
  const [nextTokenResult, setNextTokenResult] = useState<EvalRecord | null>(null);
  const [sentenceSuiteRun, setSentenceSuiteRun] = useState<EvalSuiteRun | null>(null);
  const [clozeSuiteRun, setClozeSuiteRun] = useState<EvalSuiteRun | null>(null);
  const [savedResults, setSavedResults] = useState<EvalRecord[]>(initialResults?.results ?? []);
  const [snapshotResults, setSnapshotResults] = useState<EvalRecord[]>(initialResults?.snapshot_records ?? []);
  const [resultsSummary, setResultsSummary] = useState<ResultsSummary>(initialResults?.summary ?? {});
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [animatedGeneration, setAnimatedGeneration] = useState("");
  const [generationAnimating, setGenerationAnimating] = useState(false);
  const [reduceMotion, setReduceMotion] = useState(false);

  const requestConfig = useMemo(() => ({
    temperature: config.temperature,
    top_k: config.topK,
    top_p: config.topP,
    max_new_tokens: config.maxNewTokens,
    seed: config.seed,
    repetition_penalty: config.repetitionPenalty,
    deterministic: config.deterministic,
  }), [config]);

  async function refreshSaved() {
    const [resultsResponse, statusResponse] = await Promise.all([
      fetch("/api/model-eval/results"),
      fetch("/api/model-eval/status"),
    ]);
    const resultsPayload = await resultsResponse.json();
    const statusPayload = await statusResponse.json();
    setSavedResults(resultsPayload.result?.results ?? []);
    setSnapshotResults(resultsPayload.result?.snapshot_records ?? []);
    setResultsSummary(resultsPayload.result?.summary ?? {});
    setRuntime(statusPayload.result ?? null);
  }

  useEffect(() => {
    if (typeof window === "undefined") return;
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const apply = () => setReduceMotion(media.matches);
    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch("/api/model-eval/status").then((response) => response.json()),
      fetch("/api/model-eval/results").then((response) => response.json()),
    ])
      .then(([statusPayload, resultsPayload]) => {
        if (!active) return;
        setRuntime(statusPayload.result ?? null);
        setSavedResults(resultsPayload.result?.results ?? []);
        setSnapshotResults(resultsPayload.result?.snapshot_records ?? []);
        setResultsSummary(resultsPayload.result?.summary ?? {});
      })
      .catch(() => {
        if (!active) return;
        setError("Model eval bootstrap fetch failed. Showing the last server-rendered status snapshot.");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const output = generatedText(generation);
    if (!output) {
      const frame = window.requestAnimationFrame(() => {
        setAnimatedGeneration("");
        setGenerationAnimating(false);
      });
      return () => window.cancelAnimationFrame(frame);
    }
    if (reduceMotion) {
      const frame = window.requestAnimationFrame(() => {
        setAnimatedGeneration(output);
        setGenerationAnimating(false);
      });
      return () => window.cancelAnimationFrame(frame);
    }

    let timer = 0;
    const frame = window.requestAnimationFrame(() => {
      const chunks = revealChunks(output);
      setAnimatedGeneration("");
      setGenerationAnimating(true);
      let cursor = 0;
      timer = window.setInterval(() => {
        cursor += 1;
        const next = chunks.slice(0, cursor).join("");
        setAnimatedGeneration(next);
        if (cursor >= chunks.length) {
          window.clearInterval(timer);
          setGenerationAnimating(false);
        }
      }, 28);
    });
    return () => {
      window.cancelAnimationFrame(frame);
      if (timer) window.clearInterval(timer);
    };
  }, [generation, reduceMotion]);

  const canonicalSource = String(runtime?.source_label ?? runtime?.sourceLabel ?? "Not yet run");
  const runtimeHealth = runtime?.health && typeof runtime.health === "object"
    ? runtime.health as Record<string, unknown>
    : null;
  const queueDepth = runtimeHealth?.queue_depth ?? runtime?.queue_depth;
  const totalTraces = resultsSummary.total_traces ?? savedResults.length;
  const generationCount = resultsSummary.generation_count ?? savedResults.filter((item) => (item.test_type ?? item.testType) === "generation").length;
  const nextTokenCount = resultsSummary.next_token_count ?? savedResults.filter((item) => (item.test_type ?? item.testType) === "next_token").length;
  const clozeCount = resultsSummary.cloze_count ?? savedResults.filter((item) => (item.test_type ?? item.testType) === "cloze").length;
  const sentenceSuiteCount = resultsSummary.sentence_suite_count ?? savedResults.filter((item) => (item.test_type ?? item.testType) === "sentence_suite").length;
  const failureCount = resultsSummary.failure_count ?? savedResults.filter((item) => item.status !== "ok").length;
  const showPlayground = focus === "all" || focus === "playground";
  const showTokenInspector = focus === "all" || focus === "playground" || focus === "evals";
  const showEvals = focus === "all" || focus === "evals";
  const showDashboard = focus === "all" || focus === "evals";

  async function runAction(name: string, callback: () => Promise<void>) {
    setBusy(name);
    setError(null);
    setSuccessMessage(null);
    try {
      await callback();
      await refreshSaved();
      setSuccessMessage(`${name} completed.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation action failed.");
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="panel" id="eval-workbench">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">MODEL EVALUATION WORKSUITE</p>
          <h2>Intelligence Engineering Bench</h2>
          <p className="subtitle">
            Controlled generation, next-token inspection, cloze tests, sentence probes, probability views, and saved behavior traces for the imported base model.
          </p>
        </div>
        <span className={`statusPill ${statusTone(String(runtime?.status ?? artifact?.evalStatus ?? "unknown"))}`}>{canonicalSource}</span>
      </header>

      <div className="evalWorkbenchGrid">
        <article className="modelCard evalControlPanel">
          <p className="micro">Model Control Panel</p>
          <dl className="compactDetails">
            <div><dt>Checkpoint</dt><dd>{artifact?.path ?? "Unavailable"}</dd></div>
            <div><dt>Step</dt><dd>{compactNumber(artifact?.step, 0)}</dd></div>
            <div><dt>Tokenizer</dt><dd>{String(runtime?.tokenizer_status ?? artifact?.tokenizerStatus ?? "unknown")}</dd></div>
            <div><dt>Runtime</dt><dd>{String(runtime?.runtime_note ?? "Next API + Python CLI")}</dd></div>
            <div><dt>Context</dt><dd>{compactNumber(runtime?.context_length ?? modelCfgNumber(summary, "max_seq_len"), 0)}</dd></div>
            <div><dt>Metadata</dt><dd>{String(runtime?.metadata_ready ?? false)}</dd></div>
            <div><dt>Tokenizer ready</dt><dd>{String(runtime?.tokenizer_ready ?? false)}</dd></div>
            <div><dt>Torch ready</dt><dd>{String(runtime?.torch_available ?? false)}</dd></div>
            <div><dt>Loadable</dt><dd>{String(runtime?.checkpoint_loadable ?? false)}</dd></div>
            <div><dt>Generation ready</dt><dd>{String(runtime?.generation_ready ?? false)}</dd></div>
            <div><dt>Source</dt><dd>{canonicalSource}</dd></div>
            <div><dt>Step</dt><dd>{compactNumber(runtime?.checkpoint_step ?? artifact?.step, 0)}</dd></div>
            <div><dt>Device</dt><dd>{String(runtime?.device ?? "Unavailable")}</dd></div>
            <div><dt>Server</dt><dd>{String(runtime?.server_url ?? "Unavailable")}</dd></div>
            <div><dt>Queue</dt><dd>{compactNumber(queueDepth, 0)}</dd></div>
          </dl>
          <div className="evalControls">
            <ConfigControl label="Temperature" value={config.temperature} min={0.05} max={2} step={0.05} onChange={(value) => setConfig((prev) => ({ ...prev, temperature: value }))} />
            <ConfigControl label="Top K" value={config.topK} min={1} max={100} step={1} onChange={(value) => setConfig((prev) => ({ ...prev, topK: value }))} />
            <ConfigControl label="Top P" value={config.topP} min={0.05} max={1} step={0.01} onChange={(value) => setConfig((prev) => ({ ...prev, topP: value }))} />
            <ConfigControl label="Max Tokens" value={config.maxNewTokens} min={1} max={128} step={1} onChange={(value) => setConfig((prev) => ({ ...prev, maxNewTokens: value }))} />
            <ConfigControl label="Seed" value={config.seed} min={0} max={9999} step={1} onChange={(value) => setConfig((prev) => ({ ...prev, seed: value }))} />
            <ConfigControl label="Repetition" value={config.repetitionPenalty} min={0.5} max={2} step={0.05} onChange={(value) => setConfig((prev) => ({ ...prev, repetitionPenalty: value }))} />
            <label className="toggleControl">
              <input type="checkbox" checked={config.deterministic} onChange={(event) => setConfig((prev) => ({ ...prev, deterministic: event.target.checked }))} />
              <span>Deterministic decoding</span>
            </label>
          </div>
          {(runtime?.warnings as string[] | undefined)?.map((warning) => <p className="warningText" key={warning}>{warning}</p>)}
          {typeof runtime?.server_url === "string" ? <p className="mutedLine">Live runtime: {runtime.server_url}</p> : null}
          {typeof runtime?.runtime_state_path === "string" ? <p className="mutedLine">Runtime state: {runtime.runtime_state_path}</p> : null}
          {typeof runtime?.slurm_command === "string" ? <p className="mutedLine">Start/refresh command: {runtime.slurm_command}</p> : null}
        </article>

        {showPlayground ? (
          <article className="modelCard evalLabPanel">
            <p className="micro">Free Generation Lab</p>
            <textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={5} />
            <div className="evalButtonRow">
              <button type="button" disabled={busy !== null} onClick={() => runAction("generate", async () => {
                setGeneration(null);
                setAnimatedGeneration("");
                setGeneration(await postEval("/api/model-eval/generate", { prompt, config: requestConfig, save: true }));
              })}>
                {busy === "generate" ? "Generating..." : "Generate"}
              </button>
              <button type="button" disabled={busy !== null} onClick={() => setConfig((prev) => ({ ...prev, seed: prev.seed + 1 }))}>New seed</button>
              <button type="button" disabled={!generationAnimating} onClick={() => {
                setAnimatedGeneration(generatedText(generation));
                setGenerationAnimating(false);
              }}>Stop animation</button>
              <button type="button" disabled={!generation || busy !== null} onClick={() => runAction("save-generation", async () => { await postEval("/api/model-eval/results", { record: generation }); })}>Save trace</button>
              <button
                type="button"
                disabled={!generatedText(generation)}
                onClick={async () => {
                  if (!generatedText(generation) || typeof navigator === "undefined" || !navigator.clipboard) return;
                  await navigator.clipboard.writeText(generatedText(generation));
                  setSuccessMessage("generation copied.");
                }}
              >
                Copy output
              </button>
            </div>
            <EvalState record={generation} />
            {busy === "generate" ? <OutputSkeleton /> : null}
            {generatedText(generation) ? (
              <div className="streamingShell">
                <div className="streamingMeta">
                  <span className="badge model-ok">{sourceText(generation)}</span>
                  <span className="badge model-warn">{reduceMotion ? "Reduced motion" : "Animated after complete response"}</span>
                  <span className="badge model-ok">{latencyText(generation)}</span>
                  <span className="badge model-warn">{compactNumber(generation?.metadata?.token_count, 0)} tokens</span>
                </div>
                <pre className={`evalOutput ${generationAnimating ? "streamingActive" : ""}`}>{animatedGeneration}{generationAnimating ? <span className="streamingCursor" aria-hidden="true" /> : null}</pre>
              </div>
            ) : null}
            {generation ? (
              <dl className="compactDetails">
                <div><dt>Latency</dt><dd>{latencyText(generation)}</dd></div>
                <div><dt>Generated tokens</dt><dd>{compactNumber(generation.metadata?.token_count, 0)}</dd></div>
                <div><dt>Checkpoint step</dt><dd>{compactNumber(generation.metadata?.checkpoint_step, 0)}</dd></div>
                <div><dt>Timestamp</dt><dd>{resultTimestamp(generation)}</dd></div>
                <div><dt>Config</dt><dd>{JSON.stringify(requestConfig)}</dd></div>
                <div><dt>Source</dt><dd>{sourceText(generation)}</dd></div>
                <div><dt>Display</dt><dd>{reduceMotion ? "Immediate render" : "Animated after complete response"}</dd></div>
              </dl>
            ) : null}
          </article>
        ) : null}
      </div>

      {showTokenInspector || showEvals ? (
        <div className="evalWorkbenchGrid twoUp">
          {showTokenInspector ? (
            <article className="modelCard">
          <p className="micro">Next Token Inspector</p>
          <textarea value={nextPrompt} onChange={(event) => setNextPrompt(event.target.value)} rows={3} />
          <input className="evalTextInput" placeholder="Optional expected next token" value={expected} onChange={(event) => setExpected(event.target.value)} />
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("next-token", async () => setNextTokenResult(await postEval("/api/model-eval/next-token", { prompt: nextPrompt, expected, config: requestConfig, save: true })))}>
              {busy === "next-token" ? "Inspecting..." : "Inspect next token"}
            </button>
            <button type="button" disabled={!nextTokenResult || busy !== null} onClick={() => runAction("save-token", async () => { await postEval("/api/model-eval/results", { record: nextTokenResult }); })}>Save trace</button>
          </div>
          <EvalState record={nextTokenResult} />
          {nextTokenResult?.metadata ? (
            <div className="nextTokenHero">
              <div className="metricTile">
                <span>Entropy</span>
                <strong>{compactNumber(nextTokenResult.metadata.entropy)}</strong>
              </div>
              <div className="metricTile">
                <span>Confidence</span>
                <strong>{compactNumber(Number(nextTokenResult.metadata.confidence) * 100)}%</strong>
              </div>
              <div className="metricTile">
                <span>Top-1 margin</span>
                <strong>{compactNumber(Number(nextTokenResult.metadata.top_1_margin) * 100)}%</strong>
              </div>
            </div>
          ) : null}
          <ProbabilityBars tokens={asTokens(nextTokenResult)} />
          {nextTokenResult?.metadata ? (
            <dl className="compactDetails">
              <div><dt>Entropy</dt><dd>{compactNumber(nextTokenResult.metadata.entropy)}</dd></div>
              <div><dt>Confidence</dt><dd>{compactNumber(Number(nextTokenResult.metadata.confidence) * 100)}%</dd></div>
              <div><dt>Top-1 margin</dt><dd>{compactNumber(Number(nextTokenResult.metadata.top_1_margin) * 100)}%</dd></div>
              <div><dt>Exact / partial</dt><dd>{String(nextTokenResult.metadata.exact_match ?? false)} / {String(nextTokenResult.metadata.partial_match ?? false)}</dd></div>
              <div><dt>Source</dt><dd>{sourceText(nextTokenResult)}</dd></div>
              <div><dt>Timestamp</dt><dd>{resultTimestamp(nextTokenResult)}</dd></div>
            </dl>
          ) : null}
        </article>
          ) : null}

          {showEvals ? (
            <article className="modelCard">
          <p className="micro">Final Word Completion / Cloze</p>
          <div className="probeList">
            {clozeCases.map(([casePrompt, answer]) => (
              <div key={casePrompt}>
                <span>{casePrompt} ___</span>
                <strong>{answer}</strong>
              </div>
            ))}
          </div>
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("cloze", async () => {
              const result = await postEval("/api/model-eval/cloze", { config: requestConfig, save: true });
              setClozeSuiteRun(result as EvalSuiteRun);
            })}>
              {busy === "cloze" ? "Running..." : "Run cloze suite"}
            </button>
          </div>
          <SuiteState run={clozeSuiteRun} />
          {clozeSuiteRun ? (
            <dl className="compactDetails">
              <div><dt>Accuracy</dt><dd>{compactNumber(Number(clozeSuiteRun.summary?.accuracy ?? 0) * 100)}%</dd></div>
              <div><dt>Top-5</dt><dd>{compactNumber(Number(clozeSuiteRun.summary?.top_5_accuracy ?? 0) * 100)}%</dd></div>
              <div><dt>Avg confidence</dt><dd>{compactNumber(Number(clozeSuiteRun.summary?.avg_confidence ?? 0) * 100)}%</dd></div>
              <div><dt>Source</dt><dd>{suiteSourceText(clozeSuiteRun)}</dd></div>
              <div><dt>Timestamp</dt><dd>{clozeSuiteRun.timestamp ?? "Unavailable"}</dd></div>
            </dl>
          ) : null}
          <div className="evalResultList">
            {(clozeSuiteRun?.results ?? []).map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
            </article>
          ) : null}
        </div>
      ) : null}

      {showEvals ? (
        <div className="evalWorkbenchGrid twoUp">
          <article className="modelCard">
          <p className="micro">Coherent Sentence Test Suite</p>
          <div className="probeList">
            {sentencePrompts.map((item) => <div key={item}><span>{item}</span><strong>continue</strong></div>)}
          </div>
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("sentence-suite", async () => {
              const result = await postEval("/api/model-eval/sentence-suite", { config: requestConfig, save: true });
              setSentenceSuiteRun(result as EvalSuiteRun);
            })}>
              {busy === "sentence-suite" ? "Running..." : "Run sentence suite"}
            </button>
          </div>
          <SuiteState run={sentenceSuiteRun} />
          {sentenceSuiteRun ? (
            <dl className="compactDetails">
              <div><dt>Count</dt><dd>{compactNumber(sentenceSuiteRun.count, 0)}</dd></div>
              <div><dt>Source</dt><dd>{suiteSourceText(sentenceSuiteRun)}</dd></div>
              <div><dt>Timestamp</dt><dd>{sentenceSuiteRun.timestamp ?? "Unavailable"}</dd></div>
              <div><dt>Loop risk</dt><dd>{compactNumber(Number(sentenceSuiteRun.summary?.loop_risk ?? 0), 0)}</dd></div>
              <div><dt>Warnings</dt><dd>{compactNumber(Number(sentenceSuiteRun.summary?.degeneration_warnings ?? 0), 0)}</dd></div>
            </dl>
          ) : null}
          <div className="evalResultList">
            {(sentenceSuiteRun?.results ?? []).map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
          </article>

          {showDashboard ? (
            <article className="modelCard">
          <p className="micro">Evaluation Dashboard</p>
          <div className="metricGrid evalDashboardMetrics">
            <div className="metricTile"><span>Saved traces</span><strong>{totalTraces}</strong></div>
            <div className="metricTile"><span>Failures</span><strong>{failureCount}</strong></div>
            <div className="metricTile"><span>Top-token traces</span><strong>{nextTokenCount}</strong></div>
            <div className="metricTile"><span>Generations</span><strong>{generationCount}</strong></div>
            <div className="metricTile"><span>Cloze traces</span><strong>{clozeCount}</strong></div>
            <div className="metricTile"><span>Sentence suites</span><strong>{sentenceSuiteCount}</strong></div>
          </div>
          {snapshotResults.length > 0 ? (
            <>
              <p className="micro">Latest Slurm Artifact Records</p>
              <div className="evalResultList">
                {snapshotResults.slice(0, 6).map((record, index) => <ResultCard record={record} key={record.id ?? `snapshot-${index}`} />)}
              </div>
            </>
          ) : null}
          <div className="evalResultList">
            {savedResults.length === 0 ? (
              <div className="emptyChart">No saved eval traces yet. Run `sbatch scripts/start_model_server.slurm` for live GPU traces, or `sbatch scripts/mlworkshop_eval_smoke.slurm` for snapshot fallback traces.</div>
            ) : savedResults.slice(0, 8).map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
            </article>
          ) : null}
        </div>
      ) : null}

      {successMessage ? <p className="mutedLine">Last action: {successMessage}</p> : null}
      {error ? <div className="alertBlock"><h3>Evaluation error</h3><p>{error}</p></div> : null}
    </section>
  );
}
