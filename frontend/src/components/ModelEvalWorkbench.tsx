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
  return record.top_tokens ?? record.topTokens ?? [];
}

function generatedText(record: EvalRecord | null) {
  if (!record) return "";
  return record.generated_output ?? record.generatedOutput ?? "";
}

function expectedText(record: EvalRecord) {
  return record.expected_answer ?? record.expectedAnswer ?? "";
}

function latencyText(record: EvalRecord | null) {
  const value = record?.latency_ms ?? record?.latencyMs;
  return typeof value === "number" ? `${Math.round(value)} ms` : "Unavailable";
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

function ResultCard({ record }: { record: EvalRecord }) {
  const tokens = asTokens(record);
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
      </dl>
    </article>
  );
}

export function ModelEvalWorkbench({ summary }: { summary: ModelArtifactSummary }) {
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
  const [runtime, setRuntime] = useState<Record<string, unknown> | null>(null);
  const [prompt, setPrompt] = useState("The scientist opened the notebook and");
  const [expected, setExpected] = useState("");
  const [nextPrompt, setNextPrompt] = useState("Paris is the capital of");
  const [generation, setGeneration] = useState<EvalRecord | null>(null);
  const [nextTokenResult, setNextTokenResult] = useState<EvalRecord | null>(null);
  const [sentenceSuite, setSentenceSuite] = useState<EvalRecord[]>([]);
  const [clozeSuite, setClozeSuite] = useState<EvalRecord[]>([]);
  const [savedResults, setSavedResults] = useState<EvalRecord[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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
    const response = await fetch("/api/model-eval/results");
    const payload = await response.json();
    setSavedResults(payload.result?.results ?? []);
  }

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
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, []);

  async function runAction(name: string, callback: () => Promise<void>) {
    setBusy(name);
    setError(null);
    try {
      await callback();
      await refreshSaved();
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
        <span className={`statusPill ${statusTone(String(runtime?.status ?? artifact?.evalStatus ?? "unknown"))}`}>{String(runtime?.status ?? artifact?.evalStatus ?? "unknown")}</span>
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
        </article>

        <article className="modelCard evalLabPanel">
          <p className="micro">Free Generation Lab</p>
          <textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={5} />
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("generate", async () => setGeneration(await postEval("/api/model-eval/generate", { prompt, config: requestConfig })))}>
              {busy === "generate" ? "Generating..." : "Generate"}
            </button>
            <button type="button" disabled={busy !== null} onClick={() => setConfig((prev) => ({ ...prev, seed: prev.seed + 1 }))}>New seed</button>
            <button type="button" disabled={!generation || busy !== null} onClick={() => runAction("save-generation", async () => { await postEval("/api/model-eval/results", { record: generation }); })}>Save trace</button>
          </div>
          <EvalState record={generation} />
          {generatedText(generation) ? <pre className="evalOutput">{generatedText(generation)}</pre> : null}
          {generation ? (
            <dl className="compactDetails">
              <div><dt>Latency</dt><dd>{latencyText(generation)}</dd></div>
              <div><dt>Generated tokens</dt><dd>{compactNumber(generation.metadata?.token_count, 0)}</dd></div>
              <div><dt>Config</dt><dd>{JSON.stringify(requestConfig)}</dd></div>
            </dl>
          ) : null}
        </article>
      </div>

      <div className="evalWorkbenchGrid twoUp">
        <article className="modelCard">
          <p className="micro">Next Token Inspector</p>
          <textarea value={nextPrompt} onChange={(event) => setNextPrompt(event.target.value)} rows={3} />
          <input className="evalTextInput" placeholder="Optional expected next token" value={expected} onChange={(event) => setExpected(event.target.value)} />
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("next-token", async () => setNextTokenResult(await postEval("/api/model-eval/next-token", { prompt: nextPrompt, expected, config: requestConfig })))}>
              {busy === "next-token" ? "Inspecting..." : "Inspect next token"}
            </button>
            <button type="button" disabled={!nextTokenResult || busy !== null} onClick={() => runAction("save-token", async () => { await postEval("/api/model-eval/results", { record: nextTokenResult }); })}>Save trace</button>
          </div>
          <EvalState record={nextTokenResult} />
          <ProbabilityBars tokens={asTokens(nextTokenResult)} />
          {nextTokenResult?.metadata ? (
            <dl className="compactDetails">
              <div><dt>Entropy</dt><dd>{compactNumber(nextTokenResult.metadata.entropy)}</dd></div>
              <div><dt>Confidence</dt><dd>{compactNumber(Number(nextTokenResult.metadata.confidence) * 100)}%</dd></div>
              <div><dt>Exact / partial</dt><dd>{String(nextTokenResult.metadata.exact_match ?? false)} / {String(nextTokenResult.metadata.partial_match ?? false)}</dd></div>
            </dl>
          ) : null}
        </article>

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
              const result = await postEval("/api/model-eval/cloze", { config: requestConfig });
              setClozeSuite(result.results ?? []);
            })}>
              {busy === "cloze" ? "Running..." : "Run cloze suite"}
            </button>
          </div>
          <div className="evalResultList">
            {clozeSuite.map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
        </article>
      </div>

      <div className="evalWorkbenchGrid twoUp">
        <article className="modelCard">
          <p className="micro">Coherent Sentence Test Suite</p>
          <div className="probeList">
            {sentencePrompts.map((item) => <div key={item}><span>{item}</span><strong>continue</strong></div>)}
          </div>
          <div className="evalButtonRow">
            <button type="button" disabled={busy !== null} onClick={() => runAction("sentence-suite", async () => {
              const result = await postEval("/api/model-eval/sentence-suite", { config: requestConfig });
              setSentenceSuite(result.results ?? []);
            })}>
              {busy === "sentence-suite" ? "Running..." : "Run sentence suite"}
            </button>
          </div>
          <div className="evalResultList">
            {sentenceSuite.map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
        </article>

        <article className="modelCard">
          <p className="micro">Evaluation Dashboard</p>
          <div className="metricGrid evalDashboardMetrics">
            <div className="metricTile"><span>Saved traces</span><strong>{savedResults.length}</strong></div>
            <div className="metricTile"><span>Failures</span><strong>{savedResults.filter((item) => item.status !== "ok").length}</strong></div>
            <div className="metricTile"><span>Top-token traces</span><strong>{savedResults.filter((item) => (item.test_type ?? item.testType) === "next_token").length}</strong></div>
            <div className="metricTile"><span>Generations</span><strong>{savedResults.filter((item) => (item.test_type ?? item.testType) === "generation").length}</strong></div>
          </div>
          <div className="evalResultList">
            {savedResults.length === 0 ? (
              <div className="emptyChart">No saved eval traces yet.</div>
            ) : savedResults.slice(0, 8).map((record, index) => <ResultCard record={record} key={record.id ?? index} />)}
          </div>
        </article>
      </div>

      {error ? <div className="alertBlock"><h3>Evaluation error</h3><p>{error}</p></div> : null}
    </section>
  );
}
