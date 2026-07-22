"use client";

import { useState } from "react";

import type { BaseModelSmokeTest, ModelArtifactSummary } from "@/lib/modelArtifacts";

function formatBytes(value: number | null) {
  if (value === null) return "Unavailable";
  const gib = value / 1024 ** 3;
  return `${gib.toFixed(2)} GiB`;
}

function valueText(value: unknown) {
  if (value === null || value === undefined || value === "") return "Unavailable";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "number") return new Intl.NumberFormat("en-US").format(value);
  return String(value);
}

function statusClass(value: string) {
  if (["present", "ready", "completed", "passed"].includes(value)) return "model-ok";
  if (["missing", "blocked", "failed"].includes(value)) return "model-risk";
  return "model-warn";
}

export function BaseModelConsole({ summary }: { summary: ModelArtifactSummary }) {
  const artifact = summary.artifacts[0];
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<BaseModelSmokeTest | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runSmokeTest() {
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      const response = await fetch("/api/model-test", { method: "POST" });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setResult(payload.stdout ?? null);
        setError(payload.error ?? payload.message ?? "Smoke test failed.");
        return;
      }
      setResult(payload.stdout);
      if (payload.message) {
        setError(String(payload.message));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Smoke test request failed.");
    } finally {
      setRunning(false);
    }
  }

  if (!artifact) {
    return (
      <section className="panel" id="base-model">
        <header className="panelHeader">
          <div>
            <p className="eyebrow">BASE MODEL REGISTRY</p>
            <h2>Checkpoint Not Registered</h2>
            <p className="subtitle">No local model artifact summary is available yet.</p>
          </div>
          <span className="statusPill">BLOCKED</span>
        </header>
      </section>
    );
  }

  const cfg = artifact.modelCfg ?? {};
  const stageCfg = artifact.stageCfg ?? {};

  return (
    <section className="panel" id="base-model">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">BASE MODEL REGISTRY</p>
          <h2>Small Frontier Dense Base Model</h2>
          <p className="subtitle">
            Local checkpoint inspection and bounded smoke testing. This does not start remote jobs,
            upload checkpoints, or expose an arbitrary model-serving surface.
          </p>
        </div>
        <span className="statusPill">MANUAL IMPORT</span>
      </header>

      <div className="modelRegistryGrid">
        <article className="modelCard emphasisCard">
          <div className="cardTop">
            <div>
              <p className="micro">Artifact</p>
              <h3>{artifact.id}</h3>
            </div>
            <span className={`badge ${statusClass(artifact.evalStatus)}`}>{artifact.evalStatus.replace("_", " ")}</span>
          </div>
          <dl className="compactDetails">
            <div><dt>Path</dt><dd>{artifact.path}</dd></div>
            <div><dt>Size</dt><dd>{formatBytes(artifact.sizeBytes)}</dd></div>
            <div><dt>SHA256</dt><dd>{artifact.sha256 ?? "Run artifact summary to compute SHA."}</dd></div>
            <div><dt>Step</dt><dd>{valueText(artifact.step)}</dd></div>
            <div><dt>LFS Pointer</dt><dd>{valueText(artifact.isLfsPointer)}</dd></div>
          </dl>
        </article>

        <article className="modelCard">
          <p className="micro">Architecture</p>
          <div className="modelMetricGrid">
            <div><span>Layers</span><strong>{valueText(cfg.n_layers)}</strong></div>
            <div><span>Width</span><strong>{valueText(cfg.d_model)}</strong></div>
            <div><span>Heads</span><strong>{valueText(cfg.n_heads)}</strong></div>
            <div><span>KV Heads</span><strong>{valueText(cfg.n_kv_heads)}</strong></div>
            <div><span>Vocab</span><strong>{valueText(cfg.vocab_size)}</strong></div>
            <div><span>Context</span><strong>{valueText(cfg.max_seq_len)}</strong></div>
          </div>
          <p className="mutedLine">
            RoPE: {valueText(cfg.rope_base)} · QK norm: {valueText(cfg.qk_norm)} · tied embeddings: {valueText(cfg.tie_embeddings)}
          </p>
        </article>

        <article className="modelCard">
          <p className="micro">Readiness</p>
          <div className="readinessRows">
            <div><span>Checkpoint</span><strong className={artifact.exists && !artifact.isLfsPointer ? "okText" : "riskText"}>{artifact.exists && !artifact.isLfsPointer ? "Binary present" : "Unavailable"}</strong></div>
            <div><span>Optimizer state</span><strong>{valueText(artifact.optimizerStatePresent)}</strong></div>
            <div><span>RNG state</span><strong>{valueText(artifact.rngStatePresent)}</strong></div>
            <div><span>Tokenizer</span><strong className={artifact.tokenizerStatus === "present" ? "okText" : "riskText"}>{artifact.tokenizerStatus}</strong></div>
            <div><span>Tokenizer vocab</span><strong>{valueText(artifact.tokenizerVocabSize)}</strong></div>
            <div><span>Stage</span><strong>{valueText(stageCfg.name ?? artifact.stage)}</strong></div>
            <div><span>Max steps</span><strong>{valueText(stageCfg.max_steps)}</strong></div>
          </div>
          {artifact.tokenizerSpecialTokens ? (
            <p className="mutedLine">
              Special tokens: pad {valueText(artifact.tokenizerSpecialTokens.pad_id)} · bos {valueText(artifact.tokenizerSpecialTokens.bos_id)} · eos {valueText(artifact.tokenizerSpecialTokens.eos_id)} · unk {valueText(artifact.tokenizerSpecialTokens.unk_id)}
            </p>
          ) : null}
          <p className="mutedLine">Tokenizer model: {artifact.tokenizerModelPath ?? "Unavailable"}</p>
          <p className="mutedLine">Tokenizer vocab: {artifact.tokenizerVocabPath ?? "Unavailable"}</p>
          <p className="mutedLine">Bundle config: {artifact.configBundlePath ?? "Unavailable"}</p>
          {artifact.warnings.map((warning) => <p className="warningText" key={warning}>{warning}</p>)}
          {artifact.errors.map((item) => <p className="dangerText" key={item}>{item}</p>)}
        </article>
      </div>

      <div className="modelTestConsole">
        <div>
          <p className="micro">Bounded Local Test</p>
          <h3>Checkpoint Smoke Test</h3>
          <p>
            Loads the checkpoint with the local `ResearchTransformer`, applies the state dict strictly,
            and runs bounded checkpoint/tokenizer compatibility checks before a tiny forward pass.
          </p>
        </div>
        <button type="button" onClick={runSmokeTest} disabled={running || !artifact.exists || artifact.isLfsPointer}>
          {running ? "Testing..." : "Run checkpoint smoke test"}
        </button>
      </div>

      {error ? <div className="alertBlock"><h3>Smoke test error</h3><p>{error}</p></div> : null}

      {result ? (
        <div className="testResultGrid">
          <article className="modelCard">
            <p className="micro">Result</p>
            <h3 className={result.status === "passed" ? "okText" : "riskText"}>{result.status}</h3>
            <dl className="compactDetails">
              <div><dt>Checkpoint step</dt><dd>{valueText(result.checkpointStep)}</dd></div>
              <div><dt>Tokenizer</dt><dd>{valueText(result.tokenizerStatus)}</dd></div>
              <div><dt>Duration</dt><dd>{result.durationSeconds ? `${result.durationSeconds}s` : "Unavailable"}</dd></div>
            </dl>
          </article>
          <article className="modelCard">
            <p className="micro">Test Details</p>
            <pre className="jsonBlock">{JSON.stringify(result.tests, null, 2)}</pre>
            {result.warnings.map((warning) => <p className="warningText" key={warning}>{warning}</p>)}
            {result.errors.map((item) => <p className="dangerText" key={item}>{item}</p>)}
          </article>
        </div>
      ) : null}
    </section>
  );
}
