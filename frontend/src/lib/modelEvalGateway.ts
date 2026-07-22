import { getLatestSmokeEvalSnapshot, annotateArtifactRecord, canRunLiveInference, latestSmokeLabel, loadSavedEvalResults, slurmEvalCommand, type EvalRecord } from "@/lib/evalArtifacts";
import { callLiveRuntime, getLiveRuntimeInfo, getLiveRuntimeStatus, runtimeStatePaths } from "@/lib/liveModelServer";
import { runModelEvalAction } from "@/lib/modelEvalApi";
import { getModelArtifactSummary } from "@/lib/modelArtifacts";

function artifactOnlyMessage(snapshotExists: boolean) {
  const { startCommand } = runtimeStatePaths();
  return snapshotExists
    ? "Live GPU runtime is unavailable. Showing the latest Slurm smoke artifact."
    : `Live torch inference requires a persistent Slurm GPU runtime. Run \`${startCommand}\` to start the model server, or \`${slurmEvalCommand()}\` to generate a fallback smoke artifact.`;
}

async function buildStatusResult() {
  const summary = getModelArtifactSummary();
  const artifact = summary.artifacts[0];
  const snapshot = getLatestSmokeEvalSnapshot();
  const readiness = snapshot?.runtime && typeof snapshot.runtime === "object" && snapshot.runtime.readiness && typeof snapshot.runtime.readiness === "object"
    ? snapshot.runtime.readiness as Record<string, unknown>
    : {};
  const liveRuntime = await getLiveRuntimeStatus();
  const liveInfo = await getLiveRuntimeInfo();
  const smokeTestStatus = snapshot?.smoke_test && typeof snapshot.smoke_test === "object" ? snapshot.smoke_test : null;
  const runtimePaths = runtimeStatePaths();

  if (liveRuntime) {
    return {
      ...liveRuntime,
      latest_artifact_available: Boolean(snapshot),
      latest_artifact_path: snapshot ? "artifacts/eval_runs/latest_smoke_eval.json" : null,
      latest_artifact_timestamp: snapshot?.generated_at ?? null,
      latest_artifact_job_id: snapshot?.job?.job_id ?? null,
      latest_artifact_node: snapshot?.job?.node ?? null,
      source_label: "LIVE GPU",
      slurm_command: runtimePaths.startCommand,
      runtime_state_path: runtimePaths.runtimeStatePath,
      server_url_path: runtimePaths.serverUrlPath,
      warnings: [
        ...summary.warnings,
        ...(snapshot ? [`Latest snapshot source: ${latestSmokeLabel(snapshot)}`] : []),
      ],
    };
  }

  return {
    status: snapshot ? "artifact_only" : "blocked",
    mode: snapshot ? "slurm_artifact" : "not_run",
    source_label: snapshot ? latestSmokeLabel(snapshot) : null,
    checkpoint_path: artifact?.path ?? null,
    checkpoint_exists: artifact?.exists ?? false,
    checkpoint_step: artifact?.step ?? null,
    checkpoint_size_bytes: artifact?.sizeBytes ?? null,
    checkpoint_sha256: artifact?.sha256 ?? null,
    model_identifier: artifact?.id ?? null,
    model_cfg: artifact?.modelCfg ?? null,
    context_length: artifact?.modelCfg?.max_seq_len ?? null,
    tokenizer_status: artifact?.tokenizerStatus ?? "unknown",
    tokenizer_path: artifact?.tokenizerModelPath ?? null,
    tokenizer_vocab_path: artifact?.tokenizerVocabPath ?? null,
    tokenizer_metadata_path: artifact?.tokenizerMetadataPath ?? null,
    tokenizer_vocab_size: artifact?.tokenizerVocabSize ?? null,
    tokenizer_special_tokens: artifact?.tokenizerSpecialTokens ?? null,
    config_bundle_path: artifact?.configBundlePath ?? null,
    train_cfg: artifact?.trainCfg ?? null,
    stage_cfg: artifact?.stageCfg ?? null,
    metadata_ready: Boolean(artifact?.path && artifact?.configBundlePath),
    tokenizer_ready: artifact?.tokenizerStatus === "present",
    torch_available: Boolean(readiness.torch_available),
    checkpoint_loadable: Boolean(readiness.checkpoint_loadable),
    generation_ready: Boolean(readiness.generation_ready),
    next_token_ready: Boolean(readiness.next_token_ready),
    live_inference_ready: false,
    latest_artifact_available: Boolean(snapshot),
    latest_artifact_path: snapshot ? "artifacts/eval_runs/latest_smoke_eval.json" : null,
    latest_artifact_timestamp: snapshot?.generated_at ?? null,
    latest_artifact_job_id: snapshot?.job?.job_id ?? null,
    latest_artifact_node: snapshot?.job?.node ?? null,
    smoke_test_status: smokeTestStatus?.status ?? null,
    runtime_note: liveInfo.state?.status === "running"
      ? "A runtime state file exists, but the live GPU server did not answer. Falling back to the latest snapshot."
      : artifactOnlyMessage(Boolean(snapshot)),
    slurm_command: runtimePaths.startCommand,
    runtime_state_path: runtimePaths.runtimeStatePath,
    server_url_path: runtimePaths.serverUrlPath,
    warnings: [
      ...summary.warnings,
      ...(snapshot ? [`Latest snapshot source: ${latestSmokeLabel(snapshot)}`] : []),
      ...(liveInfo.state?.status === "running"
        ? ["Persistent GPU runtime is recorded as running, but the health probe failed from the Next API host."]
        : [artifactOnlyMessage(Boolean(snapshot))]),
    ],
    errors: [],
  };
}

function fallbackRecordForAction(action: string, payload: Record<string, unknown>) {
  const snapshot = getLatestSmokeEvalSnapshot();
  if (!snapshot) {
    return {
      status: "unavailable",
      test_type: action === "next-token" ? "next_token" : action === "sentence-suite" ? "sentence_suite" : action,
      prompt: String(payload.prompt ?? ""),
      expected_answer: typeof payload.expected === "string" ? payload.expected : null,
      top_tokens: [],
      warnings: [artifactOnlyMessage(false)],
      errors: [],
      metadata: { slurm_command: slurmEvalCommand(), source: "not_run" },
      source: "slurm_artifact",
      sourceLabel: "Not yet run",
    };
  }

  if (action === "generate") {
    const prompt = String(payload.prompt ?? "");
    const artifactPrompt = String(snapshot.generation?.prompt ?? "");
    const mismatch = prompt.trim() && artifactPrompt && prompt.trim() !== artifactPrompt.trim();
    return annotateArtifactRecord(snapshot.generation ?? null, snapshot, mismatch
      ? `Live inference is unavailable here. Showing latest Slurm artifact for a different prompt: "${artifactPrompt}". Run \`${slurmEvalCommand()}\` to refresh with your prompt.`
      : artifactOnlyMessage(true));
  }
  if (action === "next-token") {
    const prompt = String(payload.prompt ?? "");
    const artifactPrompt = String(snapshot.next_token?.prompt ?? "");
    const mismatch = prompt.trim() && artifactPrompt && prompt.trim() !== artifactPrompt.trim();
    return annotateArtifactRecord(snapshot.next_token ?? null, snapshot, mismatch
      ? `Live inference is unavailable here. Showing latest Slurm artifact for a different prompt: "${artifactPrompt}". Run \`${slurmEvalCommand()}\` to refresh with your prompt.`
      : artifactOnlyMessage(true));
  }
  if (action === "cloze") {
    const result = snapshot.cloze && typeof snapshot.cloze === "object" ? { ...snapshot.cloze } : null;
    if (!result) return null;
    return {
      ...result,
      source: "slurm_artifact",
      sourceLabel: latestSmokeLabel(snapshot),
      warnings: [artifactOnlyMessage(true)],
    };
  }
  if (action === "sentence-suite") {
    const result = snapshot.sentence_suite && typeof snapshot.sentence_suite === "object" ? { ...snapshot.sentence_suite } : null;
    if (!result) return null;
    return {
      ...result,
      source: "slurm_artifact",
      sourceLabel: latestSmokeLabel(snapshot),
      warnings: [artifactOnlyMessage(true)],
    };
  }
  return null;
}

export async function getStatusPayload() {
  return { ok: true, result: await buildStatusResult() };
}

export async function runEvalRouteAction(action: string, body: Record<string, unknown> = {}) {
  const livePath = action === "next-token" ? "/next-token" : action === "sentence-suite" ? "/sentence-suite" : action === "save" ? "/save-trace" : `/${action}`;
  const livePayload = await callLiveRuntime(livePath, body);
  if (livePayload.ok && livePayload.result) {
    return {
      ok: true,
      result: { ...(livePayload.result as Record<string, unknown>), source: "live", sourceLabel: "LIVE GPU" },
      runtime: livePayload.runtime,
    };
  }
  if (canRunLiveInference()) {
    const cliPayload = await runModelEvalAction(action, body);
    if (cliPayload.ok && cliPayload.result) {
      return {
        ...cliPayload,
        result: { ...(cliPayload.result as Record<string, unknown>), source: "live", sourceLabel: "Live API result" },
      };
    }
  }
  const fallback = fallbackRecordForAction(action, body);
  if (fallback) {
    return { ok: true, result: fallback };
  }
  return {
    ok: false,
    error: livePayload.error ?? artifactOnlyMessage(false),
    result: null,
  };
}

export async function getResultsPayload() {
  const snapshot = getLatestSmokeEvalSnapshot();
  const savedResults = loadSavedEvalResults();
  const totalTraces = savedResults.length;
  const generationCount = savedResults.filter((item) => (item.test_type ?? item.testType) === "generation").length;
  const nextTokenCount = savedResults.filter((item) => (item.test_type ?? item.testType) === "next_token").length;
  const clozeCount = savedResults.filter((item) => (item.test_type ?? item.testType) === "cloze").length;
  const sentenceSuiteCount = savedResults.filter((item) => (item.test_type ?? item.testType) === "sentence_suite").length;
  const failureCount = savedResults.filter((item) => item.status && item.status !== "ok").length;
  const snapshotRecords: EvalRecord[] = [
    annotateArtifactRecord(snapshot?.generation ?? null, snapshot) as EvalRecord,
    annotateArtifactRecord(snapshot?.next_token ?? null, snapshot) as EvalRecord,
    ...(((snapshot?.cloze as { results?: EvalRecord[] } | undefined)?.results ?? []).map((record) => annotateArtifactRecord(record, snapshot) as EvalRecord)),
    ...(((snapshot?.sentence_suite as { results?: EvalRecord[] } | undefined)?.results ?? []).map((record) => annotateArtifactRecord(record, snapshot) as EvalRecord)),
  ].filter(Boolean);
  return {
    ok: true,
    result: {
      status: "ok",
      path: "artifacts/eval_runs/model_eval_results.jsonl",
      results: savedResults,
      snapshot,
      snapshot_records: snapshotRecords,
      summary: {
        saved_trace_count: totalTraces,
        total_traces: totalTraces,
        generation_count: generationCount,
        next_token_count: nextTokenCount,
        cloze_count: clozeCount,
        sentence_suite_count: sentenceSuiteCount,
        failure_count: failureCount,
        snapshot_record_count: snapshotRecords.length,
        latest_successful_slurm_eval: snapshot?.generated_at ?? null,
        latest_failed_eval: savedResults.find((item) => item.status && item.status !== "ok")?.timestamp ?? null,
      },
    },
  };
}

export async function getModelTestPayload() {
  const liveStatus = await getLiveRuntimeStatus();
  if (liveStatus) {
    return {
      ok: true,
      stdout: liveStatus,
      source: "live",
      message: "Persistent Slurm GPU runtime is active.",
      reportPath: "artifacts/runtime/runtime_state.json",
    };
  }
  if (canRunLiveInference()) return null;
  const snapshot = getLatestSmokeEvalSnapshot();
  const smoke = snapshot?.smoke_test && typeof snapshot.smoke_test === "object" ? snapshot.smoke_test : null;
  return {
    ok: Boolean(smoke),
    stdout: smoke,
    source: "slurm_artifact",
    message: artifactOnlyMessage(Boolean(snapshot)),
    reportPath: snapshot ? "artifacts/eval_runs/latest_smoke_eval.json" : null,
    error: smoke ? undefined : artifactOnlyMessage(false),
  };
}
