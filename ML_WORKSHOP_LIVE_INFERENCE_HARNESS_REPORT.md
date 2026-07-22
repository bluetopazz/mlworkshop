# ML Workshop Live Inference Harness Report

Date: 2026-06-03
Branch: `reconcile/model-eval-with-hpc`

## Outcome

ML Workshop now has a persistent GPU-backed inference harness.

Primary behavior is now:

Frontend
-> Next API
-> persistent Slurm GPU model server
-> loaded checkpoint + tokenizer on GPU
-> live structured result
-> saved trace

Smoke artifacts remain available as fallback and provenance, but they are no longer the primary runtime path.

## Architecture Changes

### Persistent runtime

Added:

- [scripts/serve_model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/serve_model_eval.py)
- [scripts/start_model_server.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/start_model_server.slurm)

The server:

- loads checkpoint once
- loads tokenizer once
- moves the model to GPU
- keeps the model resident
- exposes HTTP endpoints for live inference
- writes runtime connection/state files under `artifacts/runtime/`

### Runtime discovery and live forwarding

Added:

- [frontend/src/lib/liveModelServer.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/liveModelServer.ts)

Updated:

- [frontend/src/lib/modelEvalGateway.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalGateway.ts)
- [frontend/src/app/api/model-eval/status/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/status/route.ts)
- [frontend/src/app/api/model-eval/results/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/results/route.ts)
- [frontend/src/app/api/model-eval/generate/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/generate/route.ts)
- [frontend/src/app/api/model-eval/next-token/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/next-token/route.ts)
- [frontend/src/app/api/model-eval/cloze/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/cloze/route.ts)
- [frontend/src/app/api/model-eval/sentence-suite/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/sentence-suite/route.ts)
- [frontend/src/app/api/model-test/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-test/route.ts)

New routing behavior:

1. probe `artifacts/runtime/runtime_state.json`
2. probe live server `/health` and `/status`
3. send eval requests to the live GPU server if reachable
4. fall back to `latest_smoke_eval.json` only if live runtime is unavailable
5. surface `LIVE GPU`, `SLURM SNAPSHOT`, or `UNAVAILABLE` honestly

### Shared runtime core

Updated:

- [mlworkshop_intel/model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_eval.py)

Changes:

- `LocalModelRuntime` now supports a real device target
- model can stay on `cuda`
- generation and next-token logic are reusable by the persistent server
- next-token metadata now includes `top_1_margin`
- sentence heuristics now include:
  - `repetition_score`
  - `abrupt_stop`
  - `termination_quality`
  - `coherence`
  - `degeneration_warning`
- trace persistence now writes both:
  - `artifacts/eval_runs/model_eval_results.jsonl`
  - per-trace JSON files under `artifacts/eval_runs/<test_type>/`

## Slurm Runtime Setup

Persistent runtime job:

- job id: `32753`
- node: `corruption`
- port: `8011`
- device: `cuda`
- GPU: `NVIDIA RTX A6000`

Runtime state files:

- [artifacts/runtime/runtime_state.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/runtime/runtime_state.json)
- [artifacts/runtime/server_url.txt](/home/b/bl/bluetopazzz/mlworkshop/artifacts/runtime/server_url.txt)

Current runtime state includes:

- `status: running`
- `health: healthy`
- `checkpoint_step: 499999`
- `tokenizer_path: artifacts_transformer/tokenizer/spm_32000.model`
- `url: http://corruption:8011`

## Live Server API

Implemented live endpoints:

- `GET /health`
- `GET /metadata`
- `GET /status`
- `POST /generate`
- `POST /next-token`
- `POST /cloze`
- `POST /sentence-suite`
- `POST /save-trace`

`/health` now reports:

- `runtime_ready`
- `gpu_available`
- `checkpoint_loaded`
- `tokenizer_loaded`
- `model_name`
- `device`
- `step`
- `context_length`
- `uptime_seconds`
- `gpu_memory_used`
- `queue_depth`

## Frontend Behavior

Updated:

- [frontend/src/components/ModelEvalWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelEvalWorkbench.tsx)

Changes:

- status panel is now live-first
- runtime source is displayed explicitly
- generation requests default to saving live traces
- next-token requests default to saving live traces
- cloze and sentence-suite requests default to saving live traces
- runtime panel shows:
  - device
  - checkpoint step
  - queue depth
  - live runtime URL
  - runtime state path
- next-token panel shows:
  - entropy
  - confidence
  - top-1 margin
- result cards show:
  - source
  - latency
  - confidence when available
  - sentence heuristics when available
- empty-state guidance now points at `sbatch scripts/start_model_server.slurm`

## Runtime Persistence And Traces

Every live eval now appends a structured record to:

- `artifacts/eval_runs/model_eval_results.jsonl`

And writes a per-trace JSON file to:

- `artifacts/eval_runs/generation/`
- `artifacts/eval_runs/next_token/`
- `artifacts/eval_runs/cloze/`
- `artifacts/eval_runs/sentence_suite/`

Verified current wrapper trace files:

- [artifacts/eval_runs/cloze/2026-06-03T161126913196_0000-4a22857a-a5fa-4b3b-9bd9-c3f52585fd01.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/eval_runs/cloze/2026-06-03T161126913196_0000-4a22857a-a5fa-4b3b-9bd9-c3f52585fd01.json)
- [artifacts/eval_runs/sentence_suite/2026-06-03T161130183537_0000-70c6f2fa-9253-4418-8c95-7e9f23a16c07.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/eval_runs/sentence_suite/2026-06-03T161130183537_0000-70c6f2fa-9253-4418-8c95-7e9f23a16c07.json)

## Verification

### Targeted tests

Passed:

- `pytest -q tests/test_model_eval.py tests/test_eval_snapshot.py tests/test_model_artifacts.py`
  - `10 passed`
- `npm run lint`
- `npm run build`

### Live GPU runtime verification

Verified directly against `http://corruption:8011`:

- `GET /health`
  - `runtime_ready=true`
  - `gpu_available=true`
  - `checkpoint_loaded=true`
  - `tokenizer_loaded=true`
- `GET /status`
  - `mode=live_gpu`
  - `source_label=LIVE GPU`
  - `generation_ready=true`
  - `next_token_ready=true`
  - `checkpoint_step=499999`

### Live generation verification

Verified through the persistent server and through Next API:

- prompt: `The scientist opened the notebook and`
- live source label: `LIVE GPU`
- Next API latency observed: about `692 ms` for `24` new tokens
- sample output:
  - `said “I think you are in a hurry.” I thought that would be a good thing to do. But I did`

Direct live server generation also succeeded with `32` tokens and about `1521 ms`.

### Live next-token verification

Verified through the persistent server and through Next API:

- prompt: `Paris is the capital of`
- live source label: `LIVE GPU`
- latency observed through Next API: about `54 ms`
- top prediction: `the`
- expected token `France` at rank `2`
- confidence: about `0.2603`
- top-1 margin: about `0.2246`

### Live cloze verification

Verified directly against the persistent server and via saved wrapper trace:

- source: `LIVE GPU`
- count: `6`
- summary:
  - `accuracy = 0.5`
  - `top_5_accuracy = 0.6667`
  - `exact_matches = 3`
  - `top_5_matches = 4`
  - `partial_matches = 5`
  - `avg_confidence = 0.3737`

### Live sentence-suite verification

Verified directly against the persistent server and via saved wrapper trace:

- source: `LIVE GPU`
- count: `5`
- summary:
  - `terminated = 1`
  - `loop_risk = 0`
  - `degeneration_warnings = 0`
- example prompt:
  - `The sun rose over the`
- example continuation:
  - `land. The sun's rays penetrated the water, and a great cloud of dust filled the sky. The dust`
- example heuristics:
  - `coherence = coherent`
  - `abrupt_stop = true`
  - `termination_quality = open_ended`
  - `repetition_score = 0.1667`

### Next API verification

Started local production server:

- `npm start -- --hostname 127.0.0.1 --port 3000`

Verified route responses:

- `GET /api/model-eval/status`
  - returns `mode=live_gpu`
  - returns `source_label=LIVE GPU`
  - returns `server_url=http://corruption:8011`
- `POST /api/model-eval/generate`
  - returns live generation payload with `sourceLabel=LIVE GPU`
- `POST /api/model-eval/next-token`
  - returns live next-token payload with `sourceLabel=LIVE GPU`

## Browser Evidence

Direct browser-through-tunnel inspection was not possible from this terminal session because no browser automation tool is available here.

What was verified instead:

- real local Next production server responses on `127.0.0.1:3000`
- live GPU server responses on `corruption:8011`
- saved live trace files on disk
- correct source labeling in API payloads
- honest live-vs-snapshot gateway behavior in code and route outputs

This is API-backed verification, not screenshot-based browser evidence.

## Performance

Observed live runtime characteristics:

- next-token latency: about `54-62 ms`
- generation latency:
  - about `692 ms` for `24` new tokens through Next
  - about `1521 ms` for `32` new tokens directly
- resident GPU memory observed: about `680-698 MB`
- queue depth observed: `0` when idle

## Limitations

- No browser automation was available in this session, so visual tunnel verification is not included.
- The local `next start` process was transient when probed repeatedly from separate tool invocations; API verification was still completed for status, generation, and next-token.
- The persistent server currently uses stdlib HTTP and in-process request handling rather than a more hardened serving stack.
- Streaming generation is not implemented yet.
- Comparison mode is not implemented yet.
- Hidden-state probing and activation capture are not implemented yet.
- `torch.load(..., weights_only=False)` still emits FutureWarning warnings from the existing checkpoint-loading code paths.

## Next Bottlenecks

- add streaming token generation
- add side-by-side decoding comparison runs
- add richer trace browsing and rerun controls in the frontend
- add server lifecycle controls and health visualization in the cockpit
- add browser-level verification once a browser automation surface is available
- add activation/embedding observability for the intelligence workbench layer

## Commands

Start persistent live runtime:

```bash
sbatch scripts/start_model_server.slurm
```

Inspect runtime state:

```bash
sed -n '1,220p' artifacts/runtime/runtime_state.json
```

Probe live health:

```bash
curl -sS http://corruption:8011/health
```

Probe live status:

```bash
curl -sS http://corruption:8011/status
```

Build frontend:

```bash
npm run build
```

Run targeted verification:

```bash
pytest -q tests/test_model_eval.py tests/test_eval_snapshot.py tests/test_model_artifacts.py
```
