# ML Workshop HPC Live Model Cockpit Report

Date: 2026-06-03
Branch: `reconcile/model-eval-with-hpc`

## Outcome

The existing Intelligence Cockpit now reads real base-model metadata and real evaluation outputs from the imported HPC artifacts instead of staying in a skeleton state.

- Base model metadata is populated from:
  - `artifacts_transformer/imports/model_artifacts_summary.json`
  - `artifacts_transformer/launch/dense_base_bundle.json`
  - `artifacts_transformer/manifests/token_manifest.json`
  - `artifacts/eval_runs/latest_smoke_eval.json`
- Live torch inference remains gated to Slurm GPU runtime.
- When live inference is unavailable, the cockpit now falls back to the latest Slurm smoke artifact and labels it as snapshot data instead of pretending it is live.

## Runtime Metadata Populated

The cockpit/backend now exposes and renders:

- Checkpoint path: `artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`
- Checkpoint size: `1456210794` bytes
- Checkpoint step: `499999`
- Tokenizer model: `artifacts_transformer/tokenizer/spm_32000.model`
- Tokenizer vocab: `artifacts_transformer/tokenizer/spm_32000.vocab`
- Tokenizer metadata: `artifacts_transformer/manifests/token_manifest.json`
- Vocab size: `32000`
- Special tokens:
  - `pad_id=0`
  - `bos_id=1`
  - `eos_id=2`
  - `unk_id=3`
- Bundle config: `artifacts_transformer/launch/dense_base_bundle.json`
- Architecture:
  - layers: `18`
  - width: `768`
  - heads: `12`
  - kv heads: `4`
  - context length: `2048`
  - RoPE base: `10000.0`
  - QK norm: `true`
  - tied embeddings: `true`
- Stage:
  - run: `small_frontier_dense`
  - stage: `base_pretrain`
  - max steps: `500000`

## Runtime Readiness Model

The status API and cockpit now expose:

- `metadata_ready`
- `tokenizer_ready`
- `torch_available`
- `checkpoint_loadable`
- `generation_ready`
- `next_token_ready`

Latest verified snapshot values from Slurm job `32750`:

- `metadata_ready=true`
- `tokenizer_ready=true`
- `torch_available=true`
- `checkpoint_loadable=true`
- `generation_ready=true`
- `next_token_ready=true`

## Slurm Smoke Eval Artifact

### Job used

- Slurm script: `scripts/mlworkshop_eval_smoke.slurm`
- Smoke runner: `scripts/run_model_eval_smoke.py`
- Job id: `32750`
- Node: `corruption`
- Artifact paths:
  - `artifacts/eval_runs/latest_smoke_eval.json`
  - `artifacts/eval_runs/smoke_eval_32750.json`
- Log path:
  - `logs/mlworkshop_eval_smoke-32750.out`

### Artifact schema

`latest_smoke_eval.json` now contains structured sections for:

- `job`
- `model`
- `runtime`
- `smoke_test`
- `status_result`
- `next_token`
- `generation`
- `cloze`
- `sentence_suite`
- `warnings`
- `errors`

### Runtime summary from job `32750`

- torch: `2.5.1`
- sentencepiece: `0.2.1`
- CUDA available: `true`
- CUDA device count: `1`
- runtime status: `ready`

### Checkpoint smoke result

- status: `passed`
- checkpoint step: `499999`

### Next-token summary

- prompt: `Paris is the capital of`
- status: `ok`
- top token: `the`
- expected token `France` appears at rank `2`
- top 3 decoded tokens:
  - `the`
  - `France`
  - `Spain`

### Generation summary

- prompt: `The scientist opened the notebook and`
- status: `ok`
- sample output:
  - `found that it contained the words "Microscope" and "Schwarzberg." The word "Schwarzberg" was on the`

### Cloze mini-suite summary

- total: `3`
- exact matches: `1`
- partial matches: `2`
- unavailable: `0`

### Sentence mini-suite summary

- total: `3`
- loop risk flagged: `0`
- terminated with punctuation: `0`
- unavailable: `0`

## Frontend And API Changes

Implemented snapshot-aware runtime plumbing without changing the cockpit structure.

### New backend/runtime support

- Added [mlworkshop_intel/eval_snapshot.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/eval_snapshot.py)
  - snapshot schema
  - readiness computation
  - latest/timestamped artifact write helpers
  - latest snapshot loader
- Added [scripts/run_model_eval_smoke.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_model_eval_smoke.py)
  - runs checkpoint smoke
  - tokenizer smoke
  - next-token smoke
  - generation smoke
  - cloze mini-suite
  - sentence mini-suite
  - writes JSON artifacts for the cockpit
- Updated [scripts/mlworkshop_eval_smoke.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/mlworkshop_eval_smoke.slurm)
  - executes the smoke runner inside `torch-gpu`

### New frontend data layer

- Added [frontend/src/lib/evalArtifacts.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/evalArtifacts.ts)
  - reads latest smoke artifact
  - reads saved eval traces
  - reads latest smoke log summary
  - computes snapshot labels and Slurm refresh command
- Added [frontend/src/lib/modelEvalGateway.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalGateway.ts)
  - routes requests to live inference when allowed
  - otherwise falls back to latest Slurm artifact
  - returns explicit not-run guidance when no artifact exists

### Updated frontend model/cockpit readers

- Updated [frontend/src/lib/modelArtifacts.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelArtifacts.ts)
  - merges bundle config, token manifest, summary JSON, and latest smoke snapshot
  - fills architecture/config/tokenizer fields so the cockpit does not say `Unavailable` when data exists
- Updated [frontend/src/components/BaseModelConsole.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/BaseModelConsole.tsx)
  - shows real special token ids
  - shows artifact-backed checkpoint smoke result when live smoke cannot run
- Updated [frontend/src/components/ModelEvalWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelEvalWorkbench.tsx)
  - shows source for all eval outputs
  - distinguishes live vs Slurm artifact results
  - renders snapshot warnings honestly
  - shows latest snapshot label and refresh command
  - surfaces saved traces and snapshot-derived records
- Updated [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx)
  - uses latest smoke snapshot in the run ledger, observatory, and Slurm log reader
  - shows actionable sync/import guidance when copied training logs are absent

### Updated API routes

- `GET /api/model-eval/status`
- `GET /api/model-eval/results`
- `POST /api/model-eval/next-token`
- `POST /api/model-eval/generate`
- `POST /api/model-eval/cloze`
- `POST /api/model-eval/sentence-suite`
- `POST /api/model-test`

These now return either:

- live inference results in GPU-capable runtime, or
- latest Slurm snapshot results with explicit snapshot labeling, or
- the exact `sbatch scripts/mlworkshop_eval_smoke.slurm` instruction if nothing has been run yet

## Tests And Verification

### Passed

- `pytest -q tests/test_model_artifacts.py tests/test_model_eval.py tests/test_eval_snapshot.py`
  - `10 passed`
- `npm run lint`
- `npm run build`
  - passed when run outside the sandbox in the real shell context

### Additional observations

- `python -m pytest -q`
  - exited with `137` in this environment
  - the cockpit-specific and artifact-specific tests above are the reliable verification set for this work
- `npm run build` inside the sandbox
  - fails with a Turbopack port/process restriction
  - this is a sandbox limitation, not a project build failure

## Browser Verification

Browser-through-tunnel verification was not performed directly from this terminal because no browser automation tool is available in this session.

What was verified instead:

- production frontend build completed successfully
- API route layer compiles
- latest smoke artifact exists and contains real runtime/model/eval data
- cockpit components and page loaders read that artifact and expose source labeling plus fallback messaging

## Remaining Limitations

- Real live inference still requires Slurm GPU runtime. The shell node is snapshot-only by design.
- Checkpoint SHA256 is still `null` in the latest smoke artifact because the current summary path did not compute it.
- Training observatory panels still depend on copied legacy metrics/logs if historical training telemetry is desired; model eval no longer depends on those logs.
- Sentence-suite heuristic reporting is basic and intentionally lightweight.

## Future Commands

Refresh the latest smoke artifact:

```bash
sbatch scripts/mlworkshop_eval_smoke.slurm
```

Inspect the latest snapshot:

```bash
sed -n '1,240p' artifacts/eval_runs/latest_smoke_eval.json
```

Inspect the latest smoke log:

```bash
sed -n '1,240p' logs/mlworkshop_eval_smoke-32750.out
```

Run targeted cockpit tests:

```bash
python -m pytest -q tests/test_model_artifacts.py tests/test_model_eval.py tests/test_eval_snapshot.py
```
