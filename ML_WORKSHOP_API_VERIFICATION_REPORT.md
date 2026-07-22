# ML Workshop API Verification Report

Date: 2026-06-03

Verification target:

- running production frontend on `http://127.0.0.1:3014`
- live model server recorded in `artifacts/runtime/runtime_state.json`
- live runtime node `corruption`
- live runtime URL `http://corruption:8011`

## Summary

The main frontend API surface is working and now covers the route-split suite cleanly. The major fixes in this pass were:

- standardizing missing API routes for registry, diagnostics, geometry, suites, and ledger
- hardening Slurm render/submit preview behavior
- making server intelligence truthful on a login-node-hosted Next app by using live runtime state plus cluster inventory instead of assuming local `nvidia-smi`
- keeping live eval endpoints primary

One nuance remains:

- the current persistent model server job `32753` predates the expanded GPU health schema, so `gpuMemoryTotal` and `gpuUtilization` are still `null` until the live runtime is relaunched from the updated server code

## API Verification Matrix

| Route | Method | Frontend Consumer | Expected | Actual | Failure Behavior | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `/api/model-eval/status` | `GET` | `ModelEvalWorkbench` | live/runtime readiness and provenance | `status=ready`, `source_label=LIVE GPU`, readiness booleans all `true`, `server_url=http://corruption:8011` | falls back to artifact metadata and warnings | Works |
| `/api/model-eval/generate` | `POST` | `ModelEvalWorkbench` | live generation record | returned `ok`, `sourceLabel=LIVE GPU`, `latency_ms≈683`, real generated text for `The scientist opened the notebook and` | falls back to latest smoke artifact when live runtime unavailable | Works |
| `/api/model-eval/next-token` | `POST` | `ModelEvalWorkbench` | top-k next-token record | returned `ok`, `sourceLabel=LIVE GPU`, `France` present in top-k for `Paris is the capital of` | falls back to latest smoke artifact and mismatch warning if prompt differs | Works |
| `/api/model-eval/cloze` | `POST` | `ModelEvalWorkbench` | suite results with summary | returned `status=ok`, `count=6`, summary object populated | falls back to smoke artifact summary | Works |
| `/api/model-eval/sentence-suite` | `POST` | `ModelEvalWorkbench` | suite results with summary | suite execution succeeded and new `artifacts/eval_runs/sentence_suite/*.json` files were written; latest wrapper artifact shows `status=ok`, `count=5` | live artifact fallback path exists; direct shell capture of the full JSON response was unstable in this terminal | Works with capture caveat |
| `/api/model-eval/results` | `GET` | `ModelEvalWorkbench` | saved traces plus snapshot records | returned saved trace summary and latest snapshot records | empty-state message if no traces exist | Works |
| `/api/model-test` | `POST` | `BaseModelConsole` | bounded checkpoint smoke status | returned live runtime-backed status payload with `checkpoint_loadable=true`, `generation_ready=true`, `device=cuda` | artifact fallback if live runtime unavailable; `GET` intentionally returns `405` | Works |
| `/api/server-intelligence` | `GET` | `ServerIntelligencePanel`, overview summaries | truthful login-node + compute-node/runtime view | returned `hostname=segfault`, `currentNode=corruption`, `localNodeRole=login`, `localGpuVisibility=unavailable`, `gpu=NVIDIA RTX A6000`, `totalKnownGpus=3`, `activeGpuJobs=1` | warnings explain when local `nvidia-smi` is unavailable | Works |
| `/api/slurm` | `GET` | `SlurmWorkbench` | template inventory | returned template list including interactive, model server, eval, smoke, and placeholder templates | n/a | Works |
| `/api/slurm` | `POST render` | `SlurmWorkbench` | rendered script/command preview | returned rendered interactive `srun --pty` command with requested resources | explicit `400` on bad template id | Works |
| `/api/slurm` | `POST submit` on manual template | `SlurmWorkbench` | disabled/manual-only explanation | returned `ok=false` and explicit message that interactive requests must be launched manually | clear manual-only response | Works |
| `/api/model-registry` | `GET` | route-level suite data / future client use | registry entries | returned active base model plus planned future slots | n/a | Works |
| `/api/eval-diagnostics` | `GET` | route-level suite data / future client use | diagnostics summary | returned trace totals, confidence rows, diversity rows, failure rows | n/a | Works |
| `/api/model-geometry` | `GET` | `GeometryLab` data surface / future client use | geometry artifact | returned exploratory geometry scaffold with prompt trajectories | empty artifact handled at UI level | Works |
| `/api/eval-suites` | `GET` | `EvalSuiteCatalog` data surface / future client use | suite definitions | returned suite catalog with prompt families and scoring labels | n/a | Works |
| `/api/ledger` | `GET` | ledger route / future client use | traces, reports, imports | returned recent trace paths, reports, and import list | empty arrays if artifacts absent | Works |
| `/api/model-artifacts` | `GET` | future client use | artifact summary | now returns `{ ok, result }` wrapper with checkpoint/tokenizer/config metadata | fallback summary if import summary file missing | Works |

## Notable Actual Responses

`/api/server-intelligence` on the current app build:

- `hostname = segfault`
- `currentNode = corruption`
- `localNodeRole = login`
- `localGpuVisibility = unavailable`
- `modelServer.gpu = NVIDIA RTX A6000`
- `clusterInventory.totalKnownGpus = 3`
- `clusterInventory.activeGpuJobs = 1`

`/api/model-eval/generate`:

- live source label
- real text output
- latency recorded
- trace persisted

`/api/model-eval/next-token`:

- top-k tokens returned
- `France` present in the live result
- entropy / confidence / top-1 margin populated

## Failure Behavior Notes

- Live eval routes still fall back to snapshot artifacts honestly if the persistent GPU server is unavailable.
- Interactive GPU session requests are intentionally preview-only through the UI; the API returns a manual-launch explanation instead of pretending to submit them.
- `/api/model-test` is `POST`-only by design; `GET` returns `405 Method Not Allowed`.

## Remaining API Gaps

- The current live model server job was started before the expanded GPU-health telemetry patch, so `gpuMemoryTotal`, `gpuMemoryFree`, and `gpuUtilization` remain unavailable until that job is refreshed.
- Direct shell capture of the full `/api/model-eval/sentence-suite` JSON response was unstable in this terminal, but the route execution was confirmed through the newly written sentence-suite trace artifacts.
