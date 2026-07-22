# ML Workshop Full App Live QA Report

## Runtime Environment

- Slurm interactive GPU job: `32754`
- Node: `corruption`
- Allocation command:
  - `srun -p ocf-hpc --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=08:00:00 --pty bash -l`
- Micromamba environment:
  - `torch-gpu`
- Project root:
  - `/home/b/bl/bluetopazzz/mlworkshop`

### Live model server state

Verified during this QA pass:

- live server bound to `0.0.0.0:8011`
- control-host reachability from `segfault` to `http://corruption:8011` works
- `artifacts/runtime/runtime_state.json` refreshed to:
  - `job_id: 32754`
  - `node: corruption`
  - `device: cuda`
  - `health: healthy`
  - `checkpoint_step: 499999`
  - `gpu: NVIDIA RTX A6000`

Verified live health:

- `checkpoint_loaded: true`
- `tokenizer_loaded: true`
- `gpu_available: true`
- `runtime_ready: true`
- `device: cuda`
- `step: 499999`

## API QA Matrix

### `/api/model-eval/status`

- HTTP: `200`
- Result:
  - `status: ready`
  - `source: LIVE GPU`
  - `device: cuda`
  - `server_url: http://corruption:8011`
  - `generation_ready: true`
  - `next_token_ready: true`
- Frontend implication:
  - transformer page now starts from live-ready state instead of stale artifact-only status

### `/api/model-eval/generate`

- HTTP: `200`
- Verified result after fix:
  - `status: ok`
  - `source: LIVE GPU`
  - latency around `1302.9 ms`
  - token count `24`
- Sample preview:
  - `found that it contained a series of images of the moon and the Earth...`

### `/api/model-eval/next-token`

- HTTP: `200`
- Result:
  - `status: ok`
  - `source: LIVE GPU`
  - entropy present
  - confidence present
  - top-k tokens present
- Example top tokens for `Paris is the capital of`:
  - `the`
  - `France`
  - `Spain`
  - `Italy`
  - `South`

### `/api/model-eval/cloze`

- HTTP: `200`
- Result:
  - `status: ok`
  - `source: LIVE GPU`
  - `accuracy: 0.5`
  - `top_5_accuracy: 0.6666666666666666`
  - `avg_confidence: 0.3737161308526993`

### `/api/model-eval/sentence-suite`

- Execution path is live and trace-saving works.
- The saved wrapper trace under `artifacts/eval_runs/sentence_suite/` is `LIVE GPU` and contains:
  - `count: 5`
  - `summary.loop_risk: 0`
  - `summary.degeneration_warnings: 1`
  - per-result generated text and heuristics
- Shell-side direct parsing of the full response was unreliable in this environment, but sentence-suite traces increased and saved live outputs were verified from disk.

### `/api/model-eval/results`

- HTTP: `200`
- Verified dynamic count updates during QA:
  - before live QA: `150` saved traces
  - after live actions: `179` saved traces
- Final observed counts:
  - `generations: 82`
  - `next_token: 79`
  - `cloze: 8`
  - `sentence: 10`

### `/api/server-intelligence`

- HTTP: `200`
- Result:
  - `health: healthy`
  - `reachable: true`
  - `gpu: NVIDIA RTX A6000`
  - `gpu_memory_used: 1708261376`
  - `gpu_memory_total: 50899386368`
  - `activeGpuJobs: 1`
  - `queuedGpuJobs: 0`

### `/api/slurm`

- HTTP: `200`
- Template count: `8`
- Verified:
  - `interactive-gpu-session` exists
  - `run-training-placeholder` exists
- Render test succeeded for interactive GPU template with custom GPU/CPU/memory/time values
- Status test succeeded for job `32754`

### `/api/model-lineage`

- HTTP: `200`
- Active model:
  - `small_frontier_dense/base_pretrain/checkpoint_latest`
- Node count: `3`

### `/api/research-notes`

- HTTP: `200`
- Notes count: `2`
- Verified note persistence earlier and note retrieval during this pass

### `/api/ledger`

- HTTP: `200`
- Verified:
  - `reports: 11`
  - `notes: 2`
  - `lineage: 3`
  - `runtime_sessions: 2`

## Interactive Frontend QA

Verified against the real production frontend on `127.0.0.1:3000`:

- `/`
  - mission-control copy present
  - quick actions present
- `/transformer`
  - live status now renders `LIVE GPU`
  - transformer header present
  - route remains on live runtime instead of stale artifact-only mode
- `/hpc`
  - GPU/runtime panel present
  - recommendation engine present
  - Slurm launcher present
  - interactive session + training placeholder options visible
- `/physics-ai`
  - scientific ML page renders with isolated research sections
- `/ledger`
  - provenance header present
  - trace browser present
  - research-notes surface present

### Live feature exercise

Direct live API exercise confirmed:

- Generate returns fresh `LIVE GPU` text
- Next-token returns fresh `LIVE GPU` probabilities
- Cloze returns fresh `LIVE GPU` suite results
- Sentence-suite executes live and saves fresh live traces
- Eval counts increase after live actions without needing artifact regeneration

## Bugs Found

### 1. Stale runtime state from old job `32753`

Symptoms:

- `runtime_state.json` still pointed at job `32753`
- new interactive GPU allocation `32754` had no server
- frontend fell back to artifact mode

Fix:

- started a fresh live model server inside job `32754`
- refreshed runtime state to job `32754`

### 2. Frontend control host previously could not reach the live model server

Symptoms:

- `segfault` could not reach `http://corruption:8011`
- server-intelligence and model-eval status diverged in earlier passes

Fix:

- verified server bind on `0.0.0.0`
- verified `http://corruption:8011/health` and `/status` from `segfault`

### 3. Live generation incorrectly fell back to smoke artifact even when runtime was healthy

Root cause:

- `frontend/src/lib/liveModelServer.ts` used a hard `3000 ms` timeout for all live runtime calls
- `/generate` exceeded that timeout and fell back to artifact data

Fix:

- added per-endpoint timeouts:
  - `/generate`: `30000 ms`
  - `/sentence-suite`: `30000 ms`
  - `/cloze`: `15000 ms`
  - other live actions: `10000 ms`
  - health/status remain short probes

Result:

- `/api/model-eval/generate` now returns `LIVE GPU`

## Fixes Applied

- refreshed live runtime onto Slurm job `32754`
- verified control-host reachability to `corruption:8011`
- updated runtime-state truth through the live server
- fixed live inference timeout behavior in:
  - [frontend/src/lib/liveModelServer.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/liveModelServer.ts)
- rebuilt and restarted the production Next server on `127.0.0.1:3000`
- re-ran live API matrix after the fix

## Browser/Tunnel Verification

The user tunnel target remains:

- local `3050` -> `segfault:3000`

Verified production server on `segfault`:

- `next start --hostname 127.0.0.1 --port 3000`

Current active production session:

- frontend server session id `44123`

Important limitation:

- true click-level browser automation was not available in this terminal session
- verification was done against the real production frontend and APIs over HTTP on the tunneled port
- live feature correctness was established through the same API routes the UI calls, plus route HTML verification and trace updates on disk

## Tests Run

Inside `torch-gpu`:

- `pytest -q` -> `26 passed`
- `npm run lint` -> passed
- `npm run build` -> passed

## Remaining Issues

### 1. Sentence-suite shell-side response parsing was unreliable in this host environment

- the live sentence-suite definitely ran and saved live traces
- the wrapper trace structure on disk is valid and contains generated outputs plus heuristics
- my direct shell-side response parser for the full endpoint body was unstable here, so I treated trace persistence and saved live results as the authoritative confirmation

### 2. NVML remains unavailable in the interactive job

- `nvidia-smi` on `corruption` reported:
  - `Failed to initialize NVML: Driver/library version mismatch`
- the live server still reports truthful GPU memory through `torch.cuda.mem_get_info`
- GPU utilization stays `null`

### 3. Visual polish beyond HTTP verification still benefits from true manual browser review

- route content, status, APIs, and trace flow were verified
- fine-grained motion, spacing, and overflow behavior were not screenshot-verified in a browser automation environment

## Feature Visibility / Navigation Fix

### What was hidden

The internal transformer room split introduced a discoverability regression:

- the page defaulted to `Overview`
- major working tools appeared hidden behind the client-side room tabs
- the previous direct visibility of:
  - Free Generation Lab
  - Next Token Inspector
  - Cloze Suite
  - Sentence Suite
  - Eval Dashboard
  - Diagnostics
  - Geometry
  - Training Observatory
  became too easy to miss

### What was restored

I did **not** remove the internal tabs. Instead I made the working surfaces obvious again:

- added a sticky, stronger transformer tab bar
- added tab eyebrow labels inside each tab button
- added an Overview quick-actions panel
- added a `Where Things Moved` panel
- restored **Next Token Inspector visibility inside Playground** so prompt iteration is not split too aggressively
- added URL-selectable tabs via:
  - `/transformer?tab=overview`
  - `/transformer?tab=playground`
  - `/transformer?tab=evals`
  - `/transformer?tab=diagnostics`
  - `/transformer?tab=interpretability`
  - `/transformer?tab=training`

### Where each feature now lives

- Overview
  - model registry
  - base model console
  - quick action cards
  - where-things-moved guidance
- Playground
  - Model Evaluation Worksuite
  - Model Control Panel
  - Free Generation Lab
  - Next Token Inspector
- Evals
  - Next Token Inspector
  - Final Word / Cloze
  - Coherent Sentence Suite
  - Eval Dashboard
  - Post-training Eval Suites
- Diagnostics
  - Advanced Model Diagnostics
- Interpretability
  - 3D Geometry Lab
- Training
  - Training Observatory
  - Slurm reader / post-run evidence

### Verification

Verified on the running production frontend via HTTP on `127.0.0.1:3000`:

- `/transformer?tab=playground` renders:
  - `Model Control Panel`
  - `Free Generation Lab`
  - `Next Token Inspector`
- `/transformer?tab=evals` renders:
  - `Final Word Completion / Cloze`
  - `Coherent Sentence Test Suite`
  - `Evaluation Dashboard`
  - `POST-TRAINING EVAL SUITES`

Live API confirmation after the navigation fix:

- Generate -> `LIVE GPU`
- Next Token -> `LIVE GPU`
- Cloze -> `LIVE GPU`

Browser limitation remains the same:

- I could not perform true click-level browser automation in this terminal session
- verification was done through the real tunneled production server, explicit tab URLs, and the same live APIs the frontend uses
