# ML Workshop API / HPC / Frontend Hardening Report

## API Verification Matrix

The full route verification matrix is documented in:

- `ML_WORKSHOP_API_VERIFICATION_REPORT.md`

The core outcome is that the frontend-facing API surface is now complete for:

- live model eval status
- generate
- next-token
- cloze
- sentence-suite
- saved traces
- server intelligence
- Slurm templates and render/submit behavior
- model registry
- eval diagnostics
- geometry artifacts
- ledger/artifact history

## GPU / NVIDIA-SMI Diagnosis

The HPC page was previously trying to learn too much from the Next host itself. That is wrong in this deployment model.

Truthful diagnosis:

- Next is running on `segfault`, which behaves like a login/control node
- local `nvidia-smi` is unavailable there
- the live model runtime is on `corruption`
- cluster inventory is visible through Slurm
- runtime GPU identity is visible through runtime state and runtime health

Resulting fix:

- server intelligence now distinguishes local host visibility from allocated runtime visibility
- the HPC page shows:
  - host role
  - local GPU visibility
  - runtime GPU identity
  - runtime node
  - queue depth
  - cluster GPU inventory from `sinfo`
  - active GPU job count

Current truthful values on the latest verified build:

- host: `segfault`
- host role: `login`
- runtime node: `corruption`
- runtime GPU: `NVIDIA RTX A6000`
- known cluster GPUs: `3`
- active GPU jobs: `1`

Current limitation:

- `gpuMemoryTotal` and `gpuUtilization` are still `null` because the currently running model server job `32753` predates the expanded GPU telemetry patch. Relaunching the persistent model server from the updated code will populate those fields.

## Server Intelligence Fixes

Files:

- `frontend/src/lib/serverIntelligence.ts`
- `frontend/src/components/SuitePanels.tsx`
- `scripts/serve_model_eval.py`

What changed:

- normalized partition names so active GPU jobs are counted correctly
- added cluster GPU inventory parsing from `sinfo`
- added local-host vs live-runtime distinction
- added runtime GPU telemetry fields
- improved HPC panel wording so missing local `nvidia-smi` does not masquerade as total GPU absence

## HPC Job Launcher

Files:

- `frontend/src/lib/slurmJobs.ts`
- `frontend/src/app/api/slurm/route.ts`
- `frontend/src/components/SlurmWorkbench.tsx`

What changed:

- resource-configurable render path for:
  - interactive GPU session
  - persistent model server
  - eval smoke suite
  - cloze benchmark
  - sentence benchmark
  - checkpoint smoke
  - post-training placeholder
- explicit resource controls:
  - GPU count
  - memory
  - CPUs
  - time limit
  - partition
  - job name
- exact script/command preview before submission
- manual-only handling for interactive `srun --pty` requests
- status/log inspection field for submitted jobs

Verified behavior:

- render works
- manual interactive requests return a truthful `submit disabled` message
- no arbitrary shell execution is exposed

## Frontend Design Hardening

Files:

- `frontend/src/app/globals.css`
- `frontend/src/app/ledger/page.tsx`
- `frontend/src/components/SlurmWorkbench.tsx`
- `frontend/src/components/ModelEvalWorkbench.tsx`

What changed:

- strengthened `min-width: 0` and general text containment
- better wrapping for paths, code blocks, and dense cards
- added truncation styling for long paths and URLs
- improved button interaction states
- improved panel/card motion and route entry transitions
- improved launcher form layout and responsive collapse behavior
- kept the multi-room IA intact

## Motion Design Added

Added restrained motion with reduced-motion support:

- route/page fade
- panel entry animation
- card hover lift
- nav active-state transition
- button press motion
- shimmer loading blocks
- probability-bar interpolation
- animated generation caret

All motion is disabled under `prefers-reduced-motion`.

## Streaming Output Animation

This push did not introduce true backend token streaming.

What it does now:

- generation enters a loading state immediately
- returned text is revealed progressively after the full response arrives
- a caret pulse is shown during reveal
- a stop-animation button lets the user reveal the full response immediately
- the UI labels this honestly as `Animated after complete response`

This preserves truthful latency while making the interaction feel live.

## Browser QA

There is no browser automation tool in this terminal session, so QA used the real production frontend over HTTP on `127.0.0.1:3014` rather than screenshot-level automation.

Verified:

- `/`
  - active nav state
  - mission control content
- `/transformer`
  - active nav state
  - `LIVE GPU`
  - geometry section present inside transformer
- `/hpc`
  - active nav state
  - `SERVER INTELLIGENCE`
  - `HPC JOB LAUNCHER`
  - `TRAINING OBSERVATORY`
- `/physics-ai`
  - active nav state
  - isolated scientific ML content
- `/ledger`
  - active nav state
  - trace browser content

Also verified against live APIs:

- generation
- next-token
- cloze
- status
- server intelligence
- Slurm template render/manual-submit behavior

Sentence-suite execution was confirmed through newly written trace artifacts even though full shell capture of the JSON response was unstable in this terminal.

## Tests Run

- `pytest -q`
  - passed: `23 passed`
- `npm run lint`
  - passed
- `npm run build`
  - passed

## Remaining Issues

- The active model server job must be relaunched from the updated runtime code to expose total GPU memory and utilization in `/health`.
- Browser QA is HTTP-backed rather than screenshot-backed because no browser automation surface is available in this session.
- I did not submit a new GPU job from the launcher for final verification because that would consume additional scheduled resources; the explicit render path and manual-disabled path were verified end-to-end.

## Model Eval Split-State Fix

### Root Cause

The transformer route was using two different boot paths:

- the page header used server-rendered live server intelligence
- `ModelEvalWorkbench` booted from client-local `null` state and waited for a client fetch to `/api/model-eval/status` and `/api/model-eval/results`

If that client bootstrap had not completed yet, or failed silently, the workbench stayed on its default fallback values:

- `false` readiness booleans
- `Source: Not yet run`
- empty saved traces

That created a contradictory page where the transformer header, registry, and diagnostics all showed live runtime evidence while the workbench still looked stale.

There was also a second mismatch:

- diagnostics read the full `model_eval_results.jsonl`
- the workbench results loader truncated to the latest `80` rows

So even when the workbench loaded, its trace totals could still disagree with diagnostics.

### Canonical Status Source

The canonical workbench boot data is now server-rendered from:

1. `getStatusPayload()` in `frontend/src/lib/modelEvalGateway.ts`
2. `getResultsPayload()` in `frontend/src/lib/modelEvalGateway.ts`

Those are passed directly from:

- `frontend/src/app/transformer/page.tsx`

into:

- `frontend/src/components/ModelEvalWorkbench.tsx`

The client component still refreshes from the same API endpoints after mount, but it no longer starts from stale false/null placeholders.

### Components Fixed

- `frontend/src/app/transformer/page.tsx`
  - now loads canonical eval status/results server-side
  - uses canonical source label in the header
- `frontend/src/components/ModelEvalWorkbench.tsx`
  - now hydrates from `initialRuntime` and `initialResults`
  - uses canonical source/server/device/queue data
  - uses full results summary instead of empty defaults
  - shows full trace totals including cloze and sentence suite wrapper traces
- `frontend/src/lib/modelEvalGateway.ts`
  - results payload now includes explicit counts for:
    - total traces
    - generations
    - next-token traces
    - cloze traces
    - sentence-suite traces
    - failures
- `frontend/src/lib/evalArtifacts.ts`
  - removed the hidden `80`-trace cap so the workbench reads the same full trace store as diagnostics

### Browser Verification Results

Verified against a fresh production server on `127.0.0.1:3016`:

- `/transformer` server-rendered HTML now contains:
  - `Metadata true`
  - `Tokenizer ready true`
  - `Torch ready true`
  - `Loadable true`
  - `Generation ready true`
  - `Source LIVE GPU`
- workbench saved traces now match diagnostics:
  - workbench `Saved traces = 129`
  - diagnostics `traces = 129`
- workbench counts also matched diagnostics-compatible categories:
  - `Generations = 67`
  - `Top-token traces = 50`
  - `Cloze traces = 4`
  - `Sentence suites = 8`
- live generate endpoint verified:
  - real generated output returned from `LIVE GPU`
- live next-token endpoint verified:
  - real top-k probabilities returned from `LIVE GPU`

I could not perform true click-level browser automation through the tunnel because there is no browser automation tool in this terminal session. Verification was done against the actual production frontend and live APIs over HTTP.

## Interactive Eval UI State Fix

### Root Cause

After the split-state repair, the workbench still had a second UI-only issue:

- the backend was producing fresh live results
- traces were saving correctly
- dashboard counts were updating
- but the active interactive panels depended too heavily on raw per-route response shape and on the saved-trace refresh below them

That made the page feel like only the ledger updated, while the active panel state was too brittle:

- next-token display relied on top-level `top_tokens` only
- cloze and sentence active areas stored only the `results[]` arrays, losing wrapper metadata like source, timestamp, and summary
- the panel refresh path updated trace counts, but did not intentionally normalize each active panel’s local display state

### Components Fixed

- `frontend/src/components/ModelEvalWorkbench.tsx`
  - next-token panel now falls back to `metadata.top_tokens` if needed
  - cloze and sentence suite panels now store full suite wrapper objects, not only result arrays
  - active panels now display:
    - source
    - timestamp
    - summary metrics
    - normalized result lists
  - generation panel now shows timestamp in its active output metadata
  - results refresh now also refreshes canonical runtime status after each successful action
  - added explicit success feedback: `Last action: ... completed.`
- `frontend/src/lib/modelEvalGateway.ts`
  - results summary remains canonical for trace counts
- `frontend/src/lib/evalArtifacts.ts`
  - full trace visibility preserved for dashboard consistency

### Verified Behavior

Verified against the production frontend/API stack:

- generate endpoint returns live generation records with:
  - `generated_output`
  - `latency_ms`
  - `checkpoint_step`
  - `sourceLabel = LIVE GPU`
- next-token endpoint returns immediate top-k token data with:
  - top-level `top_tokens`
  - entropy / confidence / top-1 margin
  - `sourceLabel = LIVE GPU`
- cloze endpoint returns wrapper summary plus per-case result records
- sentence-suite endpoint writes valid suite wrapper traces with result lists and heuristics
- after successful actions, saved-trace counts update without a page reload

### Browser Verification

I do not have a browser automation tool in this terminal session, so I could not perform true click-level tunnel interaction myself.

What I verified from the real running production app and live APIs:

- `/transformer` server-rendered HTML shows the corrected live readiness state
- live generate and next-token API calls return the exact fields the active panels now render from
- cloze and sentence-suite artifacts have the exact wrapper/result shape the active panels now use
- dashboard counts update from the same refreshed trace store after successful evals

So the code path that previously depended on passive ledger updates is now explicitly wiring live action responses into the active panel state.
