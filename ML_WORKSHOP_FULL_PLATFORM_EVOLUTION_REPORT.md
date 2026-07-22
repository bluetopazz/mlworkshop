# ML Workshop Full Platform Evolution Report

## Executive Summary

ML Workshop was advanced from a route-split prototype into a more complete multi-room intelligence engineering suite. The major additions in this pass were:

- transformer internal room navigation
- model lineage scaffolding
- research-memory persistence
- richer ledger filtering and provenance surfaces
- HPC recommendation guidance
- expanded Slurm launcher coverage, including a training placeholder template
- stronger route/API alignment for the new lineage, notes, and ledger surfaces
- a stricter truth model for runtime reachability

The code and build are healthy. The current operational limitation is that the persistent model-server job recorded in `artifacts/runtime/runtime_state.json` is **not reachable from the Next.js control host**, so the model-eval gateway honestly falls back to snapshot artifacts right now instead of pretending live GPU interactivity.

## HPC Command Center

`/hpc` now includes:

- `ServerIntelligencePanel` with explicit local-host vs allocated-runtime distinction
- `HpcRecommendationPanel` with transparent queue/runtime heuristics
- truthful reachability surfacing for the model server

Current verified state on June 3, 2026:

- model-server job state recorded in runtime artifacts: `job_id=32753`, node `corruption`
- server-intelligence API on port `3000` reports:
  - `health: "unreachable"`
  - `reachable: false`
- model-eval status API on port `3000` reports:
  - `status: "artifact_only"`
  - `source: "Slurm smoke #32750 on corruption"`
  - runtime note explaining live server reachability failure

This removed the previous contradiction where infrastructure surfaces implied live availability while the eval gateway was actually falling back.

## Slurm Launcher

`/hpc` now supports a stronger template-driven launcher:

- interactive GPU session
- persistent model server
- eval smoke suite
- cloze benchmark
- sentence benchmark
- checkpoint smoke test
- post-training placeholder
- training placeholder

Changes:

- added environment selection to the launcher
- added resource validation for `timeLimit`, `jobName`, and env name
- added `scripts/training_placeholder.slurm`
- kept submission explicit and template-bounded

Verified on port `3000`:

- `/api/slurm` exposes `run-training-placeholder`
- render request for `run-training-placeholder` succeeds and returns a script

## Transformer Lab Refactor

`/transformer` now has internal room navigation through `TransformerRoom`:

- Overview
- Playground
- Evals
- Diagnostics
- Interpretability
- Training

What moved:

- Overview: registry + base-model summary
- Playground: generation workbench
- Evals: next-token/cloze/sentence workbench + suite catalog
- Diagnostics: trace-level diagnostics
- Interpretability: geometry lab
- Training: observatory + Slurm reader

This reduced the “single stacked cockpit” effect without collapsing existing functionality.

## Streaming Inference UX

The generation surface keeps the previously added progressive reveal behavior:

- loading skeleton
- animated after-response text reveal
- stop-animation control
- latency/token/config metadata

This remains presentation-side animation, not true token streaming.

## Model Comparison

The model registry now includes:

- compare-mode scaffold
- future-model slots
- honest “planned / not registered” states

No fake second-model output is shown when only the base checkpoint exists.

## Experiment Lineage

Added:

- `artifacts/model_registry/model_lineage.json`
- `/api/model-lineage`
- lineage rendering inside the registry workbench

Current lineage:

- Base Model root
- Future SFT child slot
- Future Preference-Tuned child slot

## Eval Suite System

Enhancements:

- suite catalog now reads saved suite-run artifacts if present
- suite history is shown as provenance, not as a replacement for live inference
- room structure separates suite definitions from playground state

No fake suite-run artifacts were invented. If `artifacts/eval_runs/suites/` is empty, the UI says so.

## Diagnostics

Existing diagnostics remain active and were preserved:

- confidence / entropy
- diversity
- failure clustering scaffold
- trace totals

These continue to read saved traces rather than requiring additional expensive model runs.

## Geometry Lab

Interpretability remains explicitly exploratory:

- geometry still lives inside `/transformer`
- projection artifacts remain sample/scaffold based
- no topology claims are made

## Training Observatory

The training room now sits under transformer internal navigation while the main HPC page still carries operational observability. The observatory remains useful even when copied metrics are missing, because it shows:

- expected sync root
- copied-metric behavior
- smoke/runtime context

## Research Memory

Added:

- `artifacts/research_notes/notes.json`
- `/api/research-notes`
- `ResearchNotesPanel` in `/ledger`

Verified:

- POST to `/api/research-notes` on port `3000` succeeded
- a verification note was saved
- ledger API now reports `notes: 2`

## Design System Changes

Global frontend hardening in `globals.css`:

- sub-navigation pills for transformer internal sections
- tab surface styling
- comparison / lineage / filter layouts
- stronger containment for new ledger and registry surfaces
- preserved motion conventions with restrained transitions

## Ledger Improvements

`/ledger` now includes:

- `LedgerWorkbench`
- filtered trace browsing
- reports + runtime sessions + Slurm logs
- lineage summary
- research notes surface

Verified on port `3000`:

- page contains `Trace, Artifact, and Memory Browser`
- page contains `Research Notes Layer`
- ledger API exposes research notes, lineage, runtime sessions, and Slurm logs

## Browser Verification

True click-level browser automation was **not available** in this terminal session. Verification was done against the real production frontend and APIs on the tunneled target `http://127.0.0.1:3000`.

Verified over HTTP:

- `/`
- `/transformer`
- `/hpc`
- `/physics-ai`
- `/ledger`
- `/api/server-intelligence`
- `/api/model-lineage`
- `/api/research-notes`
- `/api/ledger`
- `/api/slurm`

Verified route content:

- transformer renders workbench content and generation/token-inspector labels
- HPC renders GPU/server intelligence, recommendations, and Slurm launcher
- ledger renders trace browser + research notes

Verified operational truth:

- server intelligence now reports the runtime as unreachable from the Next host
- model-eval status now matches that truth and reports artifact fallback

## Tests Run

Inside `torch-gpu`:

- `pytest -q` -> `26 passed`
- `npm run lint` -> passed
- `npm run build` -> passed

## What Is Still Partial

- The persistent model server job exists, but the Next.js control host cannot currently connect to `http://corruption:8011`.
- Because of that, model-eval actions through the frontend API are currently using honest snapshot fallback instead of live GPU inference.
- True token-streaming backend support is still not implemented.
- Suite-run persistence under `artifacts/eval_runs/suites/` is scaffolded but not yet driven by a dedicated multi-suite runner.
- Browser verification was HTTP-based rather than automation-based.

## Next Push

Highest-value next step:

1. Fix control-host reachability to the persistent model server.

Practical directions:

- establish a safe local proxy/tunnel from the login/control host to the Slurm compute-node model server
- or change runtime publication so the Next host can reach the server directly
- then re-verify `/api/model-eval/status`, `/generate`, `/next-token`, `/cloze`, and `/sentence-suite` returning `LIVE GPU`

Once that is solved, the current room architecture is ready to operate as a true live-first suite rather than an artifact-first fallback.
