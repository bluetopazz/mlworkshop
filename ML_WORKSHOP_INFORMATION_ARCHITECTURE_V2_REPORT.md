# ML Workshop Information Architecture V2 Report

## What Changed

ML Workshop was reorganized from a single stacked cockpit into a routed intelligence suite with clear page ownership:

- `/` for mission control and executive status
- `/transformer` for the LLM engineering workbench
- `/hpc` for cluster and Slurm operations
- `/physics-ai` for scientific ML research streams
- `/ledger` for traces, reports, and provenance

The refactor preserved the live GPU-backed inference harness, the persistent model server workflow, the evaluation surfaces, and artifact-backed fallback behavior.

## New Routing Structure

- `frontend/src/app/page.tsx`
  Mission control overview only. High-level runtime, model state, research streams, warnings, and quick actions.
- `frontend/src/app/transformer/page.tsx`
  Transformer training and evaluation workbench.
- `frontend/src/app/hpc/page.tsx`
  HPC and Slurm control center.
- `frontend/src/app/physics-ai/page.tsx`
  Scientific ML and Physics-AI laboratory.
- `frontend/src/app/ledger/page.tsx`
  Artifact and trace history surface.
- `frontend/src/components/RouteNav.tsx`
  Top-level route navigation with active state.

## Component Refactor

Reusable server-rendered panel components were extracted into:

- `frontend/src/components/SuitePanels.tsx`

This consolidates shared section framing and avoids duplicating old cockpit fragments across new routes. The global shell was also updated in:

- `frontend/src/app/layout.tsx`
- `frontend/src/app/globals.css`

The nav is now fixed and route-aware, with improved spacing, panel rhythm, and animation for section entry.

## What Moved

- Geometry lab moved into `/transformer` where transformer analysis belongs.
- Server intelligence, Slurm workbench, training observatory, Slurm log reader, and import ledger moved into `/hpc`.
- Physics-AI observatory, hybrid modeling, and scientific agent research surfaces moved into `/physics-ai`.
- Trace browsing, reports, and provenance history moved into `/ledger`.
- Overview no longer contains full eval panels, geometry blocks, or long artifact tables.

## State Contradictions Fixed

The truth-source hierarchy is now structurally cleaner because the pages separate concerns instead of layering conflicting states in one surface.

Operational hierarchy:

1. live runtime
2. persisted Slurm runtime state
3. latest smoke artifact
4. static artifact metadata

The live runtime on the transformer path was verified through the running app and API status surface with:

- `source_label = LIVE GPU`
- `metadata_ready = true`
- `tokenizer_ready = true`
- `torch_available = true`
- `checkpoint_loadable = true`
- `generation_ready = true`
- `next_token_ready = true`

This avoids the earlier mixed-message pattern where a page could imply healthy runtime while showing stale false readiness flags nearby.

## Geometry Integration

Geometry is no longer isolated as a generic add-on. It now lives under `/transformer` as part of the model analysis flow alongside:

- registry
- live runtime
- generation
- next-token inspection
- cloze and sentence evals
- diagnostics

This makes the geometry lab read as transformer interpretability infrastructure rather than dashboard decoration.

## UX Improvements

- Stronger top-level navigation with active route state.
- Cleaner overview page with only high-signal operational summaries.
- Better cognitive separation between model work, infrastructure work, scientific research, and historical provenance.
- Reduced duplicate registry/eval surfaces on the landing page.
- Improved spacing and visual grouping through updated global layout rules.
- Fixed-nav workstation feel rather than long anchor-linked page scrolling.

## Browser Verification

There is no browser automation tool in this terminal session, so verification was performed against a real running production Next server over HTTP on `127.0.0.1:3011`.

Verified routes:

- `/`
  Confirmed mission control copy, runtime summary, and quick actions.
- `/transformer`
  Confirmed active nav state plus `LIVE GPU`, `POST-TRAINING EVAL SUITES`, and `3D MODEL GEOMETRY LAB`.
- `/hpc`
  Confirmed active nav state plus `SERVER INTELLIGENCE`, `SLURM JOB ABSTRACTION`, and `TRAINING OBSERVATORY`.
- `/physics-ai`
  Confirmed active nav state plus `PHYSICS-AI OBSERVATORY` and `SCIENTIFIC AGENT PANEL`.
- `/ledger`
  Confirmed active nav state plus `LEDGER / ARTIFACTS` and `TRACE BROWSER`.

This verifies the routing split, page identity, and active navigation behavior through the actual running frontend, even though no screenshot-level browser automation was available.

## Tests

- `pytest -q`
  Passed: `23 passed`
- `npm run lint`
  Passed
- `npm run build`
  Passed

## Remaining Gaps

- Browser verification is HTTP-backed rather than screenshot-backed because no browser automation surface is available in this session.
- The platform still depends on the live Slurm runtime and artifact population quality already established in prior pushes; this refactor did not change model-serving logic.
- The repo currently contains many generated artifacts and prior integration changes that remain uncommitted and should be reviewed intentionally before any publish step.
