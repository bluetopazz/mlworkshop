# ML Workshop Frontier Physics Research Suite Report

Date: June 5, 2026

## Runtime Provenance

- Host: `corruption`
- GPU session / Slurm job: `32761`
- Python: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- PyTorch: `2.5.1`
- CUDA available in `torch-gpu`: `True`
- Node: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/node`
- Node version: `v24.13.0`
- npm version: `11.6.2`
- Live frontend: `http://127.0.0.1:3000`

## What Was Built

- Added real tensor-slice querying over exported `.npy` observatory volumes:
  - `scripts/query_physics_tensor_slice.py`
  - `/api/physics-ai/visualizations?tensorPath=...&datasetId=...&field=...&plane=...&depth=...`
- Upgraded `/physics-ai` comparison and visualization rooms to use real plane/depth-controlled tensor interrogation for:
  - `ground_truth`
  - `classical`
  - `hybrid`
  - `correction`
  - `improvement`
  - `classical_error`
  - `hybrid_error`
- Extended architecture observability beyond static payload cards:
  - animated operator graph/topology view
  - activation cinema from timestep-resolved rollout frames
  - latent evolution cinema from rollout-stage traces
  - timestep-resolved constraint activation view
- Added diagnostic scientific panels:
  - vorticity triptych
  - divergence triptych
  - energy spectrum chart
- Hardened artifact export so non-finite values are sanitized to JSON-safe `null` instead of crashing the live Next.js runtime.

## GPU-Backed Exports Executed

Executed in `torch-gpu` on `corruption` under job `32761`:

- `python scripts/export_physics_model_states.py`
- `python scripts/export_physics_architectures.py`
- `python scripts/export_physics_model_graphs.py`
- `python scripts/export_physics_visualization_artifacts.py`

New or materially upgraded artifact families now include:

- `artifacts/physics_ai/*/research_observatory/tensors/*.npy`
- `artifacts/physics_ai/*/research_observatory/slices/*/*.json`
- `artifacts/physics_ai/*/research_observatory/diagnostics/*.json`
- `artifacts/physics_ai/*/research_observatory/rollouts/trajectory_data.json`
- `artifacts/physics_ai/*/research_observatory/rollouts/rollout_metrics.json`
- `artifacts/physics_ai/*/research_observatory/latent_geometry/*.json`
- `artifacts/physics_ai/*/research_observatory/topology/*.json`
- `artifacts/physics_ai/model_states/*/hidden_rollouts/trajectory.json`
  - now includes `activation_frames`
  - now includes `latent_frames`
  - now includes `constraint_frames`
- `artifacts/physics_ai/model_graphs/*.json`

## Live Verification Evidence

Verified live on `127.0.0.1:3000`:

- `GET /physics-ai` -> `200`
- `GET /hpc` -> `200`
- `GET /ledger` -> `200`
- Tensor slice API example:
  - `GET /api/physics-ai/visualizations?tensorPath=artifacts/physics_ai/turbulence/169098b535563458/research_observatory/tensors/ground_truth.npy&datasetId=turbulence_gravity_cooling&field=vorticity&plane=xz&depth=10`
  - Result returned `ok: true` with real `grid`, `stats`, `plane`, and `depth`
- Rollout-temporal observability example:
  - `GET /api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/model_states/turbulence_hybrid/hidden_rollouts/trajectory.json`
  - Result returned `ok: true` and includes:
    - `activation_frames`
    - `latent_frames`
    - `constraint_frames`
- Latent/topology example:
  - `GET /api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/mhd/29ad6d8f0ea768fc/research_observatory/latent_geometry/spectral.json`
  - Result returned `ok: true`

## Validation Commands

Executed successfully in `torch-gpu`:

- `pytest -q`
  - Result: `43 passed`
- `cd frontend && npm run lint`
  - Result: passed
- `cd frontend && npm run build`
  - Result: passed

## Frontend/Backend Outcome

The system is now materially beyond the earlier placeholder/report state:

- `/physics-ai` no longer depends on one baked central slice per field
- architecture sections are now backed by real temporal rollout artifacts
- comparison and visualization rooms can interrogate real observatory tensors by plane and depth
- live route crashes from invalid JSON numeric values were fixed in the export pipeline

## Remaining Real Scientific Gaps

These are real remaining gaps, not environment excuses:

- The observatory is still not yet a full frontier-grade 3D scientific rendering system.
  - Missing: real streamline rendering, magnetic field-line rendering, richer volumetric overlays, shader-driven field animation
- MHD hybrid rollout is numerically unstable by step 3+ on the bounded replay sample.
  - This is truthfully represented now as `null` / degraded rollout values rather than crashing the route.
  - It is a scientific-model instability, not just a UI issue.
- No headless browser automation harness was available in the current runtime.
  - `npx` / Playwright was not available on this host path during validation.
  - Route/API/live-server verification was completed, but full click-through browser automation was not.
- The Architecture room is now timestep-aware, but still not a complete “computational cinema” system in the sense of fully spatial hidden-state movies across every block.

## Current Live Process

- Frontend live process restarted after final build
- Serving on: `127.0.0.1:3000`

## Honest Bottom Line

This pass resolved the major architectural mismatch between “real exported scientific tensors” and “frontend only showing summaries/cards.” The suite now exposes real tensor queries, real timestep-resolved activation/latent/constraint traces, real diagnostic panels, and live observatory payloads through `/physics-ai`.

The next frontier step is not more plumbing. It is richer scientific rendering:

- streamlines
- magnetic field lines
- denser volumetric comparison overlays
- stronger latent/topology animation
- more explicit instability-region rendering for MHD rollout failure
