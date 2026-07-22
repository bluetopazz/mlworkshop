# ML Workshop Physics-AI Workbench Report

## Scope

Implemented the first bounded Physics ML workbench for:

- `turbulence_gravity_cooling`
- `MHD_64`

The implementation is intentionally truthful:

- no arbitrary notebook execution
- no raw shell execution from the frontend
- no fake live training claims on the login host
- approved experiment definitions only

## What Was Added

### Physics module layer

Added a new `physics_ai/` package with:

- dataset schema loading and canonical sample caching
- turbulence and MHD dataset adapters
- model-family descriptors for classical, hybrid, and Well baselines
- loss-term descriptors
- visualization artifact builders
- experiment family catalog
- shared run/report/visualization schemas

### Physics runtime and registry

Added:

- `mlworkshop_intel/physics_registry.py`
- `mlworkshop_intel/physics_artifacts.py`
- `mlworkshop_intel/physics_runtime.py`
- `scripts/run_physics_worker.py`
- `scripts/serve_physics_ai.py`
- `scripts/start_physics_server.slurm`

This runtime supports:

- approved experiment lookup
- bounded run creation
- manifest/report/metrics/visualization writes
- comparison artifact creation
- runtime state persistence

## Truthful Bootstrap Strategy

The first implementation uses the existing adjacent `HybridNets` artifacts as the initial scientific source of truth.

Imported local reference runs:

- turbulence baseline
- turbulence hybrid
- MHD baseline
- MHD hybrid

Imported published Well references:

- turbulence ConvNext U-Net benchmark
- MHD ConvNext U-Net benchmark

All imported runs are normalized into:

- `artifacts/physics_ai/turbulence/<run_id>/`
- `artifacts/physics_ai/mhd/<run_id>/`
- `artifacts/physics_ai/comparisons/`

Each run writes:

- `manifest.json`
- `report.json`
- `metrics.json`
- `visualizations.json`

## Frontend Changes

### `/physics-ai`

Replaced the metadata-only page with a real workbench:

- overview cards
- approved experiment launcher
- recent run list
- comparison cards
- field-slice visualization surface
- artifact-backed 3D point-volume surface
- provenance/report cards
- science-agent visibility panel without launch controls

### `/hpc`

Added physics runtime visibility:

- physics control-service panel
- recent physics run provenance
- physics runtime also appears in the session story via `hpcSessions.ts`

### `/ledger`

Added physics provenance surfaces:

- physics runs
- physics comparisons
- runtime linkage alongside existing transformer provenance

## Experiment Registry and Slurm Templates

Extended both frontend and backend registries with:

- `start-physics-server`
- `run-turbulence-baseline`
- `run-turbulence-hybrid`
- `run-mhd-baseline`
- `run-mhd-hybrid`
- `run-well-fno-baseline`
- `run-well-tfno-baseline`
- `run-well-unet-baseline`

These are bounded experiment definitions. The frontend does not launch arbitrary dataset/model combinations.

## Visualization Support

Frontend-visible visualizations now come from precomputed artifact payloads:

- 2D central slice grids from quartet `.npz` data
- sparse 3D point-volume descriptors
- metric/report comparison summaries

The current visualization layer is honest about limitations:

- notebook-imported runs expose real source-field visualization artifacts
- published Well baselines expose metric provenance but not raw prediction volumes
- the frontend labels differing metric families instead of treating them as directly comparable

## Verification

Verified successfully:

- `pytest -q`
- `frontend` ESLint via `./node_modules/.bin/eslint src --max-warnings=0`
- `frontend` production build via `npm run build` inside `torch-gpu`

Results:

- `35 passed`
- ESLint passed
- Next build passed

## Current Limitation

This v1 Physics-AI workbench is a bounded orchestration and comparison layer, not yet a live training runtime for the login host.

The next implementation step should be:

1. replace reference-import workers with real approved experiment runners on compute
2. add richer per-model predicted volume artifacts
3. move the first notebook logic into fully runnable module-backed training/eval paths
