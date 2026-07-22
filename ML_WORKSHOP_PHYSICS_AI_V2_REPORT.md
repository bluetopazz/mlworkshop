# ML Workshop Physics-AI v2 Report

## Scope

This implementation upgrades `/physics-ai` from a metadata-oriented viewer into a five-room scientific workbench:

- `Overview`
- `Experiments`
- `Comparison`
- `Visualization`
- `Reports`

The v2 system remains scientifically honest:

- no notebook execution from the browser
- no fake prediction tensors
- no hidden launches
- no mixing notebook-native metrics with published Well benchmark metrics

## Implemented Backend Changes

### Physics artifact contract

Extended run artifacts now include:

- `comparison_bundle.json`
- `timeseries_metrics.json`
- `diagnostics.json`

and per-run derived bundles:

- `field_bundle/<field>/<timestep>.json`
- `volume_bundle/<field>.json`

Truth levels are explicit:

- `comparison_ready`
- `report_only`

Current imported HybridNets-backed runs remain `report_only`, because aligned prediction tensors are not available on this host without unsafe or failing checkpoint loads. The UI reflects that truth directly.

### Runtime and manifest upgrades

Updated:

- [mlworkshop_intel/physics_runtime.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_runtime.py)
- [mlworkshop_intel/physics_artifacts.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_artifacts.py)
- [mlworkshop_intel/physics_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_registry.py)
- [physics_ai/schemas.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/schemas.py)

Run manifests now carry:

- `comparison_readiness`
- `artifact_completeness`
- `supports_direct_comparison`
- `metric_family`
- `hpc_resources`
- `diagnostics_summary`
- `launch_config`
- `launch_mode`

The runtime also auto-upgrades older v1 run folders into the richer v2 contract when they are read.

### Launch preview and bounded HPC controls

Updated:

- [scripts/run_physics_worker.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_physics_worker.py)
- [scripts/serve_physics_ai.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/serve_physics_ai.py)
- [frontend/src/app/api/physics-ai/launch/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/launch/route.ts)

Launches now support:

- resource presets
  - `quick_debug`
  - `research_standard`
  - `heavy_training`
  - `multi_gpu`
- explicit overrides
  - GPU count
  - CPU count
  - memory
  - wall time
  - environment
- render-before-submit preview

## Implemented Frontend Changes

### Workbench redesign

Rebuilt:

- [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx)

Added:

- internal room tabs
- motion transitions with `framer-motion`
- experiment launcher with HPC resource controls
- run table with report/comparison actions
- comparison toolbar with dataset, field, timestep, and badge state
- truthful side-by-side comparison panels
- rollout reference chart
- artifact-backed 3D sparse volume viewer via `three` + `@react-three/fiber` + `@react-three/drei`
- report/export room

### Design system and layout hardening

Extended:

- [frontend/src/app/globals.css](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/globals.css)

Added:

- room tab styling
- panel hierarchy
- comparison layouts
- responsive experiment/report tables
- heatmap/chart styling
- honest unavailable states
- volume panel styling

### API and data-layer expansion

Updated:

- [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- [frontend/src/app/api/physics-ai/status/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/status/route.ts)
- [frontend/src/app/api/physics-ai/reports/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/reports/route.ts)

The frontend data layer now normalizes both old v1 and new v2 physics artifacts so the workbench stays usable against historical runs.

## Scientific Honesty Notes

### What works now

- Researcher can quickly see:
  - current runtime state
  - latest dataset summaries
  - best model labels
  - failure-mode attention items
  - metric-family distinctions
  - report/export provenance
- Direct artifact-backed slice viewing works for reference quartets.
- Artifact-backed sparse 3D viewing works for available reference volumes.
- Published Well references are clearly labeled as benchmark-only reference metrics.

### What is still intentionally unavailable

- Direct per-pixel `truth / classical / hybrid / difference` prediction panels for current notebook runs
- Direct classical-vs-hybrid error heatmaps
- True rollout curves for notebook-native runs

These are unavailable because the current host kills checkpoint loads and cached tensor exports with exit `137`, so aligned prediction tensors cannot be generated safely here today. The UI explicitly reports `report_only` in that state instead of fabricating comparisons.

## Verification

Executed:

- `pytest -q tests/test_physics_runtime.py`
- `python3 -m py_compile mlworkshop_intel/physics_runtime.py scripts/run_physics_worker.py scripts/serve_physics_ai.py`
- `frontend` lint:
  - `./node_modules/.bin/eslint src --max-warnings=0`
- `frontend` build:
  - `npm run build`

Live QA performed:

- `/api/physics-ai/status` returns v2 summary keys including:
  - `datasetSummaries`
  - `attentionItems`
- `/api/physics-ai/reports` returns real artifact-backed report rows
- `/api/physics-ai/comparisons` returns normalized v2 comparison objects
- `/api/physics-ai/launch` render-preview path works with bounded resource payloads
- `/physics-ai` returns `200 OK`

## Current Runtime

The refreshed dev server is running on:

- `http://127.0.0.1:3000`

Session:

- `70276`

## Recommended Next Step

The next meaningful upgrade is not more UI chrome. It is exporting aligned prediction tensors for:

- ground truth
- classical prediction
- hybrid prediction

for at least one MHD sample and one turbulence sample, so `comparison_ready` can become true for notebook-native runs and the side-by-side scientific panels can graduate from honest-unavailable to direct diagnosis.
