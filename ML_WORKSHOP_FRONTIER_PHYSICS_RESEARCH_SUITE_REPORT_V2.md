# ML Workshop Frontier Physics Research Suite Report V2

Date: June 5, 2026

## Runtime Provenance

- Host: `corruption`
- GPU session / Slurm job: `32761`
- Python env: `micromamba activate torch-gpu`
- Python binary: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- PyTorch: `2.5.1`
- CUDA available: `True`
- Node binary: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/node`
- Node version: `v24.13.0`
- npm version: `11.6.2`
- Live frontend: `http://127.0.0.1:3000`

## What Was Built In V2

- Added real in-plane vector-field export to the tensor query path in [scripts/query_physics_tensor_slice.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/query_physics_tensor_slice.py).
  - Supports `vectorField=velocity|magnetic|off|auto`
  - Returns:
    - `u_grid`
    - `v_grid`
    - `magnitude_grid`
    - downsampled `arrows`
    - derived `streamlines`
- Extended the visualization API to pass vector-basis requests through:
  - [frontend/src/app/api/physics-ai/visualizations/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/visualizations/route.ts)
  - [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- Added real flow/topology rendering to [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx).
  - new `FlowFieldScene`
  - flow-basis selector
  - turbulence velocity-flow scenes
  - MHD magnetic-flow scenes
  - flow rows in both `Comparison` and `Visualization`
- Added styling/motion support in [frontend/src/app/globals.css](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/globals.css) for:
  - streamline animation
  - directional glyphs
  - flow legends

## Artifact/Export Repairs

- Fixed JSON truthfulness in:
  - [scripts/export_physics_model_states.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_model_states.py)
  - [scripts/export_physics_visualization_artifacts.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_visualization_artifacts.py)
- Booleans were being serialized as `1` / `0` because `bool` was falling through the integer sanitizer path.
- Added explicit boolean handling so observatory payloads now preserve:
  - `available: true|false`
  - latent/export availability flags
  - manifest truthfulness required by tests
- Added `available` to model-state manifests and reference manifests.
- Re-ran exports inside the active allocation rather than on the control host:
  - `srun --jobid=32761 --overlap ... python scripts/export_physics_model_states.py`
  - `srun --jobid=32761 --overlap ... python scripts/export_physics_architectures.py`
  - `srun --jobid=32761 --overlap ... python scripts/export_physics_visualization_artifacts.py`

## GPU-Backed Execution

Executed inside job `32761`:

- `python scripts/export_physics_model_states.py`
- `python scripts/export_physics_architectures.py`
- `python scripts/export_physics_visualization_artifacts.py`

Relevant observability families now include:

- `artifacts/physics_ai/*/research_observatory/tensors/*.npy`
- `artifacts/physics_ai/*/research_observatory/slices/*/*.json`
- `artifacts/physics_ai/*/research_observatory/diagnostics/*.json`
- `artifacts/physics_ai/*/research_observatory/rollouts/*.json`
- `artifacts/physics_ai/*/research_observatory/latent_geometry/*.json`
- `artifacts/physics_ai/*/research_observatory/topology/*.json`
- `artifacts/physics_ai/model_states/*/hidden_rollouts/trajectory.json`
- `artifacts/physics_ai/model_graphs/*.json`

## Live Verification Evidence

Verified against the live server on `127.0.0.1:3000`:

- Vector-slice API, turbulence:
  - `GET /api/physics-ai/visualizations?...field=velocity_magnitude&plane=xz&depth=10&vectorField=velocity`
  - Result:
    - `ok: true`
    - `basis: velocity`
    - `arrow_count: 256`
    - `streamline_count: 15`
- Vector-slice API, MHD:
  - `GET /api/physics-ai/visualizations?...field=magnetic_magnitude&plane=yz&depth=8&vectorField=magnetic`
  - Result:
    - `ok: true`
    - `basis: magnetic`
    - `arrow_count: 256`
    - `streamline_count: 15`
- Live process restarted after the final build and is serving on `127.0.0.1:3000`.

Saved browser evidence from the live UI:

- [architecture_operator_flow.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/architecture_operator_flow.png)
- [architecture_activations.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/architecture_activations.png)
- [architecture_latent_geometry.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/architecture_latent_geometry.png)
- [comparison_turbulence.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/comparison_turbulence.png)
- [visualization_turbulence_flow.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/visualization_turbulence_flow.png)
- [visualization_mhd_magnetic_flow.png](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/visualization_mhd_magnetic_flow.png)
- [physics_ai_dom_snapshot.html](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/browser_evidence/physics_ai_dom_snapshot.html)

These captures were taken by opening the live `/physics-ai` page in headless Chrome, switching rooms and tabs, and saving the resulting rendered UI.

## Validation

Executed successfully:

- `pytest -q`
  - Result: `43 passed`
- `cd frontend && npm run lint`
  - Result: passed
- `cd frontend && npm run build`
  - Result: passed

## Current Scientific Findings

From the current observatory verdicts:

- `turbulence_gravity_cooling`
  - best model: `physics_nn`
  - best field: `temperature`
  - weakest field: `density`
  - first instability step: `11`
  - rollout summary:
    - step 1 relative error: `0.0322`
    - step 5 relative error: `0.0644`
    - step 10 relative error: `0.1341`
    - step 20 relative error: `0.2806`
  - verdict: hybrid helps, but long-horizon degradation is still real

- `MHD_64`
  - best model: `classical`
  - best field: `density`
  - weakest field: `velocity_x`
  - first instability step: `0`
  - rollout summary:
    - step 1 relative error: `69200.125`
    - later bounded-horizon values degrade to `null` after sanitization
  - verdict: current hybrid MHD replay is scientifically unstable on the bounded sample and should not be oversold

## Frontend Outcome

The observatory is now materially beyond scalar heatmaps + cards:

- comparison and visualization rooms can show:
  - synchronized scalar slices
  - correction/improvement slices
  - real in-plane vector flow
  - derived streamlines
  - directional glyph fields
- turbulence now reads as transport structure
- MHD now reads as magnetic topology structure
- the same tensor bundle drives both scalar and vector views

## Performance Observations

- `next build` completes cleanly on the `torch-gpu` toolchain.
- The vector-flow query path is lightweight enough for live use because it derives 2D payloads from exported `.npy` volumes on demand rather than pushing full 3D tensors into the browser.
- Full page-body fetch verification for `/physics-ai`, `/hpc`, and `/ledger` was unstable from the local control-shell harness on this host; lighter API and live-process verification succeeded. This is a verification-harness limitation, not a compile failure.

## Remaining True Scientific Limitations

- The suite still is not yet a full 3D field-line / streamline / volumetric scientific renderer.
  - Missing:
    - true 3D magnetic field lines
    - particle advection in 3D
    - volumetric correction overlays
    - shader-driven topology morphing
- Operator attribution is still indirect.
  - We have correction summaries and constraint traces, but not yet a true component-attribution observatory showing backbone vs projection vs correction-branch contribution over space-time.
- MHD hybrid remains scientifically unstable on the bounded replay sample.
  - This is now represented truthfully rather than crashing or being hidden.
- Full browser click-through automation was still not available in the current host path.
  - The live app, live API, lint, build, and test paths were verified.

## Bottom Line

V2 moved the observatory from “real tensors rendered mostly as scalar summaries” to “real tensors rendered as both scalar fields and physics-native flow structure.” The meaningful new capability is that `/physics-ai` can now expose transport and magnetic topology cues directly from the live tensor exports, which is substantially closer to a scientific reasoning surface than the previous dashboard-like state.
