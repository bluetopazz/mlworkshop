# ML_WORKSHOP_PHYSICS_OPERATOR_VISUALIZATION_REPORT

## Operator Visualization

Implemented a real operator-intelligence refactor in code rather than another architecture-card pass.

Core changes:

- added traceable operator contracts and `forward_with_trace()` paths in [physics_ai/inference_models.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/inference_models.py)
- added NumPy-side trace scaffolding for turbulence and MHD checkpoint replay in [physics_ai/numpy_inference.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/numpy_inference.py)
- expanded the Architecture room in [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx) to include:
  - `Overview`
  - `Operator Flow`
  - `Activations`
  - `Latent Geometry`
  - `Correction Dynamics`
  - `Physics Constraints`
  - `Failure Modes`
  - `Rollout Dynamics`
  - `Comparison`
- fixed the dataset-specific state-bundle selection bug for `classical_baseline`

This means the frontend can now reason about a physics model as an operator pipeline instead of a static block summary.

## Neural Geometry

Implemented:

- stage-level latent/activation projection helpers in [physics_ai/numpy_inference.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/numpy_inference.py)
- rollout/error projection payload schema in [scripts/export_physics_model_states.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_model_states.py)
- latent-geometry and rollout-dynamics surfaces in [PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx)

What is real:

- the export architecture now exists in code
- the frontend sections for geometry and rollout observability now exist and handle truthful unavailable states

What is not real on this host:

- actual exported hidden-state manifolds
- actual exported checkpoint-replay latent trajectories

Reason:

- checkpoint replay and even bare `torch` import are being killed with exit `137` on this host

## Latent Space

Implemented:

- `latent_trajectory` payload generation in the trace path
- frontend projection rendering through `ProjectionPlot`
- phase-space proxy rendering path

Current runtime truth:

- architecture metadata now points to the latent export path
- architecture metadata explicitly says replay/export is blocked on this host

## Activations

Implemented:

- activation export scaffold in [scripts/export_physics_model_states.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_model_states.py)
- activation-atlas rendering path in [PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx)
- architecture metadata now describes activation export availability honestly

Current runtime truth:

- no real activation tensors were exported on this host
- the UI reports that the export path exists but replay is blocked here

## Correction Fields

Implemented:

- `Correction Dynamics` section in the Architecture room
- correction-summary rendering through `CorrectionSummary`
- correction-path metadata is shown side by side with classical-vs-hybrid operator flow

Current runtime truth:

- the frontend path is ready to render aligned correction payloads
- real aligned `NN prediction - classical prediction` exports were not generated on this host because replay failed before export

## Physics Constraint Visualizations

Implemented:

- dedicated `Physics Constraints` section
- `ConstraintObservatory` rendering path
- architecture-level physics-entry-point display

Current runtime truth:

- existing artifact-backed constraint summaries still load
- no new per-timestep replay-derived constraint traces were exported on this host

## Failure Mode Analysis

Implemented:

- `Failure Modes` section now combines:
  - architecture hypotheses
  - comparison-backed failures
  - failure summary payloads when available

This is now a real operator debugging surface instead of a generic report excerpt.

## Classical vs NN Operator Comparison

Implemented:

- classical-vs-selected operator flow comparison in the Architecture room
- correction-path comparison
- stronger linkage from architecture to comparison verdict and dominant failure

This is live in `/physics-ai`.

## Geometry / Topology Views

Implemented in code:

- projection payload schema
- phase-space proxy section
- rollout-dynamics section

Not exported on this host:

- hidden-state trajectory geometry
- topology drift exports
- correction-field spatial tensors

Reason:

- checkpoint replay/export is blocked by environment kills before those artifacts can be generated

## Browser QA

Verified live against the running local app on `127.0.0.1:3000`:

- `/physics-ai` returns `200`
- `/hpc` returns `200`
- `/ledger` returns `200`
- `/api/physics-ai/architectures` returns `200`
- `/api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/model_states/mhd_hybrid/manifest.json` returns `200`

Confirmed live:

- the Physics-AI route renders
- the Architecture room is part of the shipped client bundle
- the API serves architecture metadata and model-state manifest payloads

## Tests Run

Passed:

- `python3 -m py_compile scripts/export_physics_model_states.py scripts/export_physics_architectures.py physics_ai/numpy_inference.py`
- `PYTHONPATH=. python3 scripts/export_physics_architectures.py`
- `cd frontend && npm run lint`
- `cd frontend && npm run build`

Attempted but blocked:

- `PYTHONPATH=. python3 scripts/export_physics_model_states.py`
- `pytest -q`
- targeted replay/inference checks for turbulence and MHD traces

Blockers observed:

- default `pytest -q` fails during collection because repo tests import `torch`, which is unavailable in the default interpreter
- importing `torch` in the `torch-gpu` env is killed with exit `137`
- NumPy checkpoint replay for even one cached-sample inference is also killed with exit `137`

## Remaining Blockers

Still blocked by host execution limits:

- real checkpoint-replay activation exports
- real aligned prediction tensor exports
- real hidden-state rollout exports
- real latent manifold exports
- real correction-field spatial exports

What still needs HPC execution:

- run bounded checkpoint replay/export on a host that can import `torch` or complete the NumPy replay without being killed
- then populate:
  - `artifacts/physics_ai/model_states/*/activations/`
  - `artifacts/physics_ai/model_states/*/latent_states/`
  - `artifacts/physics_ai/model_states/*/hidden_rollouts/`
  - `artifacts/physics_ai/<dataset>/<run_id>/aligned_predictions/`

## Final Status

This pass fixed the architectural bottleneck in code:

- physics models now have traceable-operator scaffolding
- the Architecture room is now an operator observatory rather than a static card surface
- the export path for deeper observability exists

What remains unresolved is not frontend plumbing. It is host-side execution of model replay/export.
