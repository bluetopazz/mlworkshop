# ML WORKSHOP PHYSICS-AI REAL COMPARISON REPORT

## Data Audit

- Wrote `artifacts/physics_ai/physics_ai_data_audit.json`.
- Confirmed the current Physics-AI inventory is built from:
  - real imported HybridNets notebook outputs for notebook-classical and physics-hybrid runs
  - published The Well benchmark references for external baselines
- Confirmed the critical missing artifact class is aligned prediction tensors for classical and hybrid notebook runs.
- Confirmed the existing quartet NPZ files are ground-truth reference quartets, not exported model predictions, and are described as shared-constant samples rather than guaranteed single-trajectory rollouts.

## Runs Found

- `turbulence_gravity_cooling`
  - notebook classical imports
  - physics hybrid imports
  - external published baseline imports
- `MHD_64`
  - notebook classical imports
  - physics hybrid imports
  - external published baseline imports

## Runs Executed

- No fake runs were introduced.
- The existing notebook-classical and hybrid runs remain honest `reference_import` artifacts derived from real HybridNets notebook executions.
- The external The Well baselines remain honest `published_benchmark_reference` runs.
- No direct ML Workshop retraining job was claimed or backfilled where the repo did not actually contain one.

## Comparisons Generated

- Wrote compact dataset-level comparison artifacts:
  - `artifacts/physics_ai/comparisons/MHD_64_latest.json`
  - `artifacts/physics_ai/comparisons/turbulence_gravity_cooling_latest.json`
- Each comparison now includes:
  - included runs
  - notebook vs published metric-family notes
  - field-wise metric comparisons
  - winner summaries
  - failure modes
  - “What matters?” next-step guidance
  - ground-truth visualization references
  - direct-comparison truth level

## Visualization Artifacts Generated

- Reused existing real ground-truth 2D slice and sparse 3D volume artifacts from imported run bundles.
- Added compact comparison summaries that point the frontend at those real artifacts.
- Did not fabricate classical or hybrid prediction slices, error maps, or difference overlays where the source tensors do not exist.

## Neural Network Diagnostics

- Comparison summaries now surface:
  - short-horizon winner
  - long-horizon winner
  - best field
  - worst field
  - dominant failure mode
  - trustworthiness / caveat guidance
- The frontend now renders field-wise notebook metric comparisons instead of leaving the comparison room mostly empty.
- Where internal activations or physics-penalty decomposition are unavailable, the UI remains explicit that the missing layer is an artifact export gap.

## Geometry / Topology Scaffolds

- Preserved the existing sparse 3D artifact path.
- Added camera reset / fit affordances and bounded zoom behavior in the visualization room.
- Did not overclaim topology or geometry diagnostics beyond the current real artifact inventory.

## Frontend Fixes

- `/physics-ai` now prefers compact `*_latest.json` comparison summaries instead of stale heavyweight comparison payloads.
- Comparison room now populates with:
  - real dataset comparison summaries
  - field-wise metric bars
  - winner/failure/trustworthiness panels
  - truthful notes about missing direct tensors
- Visualization room now has:
  - reset camera
  - fit-to-view reset
  - bounded orbit zoom
  - honest model-slot status instead of ambiguous blank panels
- Reports room continues to show real provenance and artifact paths.

## Browser Verification

- Verified via the live app and API output:
  - `/api/physics-ai/status`
  - `/api/physics-ai/comparisons`
  - `/api/physics-ai/reports`
  - `/physics-ai`
- Confirmed:
  - 8 runs are visible
  - 2 compact dataset comparisons are visible
  - comparison payloads contain field lists, winner summaries, and “what to run next”
  - the route renders the updated Physics-AI workbench shell and controls

## Tests Run

- `pytest -q` in `torch-gpu` environment
  - `37 passed`
- `pytest -q tests/test_physics_runtime.py`
  - `6 passed`
- `frontend` lint
  - passed
- `frontend` build
  - passed

## Remaining Limitations

- Direct side-by-side classical and hybrid slice panels are still limited by missing exported notebook prediction tensors.
- Direct error maps and relative improvement heatmaps are still unavailable for the same reason.
- Notebook-native rollout trajectories are still unavailable; only published benchmark anchors exist for long-horizon reference curves.
- The quartet ground-truth artifacts are shared-constant sampled frames and should not be treated as guaranteed single-trajectory rollouts.
- The current `physics_ai` package still does not contain runnable checkpoint inference code sufficient to regenerate notebook predictions from the saved checkpoints alone.

## Recommended Next Experiments

- Export aligned classical and hybrid prediction tensors from the original HybridNets notebook path for:
  - selected display samples
  - selected rollout samples
  - field-wise error maps
- Add a bounded checkpoint-inference extraction script so ML Workshop can regenerate prediction artifacts without reopening the notebooks.
- Export at least one true notebook-native rollout trajectory per dataset so the rollout chart can move beyond published benchmark anchors.
- Add physics-penalty and correction-term artifact exports for the hybrid models so the workbench can answer where the NN helps and where it destabilizes the solution.
