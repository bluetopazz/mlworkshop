# ML Workshop Physics-AI Research Bench v2 Report

## Visualization Stability Fix

- Removed the conflicting duplicate `.volumePanel canvas` sizing rules in [frontend/src/app/globals.css](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/globals.css).
- Added a fixed-height `.visualizationFrame` wrapper with bounded overflow and stable canvas sizing.
- Updated [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx) so the 3D canvas uses:
  - fixed camera near/far
  - bounded zoom
  - damping
  - `frameloop="demand"`
  - debounced resize
- Reset and fit controls still reset by remount key; the main fix here is stopping the canvas/container recursion that was causing expansion.

## Aligned Prediction Tensor Export

- The repo still does **not** contain pre-exported aligned classical and Physics-NN prediction tensors.
- I added the foundation for bounded checkpoint/sample inspection:
  - [physics_ai/archive_loader.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/archive_loader.py)
  - [physics_ai/numpy_inference.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/numpy_inference.py)
- These now let ML Workshop read notebook sample/checkpoint archives without requiring a successful local PyTorch import.
- On this host, direct model execution remains blocked:
  - `torch` import from the `torch-gpu` env is killed by the environment
  - even the NumPy/SciPy 3D forward pass attempt on the full notebook volumes is killed before completion
- Because of that, I did **not** fabricate `aligned_predictions/*.npz` outputs.

## Real Comparison Room

- The Comparison room now renders real slice payloads if/when a field bundle contains:
  - `ground_truth`
  - `classical_prediction`
  - `physics_prediction`
  - `classical_error`
  - `physics_error`
  - `relative_improvement`
- The UI no longer implies those tensors exist when they do not.
- The verdict layer is clearer:
  - short-horizon winner
  - long-horizon winner
  - failure mode
  - explicit “insufficient aligned prediction artifacts” fallback

## Neural Network Architecture Visualization

- Added exported architecture metadata under [artifacts/physics_ai/model_architectures](/home/b/bl/bluetopazzz/mlworkshop/artifacts/physics_ai/model_architectures):
  - `classical_baseline.json`
  - `turbulence_hybrid.json`
  - `mhd_hybrid.json`
  - `fno.json`
  - `tfno.json`
  - `unet.json`
- Added [scripts/export_physics_architectures.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_architectures.py) to regenerate those files from checkpoint metadata.
- Added `/api/physics-ai/architectures` and wired a new internal `Architecture` room in `/physics-ai`.
- Architecture panels now show:
  - block hierarchy
  - tensor-shape metadata where available
  - parameter counts from checkpoint metadata
  - physics-loss / residual-path notes
  - clear reference-only labeling for external benchmark families

## Model Diagnostics

- Preserved the truthful report-level diagnostics already present:
  - divergence instability
  - structure preservation weakness
  - field-level relative error summaries
  - benchmark caveats
- Did **not** claim activation or latent-state diagnostics that are not exported by the notebooks.
- The architecture room and comparison verdicts now make the model structure and current evidence easier to interpret without overstating what is available.

## Geometry / Topology Views

- No new genuine topology projections were added in this pass because the missing aligned prediction exports still block meaningful trajectory comparisons.
- Current volume/slice views remain artifact-backed only.

## Current Winner Analysis

- ML Workshop now states the current winner more directly from the existing comparison summaries.
- The current verdict is still metric-level, not direct-tensor-level, until aligned exports exist.
- The UI now says that explicitly instead of leaving the researcher to infer it from empty panels.

## Browser QA

- Verified `/physics-ai` server-rendered output shows:
  - new `Architecture` room tab
  - existing workbench rooms still present
  - stronger verdict messaging
  - honest missing-direct-comparison messaging
- Verified the Next production build includes:
  - `/api/physics-ai/architectures`
  - `/api/physics-ai/comparisons`
  - `/api/physics-ai/visualizations`
  - `/physics-ai`

## Tests Run

- `PYTHONPATH=. python3 scripts/export_physics_architectures.py`
- `cd frontend && node ./node_modules/eslint/bin/eslint.js src --max-warnings=0`
- `cd frontend && node ./node_modules/next/dist/bin/next build`

Attempted but blocked on this host:

- `python3 -m pytest -q tests/test_physics_runtime.py`
  - process was killed with exit code `137`
- direct PyTorch notebook-checkpoint inference
  - process killed on import / execution
- direct NumPy/SciPy 3D forward pass over the saved notebook volume
  - process killed on execution

## Remaining Scientific Limitations

- Direct classical-vs-Physics-NN field slices are still unavailable because aligned notebook prediction tensors have not been exported successfully on this machine.
- Rollout trajectories remain report-level / published-anchor-level only.
- 3D prediction overlays and error overlays remain unavailable for the same reason.
- Internal activation and latent diagnostics are still not exported by the notebook artifacts.

## Recommended Next Experiments

1. Run checkpoint inference export on a host that can actually import and execute the saved notebook models without being killed.
2. Persist:
   - `aligned_predictions/*.npz`
   - `visualization_payloads/field_slices.json`
   - `visualization_payloads/error_maps.json`
   - `visualization_payloads/rollout_series.json`
3. Rebuild `comparison_bundle.json` for the notebook baseline/hybrid runs with `comparison_ready=true`.
4. Add direct tensor-backed field panels and error overlays once those exports exist.
