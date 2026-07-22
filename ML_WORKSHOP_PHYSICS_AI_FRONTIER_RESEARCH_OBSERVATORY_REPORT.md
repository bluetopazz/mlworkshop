# ML Workshop Physics-AI Frontier Research Observatory Report

## Runtime

- Control host: `segfault`
- GPU job: `32760`
- Compute node: `corruption`
- Environment: `micromamba activate torch-gpu`
- Python: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- Torch/CUDA: `2.5.1 / True`
- Node: `v24.13.0`
- npm: `11.6.2`

## Jobs Run

Executed inside the active GPU allocation on `corruption`:

```bash
PYTHONPATH=. python scripts/export_physics_model_states.py
PYTHONPATH=. python scripts/export_physics_visualization_artifacts.py
PYTHONPATH=. python scripts/export_physics_architectures.py
```

Frontend/runtime verification:

```bash
pytest -q
cd frontend && npm run lint
cd frontend && npm run build
cd frontend && npm run start -- --hostname 127.0.0.1 --port 3000
```

## Real Artifacts Generated

### Core aligned tensors

MHD hybrid run `29ad6d8f0ea768fc`:

- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/ground_truth.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/classical_prediction.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/physics_nn_prediction.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/relative_improvement.npy`

Turbulence hybrid run `169098b535563458`:

- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/ground_truth.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/classical_prediction.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/physics_nn_prediction.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/relative_improvement.npy`

### New observatory bundles

Generated:

- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/research_observatory/manifest.json`
- `artifacts/physics_ai/turbulence/169098b535563458/research_observatory/manifest.json`
- `artifacts/physics_ai/research_observatory/index.json`

Each run bundle now includes:

- `tensors/`
- `slices/<field>/`
- `rollouts/`
- `latent_geometry/`
- `activations/`
- `topology/`
- `diagnostics/`
- `reports/verdict.json`

### Example real payloads

- `artifacts/physics_ai/turbulence/169098b535563458/research_observatory/slices/density/hybrid.json`
- `artifacts/physics_ai/turbulence/169098b535563458/research_observatory/reports/verdict.json`
- `artifacts/physics_ai/turbulence/169098b535563458/research_observatory/topology/phase_space.json`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/research_observatory/diagnostics/divergence.json`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/research_observatory/diagnostics/energy_spectrum.json`

## Model Internals Exported

From real checkpoint replay/model-state exports:

- activation layer bundles
- latent projection points
- hidden rollout trajectories
- correction summaries
- constraint summaries
- failure summaries
- phase-space proxies

Architecture metadata now reflects real bundle availability for:

- `turbulence_hybrid`
- `mhd_hybrid`

with:

- `latent_geometry.available: true`
- `activation_maps.available: true`
- `latent_states.available: true`
- `rollout_hidden_trajectory.available: true`
- `correction_field.available: true`

## Visuals Now Backed by Real Artifacts

The frontend was extended to consume the new observatory bundle in addition to the existing aligned comparison payloads.

Backed by real payloads now:

- synchronized ground-truth/classical/hybrid/improvement slice views
- classical vs hybrid error slices
- rollout trajectory panel
- observatory verdict panel
- divergence/vorticity/conservation/spectrum diagnostics presence
- topology proxy views
- architecture topology tab

## Endpoint Evidence

Verified live on `http://127.0.0.1:3000`:

- `/api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/turbulence/169098b535563458/research_observatory/manifest.json`
  - `200`
  - keys: `available`, `dataset_id`, `run_id`, `source`, `paths`, `notes`
- `/api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/turbulence/169098b535563458/research_observatory/slices/density/hybrid.json`
  - `200`
  - keys: `available`, `field`, `kind`, `grid`, `source`
- `/api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/turbulence/169098b535563458/research_observatory/reports/verdict.json`
  - `200`
  - keys: `dataset_id`, `best_model`, `best_short_horizon_model`, `best_long_horizon_model`, `best_field`, `weakest_field`, `instability_risk`, `physical_realism_score`
- `/api/physics-ai/visualizations?artifactPath=artifacts/physics_ai/turbulence/169098b535563458/research_observatory/topology/phase_space.json`
  - `200`
  - keys: `available`, `kind`, `threshold`, `ground_truth_components`, `classical_components`, `hybrid_components`, `notes`

Other verified live endpoints:

- `/api/physics-ai/runs?runId=29ad6d8f0ea768fc`
- `/api/physics-ai/runs?runId=169098b535563458`
- `/api/physics-ai/comparisons?comparisonId=mhd_64_latest`
- `/api/physics-ai/comparisons?comparisonId=turbulence_gravity_cooling_latest`
- `/physics-ai`
- `/hpc`
- `/ledger`

## Tests Run

Inside `torch-gpu` on `corruption`:

- `pytest -q` → `43 passed`
- `cd frontend && npm run lint` → passed
- `cd frontend && npm run build` → passed

## Remaining Scientific Blockers

- Rollout trajectories are now deeper than before, but they are still bounded replay exports on cached `sample0`, not full benchmark-sweep multi-sample research runs.
- The “UMAP”, “t-SNE”, and “spectral” latent exports are honest proxy views derived from bounded trace data, not full manifold fits over a broad latent dataset.
- The topology outputs are explicitly proxies:
  - connected-region preservation
  - attractor trajectory proxy
  - persistence-range proxy
  They are useful for research intuition, not formal topology proofs.
- External Well baselines remain reference-oriented runs unless and until they are promoted into full local replay/export paths.

## Remaining Gaps Toward Frontier Research Quality

- multi-sample latent manifold generation across regime slices
- longer-horizon replay beyond bounded sample0 exports
- richer vector glyph / streamline rendering in-browser
- automated browser interaction tests for synchronized timestep/camera behavior
- broader scientific verdict aggregation across more than a single bounded replay sample
