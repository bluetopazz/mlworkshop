# ML Workshop Physics-AI Full Runtime Resolution Report

## Runtime Host

- Control host: `segfault`
- Active GPU job: `32760`
- Compute node: `corruption`
- Session launch:

```bash
srun -p ocf-hpc --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=08:00:00 --pty bash -l
```

## Runtime Environment

- Python: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- Python version: `3.11.13`
- PyTorch: `2.5.1`
- CUDA available in torch: `True`
- FastAPI import: `ok`
- Node: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/node`
- Node version: `v24.13.0`
- npm: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/npm`
- npm version: `11.6.2`

## GPU Confirmation

Executed inside `corruption` with `torch-gpu`:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Observed:

- `2.5.1 True`

Direct torch CUDA forward passes also succeeded for the MHD classical and hybrid inference models on the real checkpoints.

## Work Completed

### 1. Real GPU-env export path used

The Physics-AI export path was executed in the active GPU session instead of the default host:

```bash
PYTHONPATH=. python -u scripts/export_physics_model_states.py
```

This produced real aligned prediction/export bundles from the repo checkpoints and available sample data.

### 2. Trace/export pipeline upgraded

Updated code paths:

- `physics_ai/inference_models.py`
- `scripts/export_physics_model_states.py`
- `frontend/src/lib/physicsAi.ts`
- `frontend/src/lib/hpcSessions.ts`
- `frontend/src/components/PhysicsAiWorkbench.tsx`
- `tests/test_physics_runtime.py`

Key runtime fixes:

- real `forward_with_trace()` activation/stage export support
- torch-backed export path for model-state generation
- aligned comparison synthesis from exported run artifacts
- direct-comparison availability inferred from actual `aligned_predictions/`
- Physics-AI comparison detail lookup fixed for normalized IDs like `mhd_64_latest`
- stale “host blocked / notebook path required” UI copy removed

## Artifacts Generated

### Aligned prediction bundles

MHD hybrid run:

- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/ground_truth.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/classical_prediction.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/physics_nn_prediction.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/classical_error.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/physics_nn_error.npy`
- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/aligned_predictions/relative_improvement.npy`

Turbulence hybrid run:

- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/ground_truth.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/classical_prediction.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/physics_nn_prediction.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/classical_error.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/physics_nn_error.npy`
- `artifacts/physics_ai/turbulence/169098b535563458/aligned_predictions/relative_improvement.npy`

### Visualization payloads

- `artifacts/physics_ai/mhd/29ad6d8f0ea768fc/visualization_payloads/field_slices.json`
- `artifacts/physics_ai/turbulence/169098b535563458/visualization_payloads/field_slices.json`
- `artifacts/physics_ai/*/<run>/visualization_payloads/error_maps.json`
- `artifacts/physics_ai/*/<run>/visualization_payloads/rollout_series.json`
- `artifacts/physics_ai/*/<run>/visualization_payloads/volume_preview.json`

### Model-state / activation exports

Examples confirmed:

- `artifacts/physics_ai/model_states/mhd_hybrid/activations/index.json`
- `artifacts/physics_ai/model_states/mhd_hybrid/activations/transport_density.npy`
- `artifacts/physics_ai/model_states/mhd_hybrid/activations/joint_correction.npy`
- `artifacts/physics_ai/model_states/turbulence_hybrid/activations/index.json`
- `artifacts/physics_ai/model_states/turbulence_hybrid/activations/flow_stem.npy`
- `artifacts/physics_ai/model_states/turbulence_hybrid/activations/pressure_delta.npy`
- `artifacts/physics_ai/model_states/*/latent_states/projection_data.json`
- `artifacts/physics_ai/model_states/*/constraint_metrics/summary.json`
- `artifacts/physics_ai/model_states/*/correction_fields/summary.json`

## APIs Verified

Live app served from `corruption` on `http://127.0.0.1:3000`.

Verified `200` responses:

- `/api/physics-ai/status`
- `/api/physics-ai/runs`
- `/api/physics-ai/comparisons`
- `/api/physics-ai/experiments`
- `/api/physics-ai/launch` via `POST`
- `/api/physics-ai/visualizations`
- `/api/hpc-sessions`
- `/api/ledger`

Specific live confirmations:

- `/api/physics-ai/runs?runId=29ad6d8f0ea768fc`
  - `supports_direct_comparison: true`
  - `comparison_readiness: comparison_ready`
- `/api/physics-ai/runs?runId=169098b535563458`
  - `supports_direct_comparison: true`
  - `comparison_readiness: comparison_ready`
- `/api/physics-ai/comparisons?comparisonId=mhd_64_latest`
  - `supports_direct_comparison: true`
  - fields include density, magnetic components, and velocity components
- `/api/physics-ai/comparisons?comparisonId=turbulence_gravity_cooling_latest`
  - `supports_direct_comparison: true`
  - fields include density, temperature, pressure, and velocity components
- `/api/physics-ai/launch` render preview for `run-mhd-hybrid`
  - `launch_mode: managed_worker`
  - `template_id: run-mhd-hybrid`
  - `artifact_contract_version: v3-node-local`
  - `environment: torch-gpu`

## Frontend Verification

Pages returned `200` from the live Next server:

- `/physics-ai`
- `/hpc`
- `/ledger`

Observed:

- Physics-AI page renders with the Architecture room and the Physics-AI shell
- HPC page renders with session-oriented control plane content
- Ledger page renders with runtime session and Physics-AI provenance content
- comparison and visualization APIs behind those pages now resolve real aligned export payloads

## Tests Run

Inside `corruption` with `torch-gpu`:

```bash
pytest -q
```

Result:

- `42 passed`

Frontend:

```bash
cd frontend && npm run lint
cd frontend && npm run build
```

Result:

- `lint` passed
- `build` passed

## Jobs / Processes Run

- Active GPU interactive job used: `32760` on `corruption`
- Real export execution run inside that job:
  - `PYTHONPATH=. python -u scripts/export_physics_model_states.py`
- Live frontend process run inside that job:
  - `cd frontend && npm run start -- --hostname 127.0.0.1 --port 3000`

## Remaining Real Blockers Only

- `nvidia-smi` on `corruption` reports an NVML driver/library mismatch, although torch CUDA execution succeeds. This did not block exports or verification, but it should be cleaned up at the cluster/runtime level.
- The verified browser pass here was HTTP/runtime validation against the live Next server plus page-load checks, not a full headless interaction harness. If deeper interaction automation is needed, add a dedicated browser test runner for slider/tab/scene behavior.
- Published Well baselines remain reference imports rather than locally retrained models; they are still truthfully labeled as reference-oriented runs.
