# Interfaces and Operations

## Frontend

From `frontend/`:

```bash
npm run dev
npm run build
npm run start
npm run lint
```

The application uses Next.js 16, React 19, TypeScript, Framer Motion, Three.js, and React Three Fiber. Most data access occurs server-side because it reads the repository filesystem, scheduler commands, or node-local services.

## Frontend API map

| Route | Methods | Purpose |
| --- | --- | --- |
| `/api/eval-diagnostics` | GET | Saved transformer trace/diagnostic summary. |
| `/api/eval-suites` | GET | Registered evaluation suites. |
| `/api/hpc-sessions` | GET | Reconciled job, worker, and runtime sessions. |
| `/api/ledger` | GET | Cross-domain operational/artifact ledger. |
| `/api/model-artifacts` | GET | Checkpoint, tokenizer, and bundle readiness. |
| `/api/model-eval/status` | GET | Live/snapshot-backed model evaluation status. |
| `/api/model-eval/generate` | POST | Bounded text generation. |
| `/api/model-eval/next-token` | POST | Ranked next-token inference. |
| `/api/model-eval/cloze` | POST | Cloze test execution. |
| `/api/model-eval/sentence-suite` | POST | Sentence suite execution. |
| `/api/model-eval/results` | GET, POST | Read saved results or persist a supplied result. |
| `/api/model-geometry` | GET | Saved model geometry artifact. |
| `/api/model-lineage` | GET | Model lineage graph. |
| `/api/model-registry` | GET | Active/future model slots. |
| `/api/model-test` | POST | Bounded checkpoint smoke test. |
| `/api/physics-ai/status` | GET | Physics runtime/workbench status. |
| `/api/physics-ai/experiments` | GET | Registered datasets, experiments, and resource contracts. |
| `/api/physics-ai/runs` | GET | Run list or selected run detail. |
| `/api/physics-ai/reports` | GET | Available Physics-AI reports. |
| `/api/physics-ai/architectures` | GET | Architecture and model-state evidence. |
| `/api/physics-ai/visualizations` | GET | Bounded visualization/tensor payload access. |
| `/api/physics-ai/comparisons` | GET, POST | Read or create a registered comparison. |
| `/api/physics-ai/launch` | POST | Render or initiate a bounded registered run. |
| `/api/research-notes` | GET, POST | Read or append structured notes. |
| `/api/research-streams` | GET | Notebook/config research stream inventory. |
| `/api/server-intelligence` | GET | Scheduler, GPU, node, and service state. |
| `/api/slurm` | GET, POST | Registered templates/state and bounded actions. |

Some route handlers are exported through aliases/consts rather than named function declarations; consult the route source before changing method semantics.

## Transformer evaluation interfaces

### CLI

```bash
python3 scripts/model_eval_cli.py --repo-root . --action status
python3 scripts/model_eval_cli.py --repo-root . --action generate --input payload.json
python3 scripts/model_eval_cli.py --repo-root . --action next-token --input payload.json
python3 scripts/model_eval_cli.py --repo-root . --action cloze --input payload.json
python3 scripts/model_eval_cli.py --repo-root . --action sentence-suite --input payload.json
```

Valid actions also include `save` and `list`. Generation parameters are clamped by `InferenceConfig`; defaults include temperature 0.8, top-k 20, top-p 0.95, 48 new tokens, seed 42, and CPU for the request-local path.

### Persistent HTTP service

```bash
python3 scripts/serve_model_eval.py --repo-root . --host 0.0.0.0 --port 8011 --device cuda
```

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Lightweight process/runtime health. |
| GET | `/metadata` | Loaded model/tokenizer metadata. |
| GET | `/status` | Detailed runtime status. |
| POST | `/generate` | Autoregressive generation. |
| POST | `/next-token` | Ranked next-token distribution. |
| POST | `/cloze` | Cloze evaluation. |
| POST | `/sentence-suite` | Multi-prompt sentence evaluation. |
| POST | `/save-trace` | Persist a structured trace. |

Environment variables:

- `MLWORKSHOP_MODEL_SERVER_HOST` (default `0.0.0.0`)
- `MLWORKSHOP_MODEL_SERVER_PORT` (default `8011`)
- `MLWORKSHOP_MODEL_DEVICE` (default `cuda`)
- `MLWORKSHOP_PYTHON` for frontend-spawned Python (default `python3`)
- `MLWORKSHOP_FORCE_LIVE_INFERENCE=1` to enable the frontend live path outside Slurm
- `MODEL_EVAL_RESULTS_PATH` or `MLWORKSHOP_MODEL_EVAL_RESULTS_PATH` to relocate result JSONL
- checkpoint/tokenizer overrides documented in `mlworkshop_intel/model_artifacts.py`

Real inference requires both a non-LFS checkpoint and the matching SentencePiece tokenizer. The CLI-backed path loads per request; the persistent service keeps the model available for repeated GPU calls.

## Physics-AI interfaces

### Direct experiment CLI

```bash
python3 scripts/run_physics_experiment.py \
  --experiment-id run-turbulence-baseline \
  --execution-backend batch_slurm \
  --resource-preset research_standard
```

Use `--render-launch` to inspect the bounded launch configuration without executing it. Supported execution backends are `batch_slurm`, `managed_worker`, and `persistent_service` where allowed by the registry.

### Worker CLI

`scripts/run_physics_worker.py` accepts a registered experiment ID, resource preset, experiment mode, resource overrides, and launch mode. Its comparison mode accepts dataset and primary/secondary/optional tertiary run IDs.

### Persistent service

`scripts/serve_physics_ai.py` serves the bounded Physics-AI control API used by the workbench. Runtime state is written to `artifacts/runtime/physics_runtime_state.json`; `ML_WORKSHOP_PHYSICS_URL` defaults to `http://127.0.0.1:8031` in state metadata.

The service and CLI must resolve IDs through `physics_registry.py`. Arbitrary Python modules or shell commands are outside the contract.

## Slurm map

Canonical scripts under `scripts/`:

| Category | Scripts |
| --- | --- |
| Persistent services | `start_model_server.slurm`, `start_physics_server.slurm`, `start_physics_worker.slurm` |
| Transformer evaluation | `mlworkshop_eval_smoke.slurm`, `run_cloze_benchmark.slurm`, `run_sentence_benchmark.slurm`, `run_checkpoint_smoke.slurm` |
| Physics experiments | `run_turbulence_baseline.slurm`, `run_turbulence_hybrid.slurm`, `run_mhd_baseline.slurm`, `run_mhd_hybrid.slurm` |
| Placeholder workflows | `training_placeholder.slurm`, `posttrain_placeholder.slurm` |

Root-level `arcticpenguin*.slurm` files drive state-space SLM training/debug variants. Root `cuda_probe*.slurm` files diagnose cluster CUDA allocation/device visibility. `arcticpenguin.slurm` is the earlier base launch; `arcticpenguinv1*.slurm` cover production, resume, speed, no-checkpoint, attention-only, and SSM-only variants.

## Registered experiment IDs

Transformer control includes interactive sessions, model server, eval smoke, cloze, sentence, checkpoint smoke, and training/post-training placeholders. Physics control includes the service, four module-backed turbulence/MHD jobs, and published baseline import jobs for FNO, TFNO, U-Net, and ConvNext U-Net across both datasets.

The registry is the source of truth for launch modes, template IDs, notebook links, frontend routes, worker actions, and artifact locations. Add new operations there and in the Slurm template registry before exposing them in the UI.

## Export and inspection utilities

- `export_state_space_registry.py`: regenerate canonical registry/decomposition artifacts.
- `export_physics_architectures.py`, `export_physics_architecture_truth.py`, `export_physics_model_graphs.py`: architecture evidence.
- `export_physics_model_states.py`: checkpoint/model-state observability bundles.
- `export_physics_visualization_artifacts.py`: visualization payloads.
- `query_physics_tensor_slice.py`: bounded tensor slice access.
- `summarize_model_artifacts.py`, `summarize_hpc_sync.py`, `summarize_research_streams.py`: human/automation-friendly summaries.
- `capture_physics_ai_browser_evidence.mjs`: browser screenshots/DOM evidence for UI verification.

## Operator checklist

1. Confirm the intended environment and node; several jobs assume the `torch-gpu` environment.
2. Inspect registry/template rendering before submission.
3. Check checkpoint and tokenizer readiness as a pair.
4. Treat scheduler probes as current truth and state files as fallbacks.
5. Verify the produced manifest's source label, metric family, contract version, and provenance references.
6. Use saved comparison/tensor paths rather than assuming every run contains aligned predictions.
7. Run the relevant Python tests and frontend build/lint after source changes.
