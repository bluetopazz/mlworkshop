# Codebase Map

## Ownership table

| Path | Owns | Important entry points |
| --- | --- | --- |
| `frontend/src/app` | Pages, layout, API route handlers | `page.tsx`, `transformer/page.tsx`, `hpc/page.tsx`, `physics-ai/page.tsx`, `ledger/page.tsx` |
| `frontend/src/components` | Cockpit workbenches and shared UI | `ModelEvalWorkbench`, `PhysicsAiWorkbench`, `SlurmWorkbench`, `LedgerWorkbench`, `AppShell` |
| `frontend/src/lib` | Server-side artifact/runtime adapters | `modelEvalGateway`, `physicsAi`, `serverIntelligence`, `hpcSessions`, `ledgerIndex` |
| `mlworkshop_intel` | Python control plane and artifact contracts | `model_eval`, `physics_runtime`, `experiment_registry`, `hpc_sessions` |
| `mlworkshop_intel/state_space` | Canonical truth, schemas, ledger, planning | `registry`, `truth`, `transitions`, `ledger`, `planning` |
| `physics_ai/datasets` | Dataset schemas and canonical samples | `well_base`, `turbulence`, `mhd` |
| `physics_ai/models` | Trainable physics models | classical 3D, hybrid turbulence/MHD, Well baselines |
| `physics_ai/experiments` | Bounded experiment implementations | `execute_experiment`, four baseline/hybrid modules |
| `physics_ai/losses` | Reconstruction and physics penalties | turbulence and MHD terms |
| `physics_ai/inference_models.py` | Checkpoint-compatible model definitions and traces | turbulence/MHD classical and hybrid classes |
| `physics_ai/numpy_inference.py` | CPU/NumPy checkpoint inference and observability | family-specific inference and trace functions |
| `transformer_lab` | Transformer data-to-model pipeline | `data`, `tokenization`, `modeling`, `training`, `posttrain`, `evals` |
| `state_space_slm_lab` | Hybrid SSM language-model pipeline | `model`, `fused_ssm`, `graph_memory`, `fsdp_worker` |
| `scripts` | Human/job entry points and exporters | `serve_model_eval.py`, `serve_physics_ai.py`, run/export CLIs, Slurm files |
| `tests` | Contract and integration coverage | 10 test modules, 49 named tests in this snapshot |

## Frontend map

### Pages and composition

- `app/layout.tsx` installs global style, route navigation, and the animated application shell.
- `app/page.tsx` assembles cross-domain mission state and flags missing live/model/eval evidence.
- `app/transformer/page.tsx` composes model registry, base-model console, eval workbench, suites, geometry, and architecture views.
- `app/hpc/page.tsx` composes server intelligence, session registry, and Slurm operations.
- `app/physics-ai/page.tsx` renders the Physics-AI research workbench.
- `app/ledger/page.tsx` projects operational events, artifacts, and research notes.

### Server adapters

- `evalArtifacts.ts`: saved eval results, smoke snapshots, trace annotations, live-inference eligibility.
- `modelEvalApi.ts` / `modelEvalGateway.ts`: Python CLI and live-server request boundary plus fallback behavior.
- `liveModelServer.ts`: runtime-state discovery and HTTP calls to the model server.
- `modelArtifacts.ts`: checkpoint/tokenizer/bundle discovery and summary.
- `modelRegistry.ts`, `modelLineage.ts`, `modelGeometry.ts`: model identity and inspection projections.
- `physicsAi.ts`: run/comparison/architecture/model-state discovery and bounded launch helpers.
- `serverIntelligence.ts`: `sinfo`, `squeue`, NVIDIA, hostname, and model-server probes.
- `hpcSessions.ts`: reconciled job/worker/physics session view.
- `slurmJobs.ts`: registered templates and submission support.
- `hpcSync.ts`: parsing and health classification for imported logs/metrics.
- `researchStreams.ts`: notebook/config stream inventory without executing notebooks.
- `ledgerIndex.ts`, `researchNotes.ts`: event index and notes persistence.
- `stateSpaceRegistry.ts`, `experimentRegistry.ts`: canonical registry projections.

### API route families

Read routes expose diagnostics, suites, HPC sessions, ledger, model artifacts/geometry/lineage/registry, research streams, server intelligence, and Slurm state. Mutation routes are limited to model tests, research notes, and registered Slurm actions. Exact HTTP behavior is summarized in [Interfaces and operations](INTERFACES_AND_OPERATIONS.md).

## Python control-plane map

- `eval_snapshot.py`: readiness calculation and latest smoke snapshot persistence.
- `experiment_registry.py`: cross-domain experiment definitions and launch metadata.
- `hpc_sessions.py`: state-file/session persistence and stale/reachability logic.
- `hpc_sync.py`: imported log/JSONL parsing and run health.
- `model_artifacts.py`: checkpoint, tokenizer, manifest, and LFS-pointer inspection.
- `model_eval.py`: inference config, `EvalRecord`, runtime loading, generation, next-token, cloze, sentence-suite, save/list.
- `model_registry.py`: active and future model slots.
- `physics_artifacts.py`: artifact roots and JSON/run-bundle persistence.
- `physics_registry.py`: datasets, experiment definitions, resource presets, and published benchmark anchors.
- `physics_runtime.py`: run launch/rendering, runtime state, audits, comparison construction, tensor slice reads.
- `research_streams.py`: notebook metadata and stream status.
- `server_intelligence.py`: Python-side scheduler/GPU/runtime normalization.
- `slurm_templates.py`: canonical template-to-script mapping.

The `state_space` subpackage adds:

- `schemas.py`: canonical state and source labels.
- `truth.py`: evidence precedence, confidence, freshness, contradiction handling.
- `transitions.py` and `reducers.py`: event-to-state transitions.
- `tensorize.py` and `projections.py`: machine/UI representations.
- `registry.py`: generated registry and SSPM decomposition.
- `ledger.py`: append-only cross-domain event projection.
- `planning.py`: planning episode persistence/evaluation.
- `ontology.py`: shared semantic categories.

## Physics-AI map

Data enters through `datasets/well_base.py`, which parses the deliberately simple root YAML schemas and translates cached quartet evidence into named canonical samples. The named dataset adapters attach turbulence- or MHD-specific derived fields.

Two model collections coexist:

- `models/`: research/training model implementations and physics terms.
- `inference_models.py` plus `numpy_inference.py`: checkpoint-compatible execution and detailed activation/geometry tracing for runtime inspection.

Experiment modules load reference run data and/or execute model-backed logic through a shared `ExperimentExecutionRequest` → `ExperimentExecutionResult` contract. Runtime code then writes a `PhysicsRunManifest`, evaluation report, metrics, comparison bundle, visualization index, and optional research-observatory material.

## Transformer map

The intended flow is:

```text
data.py → tokenization.py → modeling.py → training.py / fsdp_worker.py
                                      ↘ posttrain.py
                                      ↘ evals.py → dashboards.py
```

`modeling.py` implements RMSNorm, RoPE, attention, SwiGLU, optional MoE feed-forward blocks, transformer blocks, and `ResearchTransformer`. `training.py` owns schedules, batches, evaluation, checkpointing, and loop diagnostics. `posttrain.py` defines instruction/preference/reward examples and associated objectives. The live eval service loads this package, not notebook-local class definitions.

## State-space SLM map

`config.py` defines model, graph-update, train, eval, and staged training configuration. `model.py` combines graph-state adapters, local GQA attention, resident SSM layers, SwiGLU/MoE, and hybrid blocks. `fused_ssm.py` supplies reference and Triton paths with a custom autograd wrapper. `graph_memory.py` persists graph nodes/edges, while `graph_learning.py` decides when and what to write. `fsdp_worker.py` and `checkpoint_eval.py` are training/evaluation entry points; `diagnostics.py` and `statebench.py` produce operational and behavioral measurements.

## Files that look like source but are not canonical

- `*.pyc`, `__pycache__/`, `.pytest_cache/`, `frontend/.next/`, and `frontend/node_modules/` are generated caches/dependencies.
- `state_space_slm_lab/model.py.before_fast_ssm_patch` is a historical backup, not an imported module.
- Root notebooks may contain earlier copies of logic now maintained in packages.
- Root `*_REPORT.md` files describe snapshots and decisions; they are evidence, not executable truth.
- Files below artifact/checkpoint trees are outputs even when their formats are Python-friendly JSON or NumPy.
