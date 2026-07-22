# ML Workshop Repository Map

This map describes the current `mlworkshop` working snapshot as of 2026-07-22. It is a guide to the repository's source, runtime paths, research programs, generated evidence, and operational boundaries. It complements the project-level narrative in the root [README](../../README.md); it does not replace experiment reports or notebook methodology.

## Start here

| Document | Use it to answer |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | How do the notebook, Python, service, HPC, frontend, and artifact layers connect? |
| [Codebase map](CODEBASE.md) | Which directory or module owns a behavior? |
| [Research streams](RESEARCH_STREAMS.md) | What scientific and systems programs are present, and where are their entry points? |
| [Interfaces and operations](INTERFACES_AND_OPERATIONS.md) | How are jobs, services, APIs, and local commands invoked? |
| [Data and artifacts](DATA_AND_ARTIFACTS.md) | Which outputs are canonical, generated, large, live, or provenance-only? |
| [Validation and risks](VALIDATION_AND_RISKS.md) | What is tested, what is not, and where are the operational hazards? |

## Executive map

`mlworkshop` is a research workbench with four primary scientific/modeling programs and a shared operational control plane:

1. Physics-AI forecasting for turbulence and MHD.
2. Transformer research, pretraining, post-training, and evaluation.
3. Hybrid state-space language modeling with graph memory and fused GPU execution.
4. SSPM and adjacent state-processing/accelerator simulations.
5. A Next.js intelligence cockpit that reads artifacts, reconciles runtime truth, launches bounded Slurm workflows, and presents model/experiment state.

The repository is intentionally not a single installable application. Notebooks are the exploratory record; Python packages hold reusable/runtime logic; `scripts/` and Slurm files are operational entry points; `frontend/` is the control and inspection surface; artifact trees are the durable experiment memory.

## Top-level topology

```text
mlworkshop/
├── frontend/                     Next.js 16 operator cockpit and server routes
├── mlworkshop_intel/             registries, runtime truth, evals, artifacts, ledger
│   └── state_space/              canonical state-space schemas and projections
├── physics_ai/                   datasets, 3D models, losses, experiments, evaluators
├── transformer_lab/              data, tokenizer, transformer, training, post-training
├── state_space_slm_lab/          hybrid attention/SSM model, graph memory, FSDP worker
├── scripts/                      CLIs, exporters, services, Slurm job templates
├── tests/                        Python contract and integration tests
├── artifacts/                    shared control-plane and Physics-AI evidence
├── artifacts_transformer/        corpora, token arrays, checkpoints, training outputs
├── artifacts_state_space_slm_300m/  state-space SLM checkpoints and diagnostics
├── hpc_sync/                     imported HPC run snapshots
├── *.ipynb                       notebook-first research entry points
├── *.slurm                       legacy/direct HPC launches and probes
├── *_REPORT.md                   implementation, QA, and architecture reports
└── *.yaml                        canonical physics dataset schemas
```

## Architectural invariants

- Python registries are the canonical experiment definitions; the frontend projects them rather than independently redefining scientific truth.
- Live scheduler/runtime evidence outranks state files and artifact manifests; fallbacks must be labeled.
- Physics runs write bounded, versioned artifact bundles under `artifacts/physics_ai/`.
- Transformer evaluation resolves a checkpoint and its exact tokenizer as a pair; missing tokenizer state blocks real inference.
- Notebooks explain and discover; module-backed scripts provide repeatable execution.
- Large corpora, token arrays, checkpoints, caches, browser evidence, and run products are outputs, not source architecture.

## Snapshot scale

The working snapshot contains roughly 1,763 files outside Git internals and weighs about 165 GiB when `frontend/node_modules` and `frontend/.next` are excluded. Most bytes are research data and checkpoints, especially `artifacts_transformer/` (about 126 GiB) and `artifacts_state_space_slm_300m/` (about 40 GiB). The reusable source packages themselves are each well under 1 MiB. Counts and sizes are observational and will change as runs are produced.

## Reading order by role

- New contributor: this index → [Architecture](ARCHITECTURE.md) → [Codebase map](CODEBASE.md).
- Researcher: [Research streams](RESEARCH_STREAMS.md) → the relevant notebook → its package modules → reports/artifacts.
- Operator: [Interfaces and operations](INTERFACES_AND_OPERATIONS.md) → [Data and artifacts](DATA_AND_ARTIFACTS.md).
- Reviewer: [Validation and risks](VALIDATION_AND_RISKS.md) → relevant tests → implementation report.
