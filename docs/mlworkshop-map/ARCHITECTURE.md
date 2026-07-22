# System Architecture

## System context

The workbench converts research definitions and model checkpoints into reproducible jobs, saved evidence, and operator-facing views. The shared artifact plane is the coupling point: Python jobs write it, the frontend reads it, registries index it, and the ledger records provenance.

```mermaid
flowchart LR
    N[Research notebooks] --> P[Reusable Python packages]
    Y[Dataset YAML and registries] --> P
    P --> J[CLI and Slurm entry points]
    J --> C[CPU/GPU compute nodes]
    C --> A[(Artifact and runtime state)]
    P --> A
    A --> I[mlworkshop_intel reconciliation]
    I --> F[Next.js server components and API routes]
    F --> U[Operator cockpit]
    U --> J
```

## Layer 1: research sources

Root notebooks contain the exploratory programs: physics forecasting, transformer training/evaluation, state-space language models, SSPM runtime research, and system simulations. The two root YAML files define the named fields and metadata for the physics datasets. Root reports capture implementation and QA conclusions.

Notebooks are scientifically important but are not the preferred production boundary. Reusable logic has moved into `physics_ai/`, `transformer_lab/`, `state_space_slm_lab/`, and `mlworkshop_intel/` so jobs can execute without a notebook kernel.

## Layer 2: model and domain packages

### `physics_ai`

Owns canonical The Well data schemas and sample conversion; classical and hybrid 3D forecasters; physics-aware losses; NumPy checkpoint inference; experiment execution contracts; and visualization summaries. Four module-backed experiment paths cover turbulence/MHD × baseline/hybrid. Published FNO, TFNO, U-Net, and ConvNext U-Net scores are represented separately as benchmark references, not as aligned predictions.

### `transformer_lab`

Owns corpus assembly, SentencePiece tokenization, decoder-only transformer components, dense/MoE training helpers, FSDP worker support, post-training utilities, evaluation, and dashboards. `ResearchTransformer` is the model loaded by the model-evaluation runtime.

### `state_space_slm_lab`

Owns the hybrid state-space SLM: local grouped-query attention, resident SSM layers, Triton/reference fused kernels, graph-state adaptation and write policies, FSDP training, checkpoint evaluation, diagnostics, and StateBench scoring.

### `mlworkshop_intel`

Is the control-plane library. It discovers model artifacts, defines experiment and Slurm registries, reconciles scheduler/runtime truth, persists HPC sessions, exposes model evaluation, manages Physics-AI run bundles and comparisons, summarizes research streams, and produces the canonical state-space registry and append-only ledger projection.

## Layer 3: execution plane

Execution has three modes:

- Local/bounded CLI: direct Python commands for evaluation, export, and experiment execution.
- Batch Slurm: finite jobs for smoke tests, benchmarks, checkpoint tests, and Physics-AI experiments.
- Managed/persistent service: a model-evaluation HTTP server and a Physics-AI control service running on compute nodes.

`mlworkshop_intel.experiment_registry` binds experiment IDs to launch modes, templates, frontend pages, notebooks, worker actions, and artifact destinations. `mlworkshop_intel.slurm_templates` binds template IDs to concrete files under `scripts/`.

## Layer 4: state, evidence, and truth

The state-space package establishes the precedence model used by the cockpit:

```text
LIVE_RUNTIME / SLURM_ACTIVE
        ↓
RUNTIME_STATE_FILE
        ↓
ARTIFACT_MANIFEST
        ↓
FALLBACK / report-derived context
```

The system deliberately distinguishes live state from saved evidence. A stopped service can leave a runtime JSON file behind; a report can describe a successful historical run without proving current availability. Reconciliation attaches confidence/freshness and can flag contradictory sources.

Primary shared stores:

- `artifacts/runtime/`: service state and session records.
- `artifacts/eval_runs/`: transformer eval results and trace detail.
- `artifacts/physics_ai/`: physics run manifests, reports, tensors, comparisons, and observatory exports.
- `artifacts/state_space/`: canonical registry, decomposition, and ledger index.
- `artifacts/research_notes/`: saved human notes.
- `hpc_sync/`: imported remote logs/metrics rather than live scheduler state.

## Layer 5: operator cockpit

`frontend/` is a Next.js App Router application using React server components for filesystem and scheduler reads, route handlers for mutations/JSON responses, and client components where animation or interaction is needed.

Pages:

| Route | Responsibility |
| --- | --- |
| `/` | Mission-control summary across runtime, model, streams, and warnings. |
| `/transformer` | Model registry, checkpoint readiness, evaluation, geometry, and diagnostics. |
| `/hpc` | Scheduler/server intelligence, sessions, templates, and Slurm controls. |
| `/physics-ai` | Dataset/experiment catalog, run launch, comparisons, architecture, tensors, and visualizations. |
| `/ledger` | Artifact/event memory, provenance, and research notes. |

The frontend's `src/lib` modules are server-side projections over Python-generated schemas, artifact files, `squeue`/`sinfo`/GPU probes, and runtime HTTP services. The UI is therefore a control and inspection layer, not the scientific implementation.

## Main end-to-end flows

### Transformer inference

```mermaid
sequenceDiagram
    participant UI as Transformer UI/API
    participant GW as modelEvalGateway
    participant S as Model server :8011
    participant M as ResearchTransformer
    participant A as artifacts/eval_runs
    UI->>GW: status/generate/next-token/suite
    GW->>S: HTTP request when live
    S->>M: load checkpoint + exact tokenizer
    M-->>S: tokens, logits, traces
    S->>A: optionally persist trace/result
    S-->>GW: structured EvalRecord
    GW-->>UI: live or labeled snapshot fallback
```

### Physics experiment

```mermaid
sequenceDiagram
    participant UI as Physics-AI UI
    participant R as Python registries
    participant W as Slurm/managed worker
    participant E as physics_ai experiment
    participant A as physics artifact bundle
    UI->>R: resolve experiment and resource preset
    R-->>UI: bounded launch contract
    UI->>W: submit approved experiment
    W->>E: execute module-backed run
    E->>A: manifest, report, metrics, tensors, visuals
    A-->>UI: run/comparison/observatory projection
```

## Boundary decisions

- Frontend code may invoke bounded registered actions; it should not become an arbitrary shell execution surface.
- Runtime state files are status hints, not authoritative proof that a process is alive.
- Published benchmark metrics must retain their metric-family label and must not be compared as if they were aligned notebook tensors.
- Checkpoints, token arrays, and raw corpora should not be imported by UI bundles; server-side readers summarize them.
- Artifact schemas and source-truth labels are public contracts between producers and consumers.
