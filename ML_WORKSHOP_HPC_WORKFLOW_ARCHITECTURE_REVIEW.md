# ML Workshop HPC Workflow Architecture Review

## Executive Summary

ML Workshop already has a credible transformer-serving and evaluation path:

- live GPU-backed model server via [scripts/serve_model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/serve_model_eval.py)
- Slurm-backed runtime bootstrap via [scripts/start_model_server.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/start_model_server.slurm)
- frontend control rooms at `/transformer`, `/hpc`, `/physics-ai`, and `/ledger`
- bounded Slurm template support in [frontend/src/lib/slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)
- model metadata, trace, and runtime plumbing in `frontend/src/lib/*` and `mlworkshop_intel/*`

The core architectural gap is not that HPC support is absent. It is that HPC support is currently **transformer-centric, runtime-centric, and template-centric**, while the scientific ML workflows are still **notebook-centric and metadata-only**.

The platform does not yet have a unified concept of:

- compute session
- managed worker
- experiment definition
- experiment launch mode
- experiment artifact contract
- session/job provenance across transformer and physics-AI domains

The right next architecture is:

1. add a **truthful HPC session registry** that distinguishes login host, Slurm allocation, and managed services
2. evolve current Slurm template support into an **approved experiment/job template system**
3. formalize a **managed GPU worker** abstraction, starting with transformer eval and only later extending to physics workloads
4. extract the first physics notebook into a **runnable module + batch template + artifact contract**
5. unify everything behind an **experiment registry** consumed by `/hpc`, `/transformer`, `/physics-ai`, and `/ledger`

## Current System Map

### Frontend Routes

Current route layout:

- `/`
  - mission control / overview
- `/transformer`
  - transformer lab with internal tabs:
    - Overview
    - Playground
    - Evals
    - Diagnostics
    - Interpretability
    - Training
- `/hpc`
  - cluster operations center
- `/physics-ai`
  - scientific ML notebook/intelligence surface
- `/ledger`
  - provenance and artifact browser

Relevant files:

- [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx)
- [frontend/src/app/transformer/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/transformer/page.tsx)
- [frontend/src/app/hpc/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/hpc/page.tsx)
- [frontend/src/app/physics-ai/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/physics-ai/page.tsx)
- [frontend/src/app/ledger/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/ledger/page.tsx)

### Frontend Components

Current major components:

- [ModelEvalWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelEvalWorkbench.tsx)
- [TransformerRoom.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/TransformerRoom.tsx)
- [SlurmWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SlurmWorkbench.tsx)
- [ModelRegistryWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelRegistryWorkbench.tsx)
- [GeometryLab.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/GeometryLab.tsx)
- [SuitePanels.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SuitePanels.tsx)
- [LedgerWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/LedgerWorkbench.tsx)
- [ResearchNotesPanel.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ResearchNotesPanel.tsx)

What exists:

- transformer live eval control
- Slurm template rendering/submission UI
- HPC state views
- model registry and lineage scaffolding
- geometry and diagnostics scaffolding
- provenance and notes scaffolding

What is missing:

- first-class “session” UX distinct from “job” UX
- per-experiment launch forms outside transformer eval
- physics experiment control surfaces backed by runnable code
- attach/connect semantics for interactive sessions
- session-aware artifact navigation

### Backend / API Routes

Current app APIs:

- model eval:
  - `/api/model-eval/status`
  - `/api/model-eval/generate`
  - `/api/model-eval/next-token`
  - `/api/model-eval/cloze`
  - `/api/model-eval/sentence-suite`
  - `/api/model-eval/results`
- cluster / orchestration:
  - `/api/server-intelligence`
  - `/api/slurm`
- metadata / registry / provenance:
  - `/api/model-artifacts`
  - `/api/model-geometry`
  - `/api/model-lineage`
  - `/api/model-registry`
  - `/api/ledger`
  - `/api/research-notes`
  - `/api/research-streams`
  - `/api/eval-diagnostics`
  - `/api/eval-suites`
  - `/api/model-test`

Important current behavior:

- `server-intelligence` is a read-mostly observability surface
- `slurm` is currently the only generic launch surface
- transformer runtime control is implemented via `model-eval` APIs and the persistent model server
- no API currently exists for PINN/MHD/turbulence/agent execution

### Runtime / Slurm Scripts

Current scripts:

- runtime:
  - [scripts/start_model_server.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/start_model_server.slurm)
  - [scripts/serve_model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/serve_model_eval.py)
- transformer eval:
  - [scripts/mlworkshop_eval_smoke.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/mlworkshop_eval_smoke.slurm)
  - [scripts/run_model_eval_smoke.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_model_eval_smoke.py)
  - [scripts/run_cloze_benchmark.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_cloze_benchmark.slurm)
  - [scripts/run_sentence_benchmark.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_sentence_benchmark.slurm)
  - [scripts/run_checkpoint_smoke.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_checkpoint_smoke.slurm)
  - [scripts/model_eval_cli.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/model_eval_cli.py)
  - [scripts/test_base_model_checkpoint.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/test_base_model_checkpoint.py)
- placeholders:
  - [scripts/posttrain_placeholder.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/posttrain_placeholder.slurm)
  - [scripts/training_placeholder.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/training_placeholder.slurm)

What exists:

- bounded approved templates for transformer runtime/eval/training placeholders

What is missing:

- no approved batch scripts for turbulence, MHD, PINN, or scientific-agent runs
- no managed worker launch script outside transformer eval
- no interactive session registry bootstrap script

### Reusable Python Modules

Current structured code already exists for transformer work:

- [transformer_lab/data.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/data.py)
- [transformer_lab/tokenization.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/tokenization.py)
- [transformer_lab/modeling.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/modeling.py)
- [transformer_lab/training.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/training.py)
- [transformer_lab/fsdp_worker.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/fsdp_worker.py)
- [transformer_lab/evals.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/evals.py)
- [transformer_lab/posttrain.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/posttrain.py)
- [transformer_lab/dashboards.py](/home/b/bl/bluetopazzz/mlworkshop/transformer_lab/dashboards.py)

That means transformer work is already moving toward a proper package boundary.

Current ML Workshop-specific Python orchestration exists in:

- [mlworkshop_intel/model_artifacts.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_artifacts.py)
- [mlworkshop_intel/model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_eval.py)
- [mlworkshop_intel/eval_snapshot.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/eval_snapshot.py)
- [mlworkshop_intel/model_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_registry.py)
- [mlworkshop_intel/hpc_sync.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/hpc_sync.py)
- [mlworkshop_intel/server_intelligence.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/server_intelligence.py)
- [mlworkshop_intel/slurm_templates.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/slurm_templates.py)
- [mlworkshop_intel/research_streams.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/research_streams.py)

What exists:

- metadata and artifact summarization
- runtime status normalization
- trace saving
- notebook metadata summarization

What is missing:

- no unified experiment execution abstraction
- no session registry module
- no worker registry module
- no physics experiment modules

## Interactive Session Problem

### Current Reality

Right now, the only real interactive GPU mechanism is:

- Ronnie requests a Slurm allocation manually with `srun --pty ...`
- the compute node exists outside ML Workshop’s process model
- work must then be launched manually inside that allocation

The frontend can render an interactive `srun` command through [slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts), but it cannot:

- know whether the user actually entered the session
- attach the browser to that shell
- safely run arbitrary notebook or Python code inside it
- register which later outputs came from that session

This is the core mismatch:

- frontend wants object-level control
- Slurm interactive shells are process-level and terminal-level

### Why This Matters

This is currently tolerable for transformer serving because ML Workshop solved it by turning the allocation into a **managed service**:

- Slurm job allocates GPU
- job launches [serve_model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/serve_model_eval.py)
- frontend talks to a network endpoint instead of a shell

Physics and notebook workflows do not yet have an equivalent.

## Interactive Session Design Options

### Option A: Manual Interactive Shell

Flow:

1. frontend renders approved `srun --pty ...` command
2. Ronnie runs it in a terminal
3. Ronnie manually activates env and runs experiments
4. ML Workshop only observes artifacts/logs after the fact

Pros:

- simplest
- matches standard HPC behavior
- lowest implementation risk
- no extra network service inside compute node

Cons:

- weak provenance
- weak status truth
- no real frontend control
- no reliable “session active and usable” semantics
- notebook-centric workflows remain manual and unstructured

Best use:

- debugging
- exploratory notebook work
- emergency/manual operations

Recommendation:

- keep this as a supported fallback, not the primary architecture

### Option B: Managed GPU Worker

Flow:

1. frontend requests a session or experiment
2. Slurm allocates GPU node
3. job starts a managed worker process
4. worker exposes a bounded API
5. frontend submits approved experiment tasks to worker
6. worker records artifacts, logs, state, and run provenance

Pros:

- frontend can actually control execution
- strong provenance
- consistent artifact contract
- can unify transformer and physics workloads
- no arbitrary shell required

Cons:

- requires worker lifecycle design
- requires port and reachability strategy
- requires explicit experiment contracts
- more engineering complexity

Best use:

- transformer eval
- bounded experiment execution
- physics batch-like interactive runs
- session-aware frontend control

Recommendation:

- this should become the **primary medium-term architecture**

### Option C: Persistent Domain-Specific Server

Current example:

- transformer live model server

Pros:

- high performance
- avoids reloading model/checkpoint
- best for repeated inference

Cons:

- specialized
- not a generic experiment execution model
- not appropriate as the only abstraction for notebook-origin workflows

Best use:

- long-lived inference or repeated batch eval for a single domain

Recommendation:

- preserve as a special case under a broader worker/session architecture

### Option D: Batch Jobs Only

Flow:

1. frontend renders approved batch template
2. user submits
3. platform monitors job and artifacts

Pros:

- safe
- standard HPC model
- ideal for repeatable experiments

Cons:

- not interactive
- bad fit for rapid iteration
- weak UX for notebook-style exploration unless modules already exist

Recommendation:

- essential, but insufficient alone

## Recommended Architecture

Use a **three-layer HPC workflow architecture**:

### Layer 1: Session Registry

Purpose:

- represent interactive and managed compute allocations as first-class ML Workshop objects

New concept:

- `HpcSession`

Fields:

- `id`
- `job_id`
- `node`
- `partition`
- `resources`
- `environment`
- `launch_mode`
- `domain`
- `status`
- `started_at`
- `expires_at`
- `worker_url`
- `attach_instructions`
- `artifacts_root`
- `logs`

Suggested file/module:

- `frontend/src/lib/hpcSessions.ts`
- `mlworkshop_intel/hpc_sessions.py`
- artifacts:
  - `artifacts/runtime/sessions/<session_id>.json`

### Layer 2: Experiment Registry

Purpose:

- unify transformer, physics, and agent runs under one launch contract

New concept:

- `ExperimentDefinition`

Suggested files:

- `frontend/src/lib/experimentRegistry.ts`
- `mlworkshop_intel/experiment_registry.py`
- artifact:
  - `artifacts/experiment_registry/registry.json`

### Layer 3: Execution Backends

Supported execution modes:

- `interactive_manual`
- `batch_slurm`
- `managed_worker`
- `persistent_service`

This gives each experiment a bounded set of allowed launch modes instead of one catch-all mechanism.

## Managed GPU Worker Proposal

### What It Should Be

A managed GPU worker is a Slurm-launched bounded process that runs on the allocated compute node and exposes a minimal API for approved experiment tasks.

Suggested startup artifacts:

- `artifacts/runtime/runtime_state.json`
- `artifacts/runtime/server_url.txt`
- `artifacts/runtime/session_registry.json`

Suggested new files:

- `scripts/start_managed_worker.slurm`
- `scripts/serve_hpc_worker.py`
- `mlworkshop_intel/hpc_worker.py`

### Worker API

Start with transformer + generic infra only:

- `GET /health`
- `GET /status`
- `GET /artifacts`
- `POST /run-transformer-eval`
- `POST /run-transformer-generate`
- `POST /run-cloze`
- `POST /run-sentence-suite`
- `POST /run-checkpoint-smoke`
- `POST /stop-run`

Second wave:

- `POST /run-pinn-experiment`
- `POST /run-mhd-experiment`
- `POST /run-turbulence-experiment`
- `POST /run-scientific-agent`

### Practical Constraints

Practical now:

- worker for transformer eval
- worker registry/state
- bounded task queue
- artifact listing

Not practical yet:

- remote execution of arbitrary notebook cells
- generic Python REPL over the web
- safe full interactive-shell replacement

### Reachability Strategy

Current platform already experienced this issue: a compute-node service can exist but not be reachable from the Next host if binding/publication is wrong.

Requirements:

- bind to `0.0.0.0`
- write node and URL into state
- verify from control host after startup
- if unreachable, mark session as `running_unreachable`, not `healthy`

Frontend/API must distinguish:

- `allocated`
- `worker_starting`
- `worker_reachable`
- `worker_unreachable`
- `stopped`

## Batch Job Template System

### Current State

Current approved templates in [slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts):

- interactive GPU session
- persistent model server
- eval smoke suite
- cloze benchmark
- sentence benchmark
- checkpoint smoke
- post-training placeholder
- training placeholder

This is a good starting safety model.

### Needed Expansion

Add explicit experiment templates:

- `run-transformer-posttrain`
- `run-transformer-fsdp-train`
- `run-pinn-experiment`
- `run-mhd-experiment`
- `run-turbulence-experiment`
- `run-scientific-agent-benchmark`

For each template define:

- required env
- GPU/CPU/memory defaults
- config file or config payload path
- output directory
- log path pattern
- artifact manifest path
- retry policy
- cancellation allowed or not

Suggested files:

- `scripts/run_transformer_train.slurm`
- `scripts/run_transformer_posttrain.slurm`
- `scripts/run_pinn_experiment.slurm`
- `scripts/run_mhd_experiment.slurm`
- `scripts/run_turbulence_experiment.slurm`
- `scripts/run_scientific_agent_benchmark.slurm`

Suggested metadata layer:

- `mlworkshop_intel/slurm_templates.py`
- `frontend/src/lib/slurmJobs.ts`

### Frontend Status Display

Each submitted batch job should display:

- template name
- experiment id
- job id
- node
- state
- start time
- elapsed
- log files
- artifact manifest
- cancel action if allowed

## Notebook Extraction Strategy

## Notebook Review

### `transformer.ipynb`

Purpose:

- transformer data prep, corpus construction, tokenization, training orchestration, and eval planning

Evidence:

- repo-local corpus extraction
- FineWeb integration
- phase helpers
- config/data-class patterns

Reusable code already extracted:

- `transformer_lab/`

Recommendation:

- treat this notebook as the reference pattern for the physics extraction effort

### `posttrain_eval.ipynb`

Purpose:

- checkpoint loading, tokenizer load, post-training config, eval path

Status:

- already largely superseded by `mlworkshop_intel/model_eval.py` and the live server path

Recommendation:

- keep as exploratory notebook
- do not make it the primary execution path

### `turbulence.ipynb`

Purpose:

- scientific forecasting over structured physical fields
- data loading
- canonical sample creation/cache
- visualization
- likely model comparison and metrics

Observed structure:

- metadata discovery
- utilities
- HF loader
- canonical sample cache
- visualization cells

Extraction candidates:

- dataset loader wrapper
- canonical sample builder
- experiment config schema
- evaluation/plot summary artifact writer

### `MHD_64.ipynb`

Purpose:

- MHD forecasting / hybrid PINN-style modeling

Observed structure:

- metadata discovery
- utilities
- HF loader
- canonical sample caching
- visualization

Extraction candidates:

- MHD dataset adapter
- model/loss definitions
- training/eval entrypoint
- residual/physics metric artifact contract

### `scienceagentv1.ipynb`

Purpose:

- bounded scientific-agent prototype with expert registry and critic/routing logic

Observed structure:

- physics utilities
- synthetic data generation
- dataset builders
- neural experts
- expert registry and training/scoring
- LLM interface/planner
- runtime memory/session store logic

Extraction candidates:

- expert registry
- benchmark task definitions
- critic/routing module
- experiment result schema

## Proposed Package Layout

Recommended new package:

```text
physics_ai/
  __init__.py
  datasets/
  models/
  losses/
  trainers/
  evaluators/
  experiments/
  configs/
  artifacts/
  agent/
```

Suggested first concrete files:

- `physics_ai/datasets/turbulence.py`
- `physics_ai/datasets/mhd.py`
- `physics_ai/experiments/turbulence_baseline.py`
- `physics_ai/experiments/mhd_hybrid.py`
- `physics_ai/agent/registry.py`
- `physics_ai/agent/critic.py`

### Safest Extraction Order

1. extract dataset/bootstrap helpers from `turbulence.ipynb`
2. extract turbulence baseline experiment runner
3. extract MHD dataset + metric helpers
4. extract MHD hybrid experiment runner
5. extract scientific-agent expert registry and benchmark harness

Why this order:

- turbulence and MHD notebooks already look structurally similar
- dataset/bootstrap code is lower risk than full training loops
- scientific-agent notebook is conceptually broadest and should come later

### Notebook Preservation Plan

Keep notebooks intact as:

- exploratory interfaces
- visual analysis surfaces
- scientific narrative documents

Move production execution into modules:

- notebooks import modules
- frontend/HPC launches modules
- modules emit structured artifacts

## Physics-AI Module Plan

### First Module to Extract

Start with `turbulence.ipynb`.

Why:

- clearest dataset/bootstrap/visualization separation
- likely least semantically overloaded compared to `scienceagentv1.ipynb`
- good candidate for first “physics experiment” batch template

Suggested first deliverable:

- `physics_ai/datasets/turbulence.py`
- `physics_ai/experiments/turbulence_baseline.py`
- `scripts/run_turbulence_experiment.slurm`
- artifact manifest:
  - `artifacts/physics_ai/turbulence/<run_id>/manifest.json`

### Tests Needed

- dataset discovery test
- config parse test
- dry-run artifact manifest test
- smoke training/eval test on a tiny cached sample

## Unified Experiment Registry

The registry should be the control plane for everything.

### Experiment Definition Schema

Each experiment should define:

- `id`
- `name`
- `domain`
- `type`
- `launch_modes`
- `required_resources`
- `environment`
- `config_schema`
- `script_template`
- `worker_action`
- `related_notebook`
- `frontend_page`
- `artifacts`
- `logs`
- `notes`

Example domains:

- `transformer`
- `posttraining`
- `eval`
- `turbulence`
- `mhd`
- `pinn`
- `scientific_agent`

Suggested files:

- `mlworkshop_intel/experiment_registry.py`
- `frontend/src/lib/experimentRegistry.ts`
- `artifacts/experiment_registry/registry.json`

### Pages That Should Consume It

- `/hpc`
  - session and job launch
- `/transformer`
  - eval and training experiments
- `/physics-ai`
  - turbulence/MHD/agent experiments
- `/ledger`
  - provenance and artifact history

## Frontend Workflow Plan

### `/hpc`

This becomes the control plane for compute itself.

Add:

- compute session manager
- active session list
- session attach instructions
- worker status cards
- experiment launcher driven by experiment registry
- job history and logs

### `/transformer`

Keep it domain-specific.

Use:

- active transformer worker/server if present
- launch evals or post-training jobs using approved definitions
- consume session/worker state from `/hpc`, not bespoke logic

### `/physics-ai`

Move from notebook metadata room to experiment control room.

Add:

- notebook-to-module status
- experiment definitions
- batch launch cards
- dataset/config visibility
- artifact viewers for physics runs

### `/ledger`

Unify provenance for:

- sessions
- workers
- Slurm jobs
- experiment runs
- eval traces
- notebook-linked artifacts
- reports and research notes

## Safety Model

The current direction is broadly correct and should be preserved.

Hard rules:

- no arbitrary shell commands from frontend
- no arbitrary Python code execution from frontend
- approved templates only
- preview before submit
- explicit resource confirmation
- explicit cancellation confirmation
- no checkpoint overwrite from frontend
- artifacts isolated by run id
- logs always visible
- run manifests mandatory

Additional required rules:

- worker actions must map to approved experiment ids
- config payloads must validate against experiment schema
- session actions must validate domain and allowed launch mode
- physics notebooks must never be directly executed through raw notebook cell APIs

## Implementation Roadmap

### Milestone 1

HPC session registry + truthful session state.

Build:

- `mlworkshop_intel/hpc_sessions.py`
- `frontend/src/lib/hpcSessions.ts`
- `/api/hpc-sessions`
- `artifacts/runtime/sessions/`

Deliver:

- interactive session objects
- runtime/worker/session distinction
- attach instructions and truthful reachability

### Milestone 2

Approved batch templates and job lifecycle.

Build:

- experiment-aware template metadata
- more explicit job manifests
- standardized log/artifact paths

Files:

- `frontend/src/lib/slurmJobs.ts`
- `mlworkshop_intel/slurm_templates.py`
- new `scripts/run_*.slurm`

### Milestone 3

Managed GPU worker for transformer eval.

Build:

- generic worker registry
- worker lifecycle UI
- worker state persistence

Files:

- `scripts/start_managed_worker.slurm`
- `scripts/serve_hpc_worker.py`
- `mlworkshop_intel/hpc_worker.py`

### Milestone 4

Extract first physics-AI notebook into runnable module.

Start with turbulence:

- `physics_ai/datasets/turbulence.py`
- `physics_ai/experiments/turbulence_baseline.py`
- `scripts/run_turbulence_experiment.slurm`

### Milestone 5

Add PINN/MHD experiment launch from frontend.

Files:

- `physics_ai/datasets/mhd.py`
- `physics_ai/experiments/mhd_hybrid.py`
- frontend `/physics-ai` launch cards
- `/api/experiments`

### Milestone 6

Unified experiment registry + ledger provenance.

Files:

- `mlworkshop_intel/experiment_registry.py`
- `frontend/src/lib/experimentRegistry.ts`
- `artifacts/experiment_registry/registry.json`
- ledger extensions

## Recommended First Implementation Push

The first push should **not** try to solve notebooks, managed workers, and physics launch all at once.

Do this first:

1. formalize `HpcSession`
2. add `/api/hpc-sessions`
3. connect `/hpc` to truthful session state
4. refactor current Slurm templates into experiment-aware definitions
5. add experiment registry entries for existing transformer jobs
6. make `start-model-server` a first-class worker-backed session type

Why this first:

- it aligns with the current strongest path in the repo
- it fixes the biggest conceptual gap: compute/session truth
- it creates the same control-plane primitives physics workflows will later need

Concrete first files:

- `frontend/src/lib/hpcSessions.ts`
- `mlworkshop_intel/hpc_sessions.py`
- `frontend/src/app/api/hpc-sessions/route.ts`
- `frontend/src/lib/experimentRegistry.ts`
- `mlworkshop_intel/experiment_registry.py`

Concrete first frontend updates:

- `/hpc`:
  - active sessions panel
  - worker reachability panel
  - launch mode selector
- `/transformer`:
  - show “using session X / worker Y”
- `/ledger`:
  - show session/job linkage

Concrete first tests:

- session-state parsing
- session registry persistence
- template-to-experiment mapping
- worker reachability truth rules
- artifact manifest schema validation

## Final Recommendation

Build ML Workshop as:

- a **session-aware HPC control plane**
- a **bounded worker-execution system**
- an **experiment-registry-driven launcher**
- a **module-backed scientific ML platform**

Not as:

- a generic remote shell in the browser
- a notebook execution engine
- a collection of unrelated Slurm buttons

That gives Ronnie a system that can:

- request compute
- understand where it exists
- launch approved workloads
- monitor them honestly
- preserve provenance
- gradually absorb notebook research into reusable experiment modules

without losing HPC safety or scientific flexibility.
