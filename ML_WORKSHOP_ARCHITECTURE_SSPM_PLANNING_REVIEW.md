# ML Workshop Architecture SSPM Planning Review

Date: June 12, 2026

## 1. Executive Summary

ML Workshop is currently three overlapping systems sharing one repository:

1. a notebook-first scientific research repo
2. a Next.js observability and control application
3. an artifact-backed orchestration layer spanning transformer, HPC, and physics-AI workflows

The repository already contains strong pieces:

- transformer runtime/eval orchestration via [frontend/src/lib/modelEvalGateway.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalGateway.ts)
- host/Slurm/runtime inspection via [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts)
- physics run/comparison/visualization aggregation via [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- module-backed physics execution under [physics_ai/](/home/b/bl/bluetopazzz/mlworkshop/physics_ai)

The core weakness is not missing features. It is architectural multiplicity of truth. The live UI merges:

- runtime JSON state
- runtime HTTP state
- Slurm CLI state
- artifact snapshots
- notebook metadata
- duplicated hardcoded registries in TypeScript and Python

That creates visible contradictions in `/`, `/transformer`, `/hpc`, `/physics-ai`, and `/ledger`.

The most serious live issue observed during this review was a cross-domain state join bug: `/transformer` displayed the physics runtime session as its active session provenance. That is not a cosmetic defect. It is a source-of-truth failure.

SSPM is a strong fit for ML Workshop because most of the system already wants to be modeled as state entities plus transitions:

- jobs
- sessions
- experiments
- runs
- traces
- artifacts
- comparisons
- UI selections
- planning episodes

The next architectural move should be state normalization, not more surface-level UI iteration.

Three further points should be treated as central, not secondary:

1. SSPM is not just a cleanup methodology. It is a candidate compute architecture for software execution.
2. Planning evals should be treated as exploratory agent-runtime evidence, not merely notebook curiosity.
3. Architecture observability should evolve toward a computational microscope for neural systems, not just improved interpretability UI.

## 2. Live Runtime Findings

### Runtime setup and verification

Environment used:

- env: `micromamba activate torch-gpu`
- Node: `v24.13.0`
- npm: `11.6.2`
- frontend dependency check: `cd frontend && npm install`
- dev server path exercised: `cd frontend && npm run dev -- --hostname 127.0.0.1 --port 3000`
- production-like path exercised earlier in the review: `cd frontend && npm start -- --hostname 127.0.0.1 --port 3000`

Observed runtime notes:

- `npm install` completed and reported `changed 1 package`
- `npm install` also reported `2 moderate severity vulnerabilities`
- the `npm start` path was the more stable live inspection path on this host
- the `npm run dev` path started successfully, but browser/HTTP reachability was less stable during review

Validation run:

- `pytest -q`: `43 passed, 6 warnings`
- `cd frontend && npm run lint`: passed
- `cd frontend && npm run build`: passed earlier in the same `torch-gpu` env

### Route review

Inspected live:

- `/`
- `/transformer`
- `/hpc`
- `/physics-ai`
- `/ledger`

Additional route discovery:

- `/comparison` is not a standalone route
- `/architecture` is not a standalone route
- both concepts currently exist as tab states inside `/physics-ai`

### `/`

Observed:

- coherent mission-control visual identity
- status strip mixed contradictory truths
- example contradiction:
  - `GPU status offline`
  - `Active node corruption`
  - live/latest eval framing remained present

Interpretation:

- [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx) is synthesizing status from [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts), [frontend/src/lib/modelArtifacts.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelArtifacts.ts), and eval artifacts without a clear precedence rule

### `/transformer`

Observed:

- route structure and internal room navigation are clear
- runtime provenance was wrong
- page showed:
  - `Session identity: Physics Control Service`
  - session `worker-physics-runtime`
  - node `segfault`
  - worker `http://127.0.0.1:8031`

Interpretation:

- transformer domain state is being contaminated by physics worker state inside [frontend/src/lib/hpcSessions.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSessions.ts)
- this is the clearest correctness bug discovered in the live app

### `/hpc`

Observed:

- page has useful operational surface area
- visible contradictions included:
  - runtime `UNKNOWN`
  - current node `corruption`
  - host role `login`
  - CUDA `ready`
  - health `Unavailable`
  - reachable `false`
  - server URL `http://corruption:8011`

Interpretation:

- [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts) is doing direct command execution, inference, and live-runtime merge in one place
- [frontend/src/app/hpc/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/hpc/page.tsx) then surfaces that synthesis as if it were normalized truth

### `/physics-ai`

Observed:

- route is materially populated and not empty
- current route feels artifact-backed rather than live-runtime-native
- stale language remains visible, including `Direct prediction slices unavailable`

Interpretation:

- physics room functionality is real, but liveness semantics are weak
- [frontend/src/app/physics-ai/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/physics-ai/page.tsx) and [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts) prioritize manifest/index truth over runtime truth

### `/ledger`

Observed:

- strong provenance framing
- route mixes traces, reports, logs, sessions, physics runs, notes, and imports into one filesystem-oriented surface
- root-level `*_REPORT.md` files are directly surfaced

Interpretation:

- `/ledger` is currently a filesystem browser plus provenance panel, not a normalized event ledger

### Narrow viewport / responsiveness finding

During narrow-viewport browser re-checks, the live app became unreachable and returned connection-refused pages until the runtime was restarted. That is not a proof of a frontend CSS bug by itself, but it is evidence that review-time runtime stability is weaker than it should be. The dev path on this host is notably less stable than the production-like start path.

## 3. Repository Map

### Top-level structure

Primary repository areas:

- `frontend/`
- `mlworkshop_intel/`
- `physics_ai/`
- `scripts/`
- `tests/`
- `artifacts/`
- `artifacts_transformer/`
- `artifacts_500m_kb/`
- `logs/`
- `hpc_sync/`
- notebooks and root-level reports/docs

### `frontend/src/app`

Status: `ACTIVE`

Purpose:

- route composition
- API entrypoints
- page-level SSR data assembly

Main page files:

- [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx)
- [frontend/src/app/transformer/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/transformer/page.tsx)
- [frontend/src/app/hpc/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/hpc/page.tsx)
- [frontend/src/app/physics-ai/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/physics-ai/page.tsx)
- [frontend/src/app/ledger/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/ledger/page.tsx)

API route surface:

- `eval-diagnostics`
- `eval-suites`
- `hpc-sessions`
- `ledger`
- `model-artifacts`
- `model-eval/*`
- `model-geometry`
- `model-lineage`
- `model-registry`
- `model-test`
- `physics-ai/*`
- `research-notes`
- `research-streams`
- `server-intelligence`
- `slurm`

### `frontend/src/components`

Status: mostly `ACTIVE`, some `EXPERIMENTAL`

Key components:

- [TransformerRoom.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/TransformerRoom.tsx): active room shell
- [ModelEvalWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelEvalWorkbench.tsx): active transformer workbench
- [SlurmWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SlurmWorkbench.tsx): active launcher UI
- [PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx): active physics room
- [LedgerWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/LedgerWorkbench.tsx): active ledger UI
- [NeuralArchitectureCinema.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/NeuralArchitectureCinema.tsx): experimental architecture observability surface
- [SuitePanels.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SuitePanels.tsx): shared panel/observatory surface

### `frontend/src/lib`

Status: `ACTIVE`, architecturally overloaded

Purpose:

- the effective application backend for the Next app

High-value files:

- [modelEvalGateway.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalGateway.ts)
- [modelEvalApi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalApi.ts)
- [liveModelServer.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/liveModelServer.ts)
- [serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts)
- [hpcSessions.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSessions.ts)
- [slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)
- [experimentRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/experimentRegistry.ts)
- [physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- [researchStreams.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/researchStreams.ts)
- [researchNotes.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/researchNotes.ts)

### `mlworkshop_intel/`

Status: mixed `ACTIVE`, `DUPLICATED`, `EXPERIMENTAL`

Purpose:

- Python-side eval/runtime/artifact support

Key files:

- [model_eval.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_eval.py)
- [eval_snapshot.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/eval_snapshot.py)
- [model_artifacts.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_artifacts.py)
- [physics_runtime.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_runtime.py)
- [physics_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_registry.py)
- [physics_artifacts.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_artifacts.py)
- [hpc_sync.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/hpc_sync.py)
- [research_streams.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/research_streams.py)
- [server_intelligence.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/server_intelligence.py)
- [hpc_sessions.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/hpc_sessions.py)
- [slurm_templates.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/slurm_templates.py)
- [experiment_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/experiment_registry.py)

### `physics_ai/`

Status: `ACTIVE` implementation layer, `EXPERIMENTAL` in scientific maturity

Purpose:

- module-backed physics dataset, model, experiment, and evaluation execution

Key files:

- [physics_ai/schemas.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/schemas.py)
- [physics_ai/inference_models.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/inference_models.py)
- [physics_ai/experiments/__init__.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/__init__.py)
- [physics_ai/experiments/turbulence_baseline.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/turbulence_baseline.py)
- [physics_ai/experiments/turbulence_hybrid.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/turbulence_hybrid.py)
- [physics_ai/experiments/mhd_baseline.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/mhd_baseline.py)
- [physics_ai/experiments/mhd_hybrid.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/mhd_hybrid.py)
- [physics_ai/evaluators/visualization_summary.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/evaluators/visualization_summary.py)
- [physics_ai/datasets/turbulence.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/datasets/turbulence.py)
- [physics_ai/datasets/mhd.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/datasets/mhd.py)

### `scripts/`

Status: mixed `ACTIVE`, `EXPERIMENTAL`, `LEGACY`

Active categories:

- model server runtime scripts
- physics service/worker scripts
- physics export scripts
- Slurm scripts for transformer and physics runs

Legacy/placeholder categories:

- `posttrain_placeholder.slurm`
- `training_placeholder.slurm`

### `tests/`

Status: `ACTIVE`, but incomplete

Observed test files include:

- transformer artifact/eval tests
- HPC/session tests
- physics runtime tests
- eval snapshot tests
- suite asset tests

Coverage remains narrow relative to platform scope.

### Notebooks

Status: `EXPERIMENTAL SOURCE` or `HISTORICAL SOURCE`

Notebooks with ongoing architectural relevance:

- `transformer.ipynb`
- `dense_eval.ipynb`
- `posttrain_eval.ipynb`
- `turbulence.ipynb`
- `MHD_64.ipynb`
- `scienceagentv1.ipynb`

## 4. Active vs Legacy Inventory

### Active

- page routes under `frontend/src/app/*`
- core frontend orchestration under `frontend/src/lib/*`
- transformer eval runtime and CLI bridge
- live runtime file/HTTP readers
- Slurm template rendering/submission UI
- HPC sync imports
- physics module-backed experiments
- physics observatory artifact readers

### Legacy

- training/posttrain placeholder Slurm templates
- notebook-era copy that still appears in UI/manifests
- root-level reports being treated as quasi-live ledger content

### Duplicated

- frontend and Python experiment registries:
  - [frontend/src/lib/experimentRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/experimentRegistry.ts)
  - [mlworkshop_intel/experiment_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/experiment_registry.py)
- frontend and Python Slurm template registries
- frontend and Python session concepts
- frontend and Python model/registry abstractions
- frontend and Python server intelligence concepts

### Experimental

- architecture observability layer in physics UI
- notebook metadata streams
- planning/agent concepts inside `scienceagentv1.ipynb`
- some physics comparison/readiness semantics

### Generated

- `artifacts/`
- `artifacts_transformer/`
- `artifacts_500m_kb/`
- `logs/`
- browser evidence files
- export bundles
- runtime state JSON

## 5. Route/API/Data Flow Audit

### `/`

Page root:

- [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx)

Data sources:

- [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts)
- [frontend/src/lib/modelArtifacts.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelArtifacts.ts)
- [frontend/src/lib/modelRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelRegistry.ts)
- [frontend/src/lib/researchStreams.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/researchStreams.ts)
- [frontend/src/lib/evalDiagnostics.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/evalDiagnostics.ts)
- [frontend/src/lib/evalArtifacts.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/evalArtifacts.ts)

Problem:

- route is a composite summary view without normalized truth arbitration

### `/transformer`

Page root:

- [frontend/src/app/transformer/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/transformer/page.tsx)

UI shell:

- [frontend/src/components/TransformerRoom.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/TransformerRoom.tsx)
- [frontend/src/components/ModelEvalWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelEvalWorkbench.tsx)

Main runtime flow:

1. route pulls server intelligence and session summary
2. route pulls eval status and result payload
3. [frontend/src/lib/modelEvalGateway.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalGateway.ts) chooses among:
   - live runtime via [frontend/src/lib/liveModelServer.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/liveModelServer.ts)
   - CLI path via [frontend/src/lib/modelEvalApi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelEvalApi.ts)
   - snapshot fallback via [mlworkshop_intel/eval_snapshot.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/eval_snapshot.py)
4. API surface reflects this:
   - [frontend/src/app/api/model-eval/status/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/status/route.ts)
   - [frontend/src/app/api/model-eval/generate/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/generate/route.ts)
   - [frontend/src/app/api/model-eval/next-token/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/next-token/route.ts)
   - [frontend/src/app/api/model-eval/cloze/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/cloze/route.ts)
   - [frontend/src/app/api/model-eval/sentence-suite/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/sentence-suite/route.ts)
   - [frontend/src/app/api/model-eval/results/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/model-eval/results/route.ts)

Main issue:

- runtime state is not single-source; it is resolved by fallback order

### `/hpc`

Page root:

- [frontend/src/app/hpc/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/hpc/page.tsx)

UI surface:

- [frontend/src/components/SlurmWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SlurmWorkbench.tsx)
- shared panels in [frontend/src/components/SuitePanels.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SuitePanels.tsx)

Data sources:

- [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts)
- [frontend/src/lib/hpcSessions.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSessions.ts)
- [frontend/src/lib/hpcSync.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSync.ts)
- [frontend/src/lib/hpcRecommendations.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcRecommendations.ts)
- [frontend/src/lib/slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)

API surface:

- [frontend/src/app/api/server-intelligence/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/server-intelligence/route.ts)
- [frontend/src/app/api/hpc-sessions/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/hpc-sessions/route.ts)
- [frontend/src/app/api/slurm/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/slurm/route.ts)

Main issue:

- host-level probes, queue state, runtime files, and experiment metadata are fused in-process

### `/physics-ai`

Page root:

- [frontend/src/app/physics-ai/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/physics-ai/page.tsx)

UI surface:

- [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx)

Data sources:

- [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- [frontend/src/lib/researchStreams.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/researchStreams.ts)

Backend/runtime producers:

- [mlworkshop_intel/physics_runtime.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_runtime.py)
- [mlworkshop_intel/physics_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/physics_registry.py)
- [physics_ai/experiments/__init__.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/experiments/__init__.py)

API surface:

- [frontend/src/app/api/physics-ai/status/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/status/route.ts)
- [frontend/src/app/api/physics-ai/experiments/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/experiments/route.ts)
- [frontend/src/app/api/physics-ai/comparisons/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/comparisons/route.ts)
- [frontend/src/app/api/physics-ai/visualizations/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/visualizations/route.ts)
- [frontend/src/app/api/physics-ai/architectures/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/architectures/route.ts)
- [frontend/src/app/api/physics-ai/reports/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/reports/route.ts)
- [frontend/src/app/api/physics-ai/launch/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/physics-ai/launch/route.ts)

Artifact roots:

- `artifacts/physics_ai/turbulence/*`
- `artifacts/physics_ai/mhd/*`
- `artifacts/physics_ai/comparisons/*`

Main issue:

- route is a sophisticated artifact/index room, but not yet a state-native runtime room

### `/ledger`

Page root:

- [frontend/src/app/ledger/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/ledger/page.tsx)

UI surface:

- [frontend/src/components/LedgerWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/LedgerWorkbench.tsx)

Data sources:

- direct filesystem scans for traces
- direct filesystem scans for logs
- direct filesystem scans for root reports
- imported summaries from HPC sync
- session summary
- notes
- physics summary

API surface:

- [frontend/src/app/api/ledger/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/ledger/route.ts)

Main issue:

- ledger bypasses any normalized backend truth model

## 6. UI + Scientific Visualization Review

### General UI

Strengths:

- clear room-based mental model
- stronger visual direction than a default dashboard
- large screens read well at first glance

Weaknesses:

- semantic truth is weaker than visual clarity
- runtime labels overstate certainty
- provenance is present but not normalized
- multiple concepts are overloaded:
  - job
  - session
  - runtime
  - worker
  - service
  - run

### Architecture interpretability review

Current architecture observability path centers on:

- [frontend/src/components/NeuralArchitectureCinema.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/NeuralArchitectureCinema.tsx)
- physics architecture payloads loaded by [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- model structure truth partly available from [physics_ai/inference_models.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/inference_models.py)

Assessment:

- current diagrams are more interpretability theater than true computational graph inspection
- visual language is stronger than graph fidelity
- tensor and module semantics exist in code, but not yet fully surfaced with rigorous structure

Gaps versus research-grade architecture introspection:

- incomplete tensor shape propagation in UI
- limited branch/residual fidelity
- insufficient distinction between conceptual stages and true module graph
- weak coupling between actual `forward_with_trace()` payloads and rendered architecture semantics
- no stable semantic zoom or explicit layout collision strategy documented

Level 1 improvement:

- show explicit input/output shapes per architecture node
- distinguish conceptual operator stages from true traced modules
- surface residual/branch links more precisely
- add graph legend for learned path vs constraint path vs correction path

Level 2 research-grade observability:

- true computational graph extraction via `torch.fx` or structured hook export
- activation overlays tied to real layer identity
- tensor geometry view with channel/spatial compression
- receptive-field and parameter-density annotations
- module attribution and failure propagation layers

Responsive/layout concerns:

- route density is high
- no catastrophic overlap was captured in the main desktop pass
- however runtime instability during narrow-viewport verification prevented a stronger responsiveness conclusion
- layout review should be paired with automated browser assertions once runtime stability is normalized

## 7. Planning Eval Review

I did not find a distinct production planning-eval package or a clearly isolated uploaded benchmark artifact in the repo tree reviewed here.

The strongest planning-relevant source is:

- [scienceagentv1.ipynb](/home/b/bl/bluetopazzz/mlworkshop/scienceagentv1.ipynb)

It contains:

- planner framing
- schema-constrained proposal logic
- expert routing/tournament concepts
- critic and acceptance logic
- memory and reporting concepts
- domain-isolated session store concepts

Classification:

- interesting research signal
- exploratory prototype
- not validated empirical proof
- not a production-grade benchmark harness

Best framing:

- exploratory systems evidence
- early agent-runtime signal
- policy/procedure evaluation substrate
- not publication-grade empirical proof

Interesting signal:

- planner/critic separation
- bounded proposals
- stateful memory thinking
- explicit acceptance criteria

Not yet validated:

- generalization of routing logic
- benchmark robustness
- reproducibility across stable artifact schema
- integration with app runtime or ledger contracts

Speculative opportunity:

- planning-aware experiment orchestration
- runtime diagnosis loops
- bounded repair/retry agents
- verification-aware planning traces

What should be formalized from a systems perspective:

- planner state
- memory state
- critique depth
- retry policy
- tool-routing behavior
- verification transitions
- branching factor
- ambiguity handling cost

Useful formal view:

- policy: `pi(a_t | s_t)`
- episode state: `s_t = {context, memory, tool_state, critique_state, verification_state}`
- transition path:
  - planner -> proposal
  - proposal -> critic
  - critic -> revision
  - revision -> execution
  - execution -> verification

Meaning:

- planning evals are not only benchmark prompts
- they are early agentic policy evaluation traces

Recommended production extraction:

- `mlworkshop_intel/planning_eval.py`
- `artifacts/planning_evals/`
- `tests/test_planning_eval.py`

## 8. SSPM Applicability Analysis

SSPM is highly applicable to ML Workshop, but selectively.

Important correction:

- SSPM should not be framed as "state machine cleanup"
- the stronger claim is that some software subsystems can be transformed into computational state spaces that admit batching, tensorization, linearization, database-backed normalization, and accelerated transition execution

In that stronger reading, ML Workshop is not just a candidate for cleaner schemas. It is a candidate for state-native computation.

### Transformer subsystem

State:

- current checkpoint/model
- runtime availability
- prompt/eval request
- generation result
- token distribution
- suite progress
- trace history

External inputs:

- user prompt
- eval request
- checkpoint changes
- runtime availability changes

Transitions:

- `submit_generation`
- `submit_next_token_probe`
- `run_cloze_case`
- `run_sentence_suite`
- `append_eval_trace`

Applicability:

- strong
- this subsystem is already close to state-machine form but currently encoded as fallback logic

### HPC subsystem

State:

- jobs
- sessions
- host role
- GPU inventory
- runtime reachability
- queue state

External inputs:

- Slurm submit/cancel
- job completion
- runtime start/stop
- user inspection

Transitions:

- `launch_job`
- `allocate_session`
- `detect_worker`
- `mark_runtime_unreachable`
- `cancel_job`

Applicability:

- very strong
- current implementation is exactly the kind of transition system SSPM should normalize

### Physics-AI subsystem

State:

- run manifests
- experiment definitions
- comparison manifests
- tensor bundles
- visualization readiness
- architecture observability bundles

External inputs:

- experiment launch
- replay/export completion
- dataset/field/timestep selection
- comparison selection

Transitions:

- `launch_physics_experiment`
- `write_run_bundle`
- `compute_dataset_comparison`
- `query_tensor_slice`
- `emit_visualization_payload`

Applicability:

- strong
- especially suitable for separating index state from tensor state

### Ledger subsystem

State:

- events
- traces
- indexed artifacts
- notes
- reports
- session provenance

External inputs:

- new run
- new trace
- new note
- new artifact

Transitions:

- `append_ledger_event`
- `index_artifact`
- `attach_note`

Applicability:

- strong
- better as append-only indexed state than filesystem scan

### Where SSPM is weaker

- deeply narrative notebook exploration
- irregular prose-heavy research notes
- sparse one-off manual investigation steps

Conclusion:

- SSPM should not replace notebook research
- SSPM should normalize the runtime/control/provenance substrate around that research

### SSPM decomposition map

| subsystem | state-space form | tensorizable | GPU-accelerable | note |
| --- | --- | --- | --- | --- |
| transformer eval | strong | strong | strong | prompts, results, token/confidence traces naturally batch |
| planning eval | strong | partial | likely | policy episodes and retry traces are stateful; embedding/scoring layers are accelerable |
| HPC orchestration | strong | reducer form | moderate | mostly reducer/index logic, not dense tensor compute |
| physics rollouts | already strong | strong | strong | native tensor/state evolution problem |
| physics comparisons | strong | strong | strong | field/timestep/metric matrices are natural compute objects |
| ledger | moderate | moderate | weak | better as append/index/query state than GPU workload |
| research notes | weak | weak | none | narrative state, not worth forcing into tensor compute |
| UI projections | moderate | partial | low | selector/reducer/value cache problem more than GPU problem |

### SSPM as compute architecture

The missing but important architectural question is:

- which ML Workshop subsystems can be rewritten as accelerated state transitions rather than imperative orchestration code?

That yields a stronger target model:

- workflows become trajectories
- UI becomes projection of normalized state
- orchestration becomes transition algebra
- planning becomes constrained state search
- acceleration comes from tensorized reducers, matrix-aligned batches, and indexed state stores

## 9. Linearization + Accelerated Compute Opportunities

### Worth linearizing

1. Transformer eval requests/results
   - current form: per-request orchestration
   - target: `eval_result_matrix[prompt, model, eval_type]`

2. Physics rollout metrics
   - current form: mixed JSON and `.npy`
   - target: `rollout_error_tensor[run, field, timestep]`

3. Physics slice projection cache
   - current form: repeated slice extraction
   - target: indexed projection tensor/cache by `(run, field, plane, depth, timestep)`

4. Job/session status reconciliation
   - current form: repeated host commands and heuristics
   - target: state tables plus reducer

5. Ledger indexing
   - current form: directory scan
   - target: columnar or indexed artifact table

### Possibly worth linearizing

6. Confidence/entropy trajectories for transformer eval
7. physics comparison matrices by dataset/model/metric
8. UI selection state for deterministic projection caching

### Not strongly worth linearizing

9. notebook markdown/prose streams
10. highly branchy ad hoc planning narratives until they are formalized into structured episodes

### Database-backed opportunities

- SQLite or DuckDB for artifact/event/query truth
- Arrow/Parquet for eval traces and physics comparison summaries
- manifest index generation from backend, not frontend scans

### SSPM-native compute opportunities

These are stronger than ordinary refactors:

1. reducer compilation for job/session truth
   - current: mixed imperative synthesis in TS
   - target: explicit transition reducer over normalized state tables

2. tensorized eval execution
   - current: request-by-request fallback control
   - target: batched prompt/eval/operator execution

3. planning trajectory tensorization
   - current: notebook-native prototype traces
   - target: episode/state/action/critique tensors for policy analysis

4. observability projection compilation
   - current: ad hoc visualization payload construction
   - target: reusable tensor projections and state-derived views

## 10. Performance Findings

1. Frontend `src/lib` layer is acting as an in-process backend.
   - this increases repeated synchronous file and command work

2. `serverIntelligence.ts` is expensive architecturally.
   - it shells out to `hostname`, `sinfo`, `squeue`, `nvidia-smi`, and `scontrol`
   - it also merges live runtime state

3. Ledger route does repeated filesystem scans.
   - this is low-scale acceptable now but not a durable architecture

4. Physics slice loading is smarter than full-browser tensor push.
   - current design already avoids raw 3D tensor flood to browser
   - that is good

5. Transformer eval gateway favors robustness over clean state.
   - useful operationally
   - costly semantically

6. Dev-path runtime stability is weaker than it should be on this host.
   - not enough evidence to call it a code defect
   - enough evidence to treat it as operational fragility

## 11. Architectural Risks

1. Duplicate registries will continue drifting.
2. Frontend-side orchestration will keep growing backend responsibilities without backend discipline.
3. Cross-domain state contamination already exists in live UI.
4. Ledger remains noisy until reports and artifacts are typed and indexed separately.
5. Dirty worktree plus generated artifact sprawl increases ambiguity around authoritative source.
6. Notebook provenance is valuable, but without extraction discipline it keeps leaking into runtime semantics.

## 12. Cleanup Plan

### Safe cleanup candidates

- stop surfacing root-level reports as active ledger content by default
- explicitly mark placeholder Slurm templates as legacy
- converge duplicated registries into one generated truth path

### Risky cleanup candidates

- deleting notebooks
- deleting physics artifacts used by the live UI
- removing `hpc_sync/` before replacing its current observability role

### Must-keep historical artifacts

- core notebooks
- major architecture and research review docs
- transformer smoke/provenance artifacts

### Generated artifacts that should be better isolated or gitignored

- runtime state JSON
- copied logs
- browser evidence
- physics observatory outputs
- eval request scratch files

## 13. Refactor Recommendations

### Immediate

1. Hard-scope session joins by domain so transformer cannot inherit physics worker state.
2. Introduce explicit truth precedence for runtime panels:
   - live runtime
   - active Slurm state
   - snapshot artifact
   - unavailable
3. Stop using root report scans as first-class ledger content.

### Short term

4. Move experiment/template/session definitions to one backend truth layer.
5. Generate frontend-consumable registry artifacts from that backend truth.
6. Replace ad hoc HPC synthesis with `Jobs` and `Sessions` reducers.
7. Normalize physics comparison readiness as explicit state instead of mixed narrative fields.

### Medium term

8. Introduce indexed artifact/event ledger.
9. Extract planning-eval backend module from notebook source.
10. Add browser integration tests for runtime truth and route consistency.

### Long term

11. Build state-native research operating layer across transformer, HPC, physics, and planning subsystems.

## 14. Proposed State-Native Architecture

Suggested new package:

- `mlworkshop_intel/state_space/`

Suggested files:

- `schemas.py`
- `registry.py`
- `transitions.py`
- `queries.py`
- `tensorize.py`
- `acceleration.py`
- `provenance.py`
- `reducers.py`
- `linearize.py`
- `planner.py`
- `projection.py`

Suggested state entities:

- `Jobs`
- `Sessions`
- `Experiments`
- `Runs`
- `Models`
- `Artifacts`
- `EvalTraces`
- `PhysicsComparisons`
- `ResearchNotes`
- `UiSelections`
- `PlanningEpisodes`

Suggested core abstractions:

- `StateEntity`
- `Transition`
- `Reducer`
- `TensorProjection`
- `Accelerator`
- `LinearizationHeuristic`
- `StateQuery`

Suggested tensor layers:

- `eval_result_matrix`
- `rollout_error_tensor`
- `field_metric_tensor`
- `activation_tensor`
- `latent_trajectory_tensor`
- `job_resource_state`

Storage model:

- short term: JSONL + generated manifest index
- medium term: SQLite or DuckDB for truth/query
- tensor layer: `.npy` plus Arrow/Parquet where query pattern benefits

Core principle:

- indexed database state is truth
- tensors are compute
- frontend consumes normalized projections only

Extended principle:

- not every subsystem should be tensorized
- every subsystem should be evaluated for whether its transitions can be normalized, batched, reduced, or accelerated
- SSPM is therefore a selective computational methodology, not a universal rewrite rule

## 15. Research Roadmap

### 1 to 3 days

- fix transformer/physics session contamination
- mark placeholder training templates as legacy in UI
- remove root report scan from default ledger surface
- define canonical runtime truth precedence

### 1 to 2 weeks

- unify registries
- add artifact/event index
- normalize job/session state reducer
- add route truth integration tests
- extract early planning-eval module skeleton
- build first SSPM substrate with reducer and tensor projection abstractions

### 1 to 2 months

- full SSPM-aligned state layer
- planning episode schema and artifact contracts
- physics/transformer trace tensorization
- DuckDB/Arrow-backed ledger and eval analytics
- more rigorous architecture interpretability exports
- planning eval multi-model protocol for comparable agent-runtime analysis
- first compiled transition/reducer layer for jobs, sessions, and eval traces

### Long term

- state-native research operating system for ML Workshop
- planning-aware experiment orchestration
- research-grade architecture/activation/constraint observability
- explicit provenance graph across runs, sessions, jobs, artifacts, and agents
- computational microscope for neural systems

## 16. Immediate Next Actions

1. Fix [frontend/src/lib/hpcSessions.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSessions.ts) so sessions are domain-scoped and transformer room only sees transformer runtime sessions.
2. Split [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts) into:
   - raw probe collection
   - normalized reducer
   - UI projection
3. Replace root-level report enumeration in [frontend/src/app/ledger/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/ledger/page.tsx) with typed artifact index queries.
4. Generate registry artifacts from Python and consume them in:
   - [frontend/src/lib/experimentRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/experimentRegistry.ts)
   - [frontend/src/lib/slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)
5. Extract planning episode and critic trace concepts from [scienceagentv1.ipynb](/home/b/bl/bluetopazzz/mlworkshop/scienceagentv1.ipynb) into a bounded backend module.
6. Add browser assertions for:
   - `/transformer` session identity
   - `/hpc` truth consistency
   - `/physics-ai` readiness labeling
   - `/ledger` artifact/report separation
7. Write an SSPM decomposition table per subsystem and mark:
   - state-space strength
   - tensorizability
   - acceleration leverage
   - storage model
8. Define architecture observability requirements as a neural microscope problem:
   - structure
   - dynamics
   - failure
   - geometry

## Bottom Line

ML Workshop already has enough real substance to become a strong research operating environment. What it lacks is not ambition or UI work. It lacks normalized state, explicit transition logic, and a disciplined separation between:

- runtime truth
- artifact truth
- notebook provenance
- UI projection

SSPM is useful here because it attacks exactly that problem. The right next move is to make the platform state-native, not to keep adding more rooms and panels on top of unresolved truth fusion.

One more refinement is important:

- SSPM should be treated as a candidate compute architecture for software execution, not only as a cleanup rubric
- planning evals should be treated as early agent-runtime evidence with measurable state/action/critique trajectories
- architecture observability should be built as a computational microscope for neural systems, not just better architecture diagrams
