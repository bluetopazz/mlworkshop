# ML Workshop LLM Intelligence Suite Report

Date: 2026-06-03
Branch: `reconcile/model-eval-with-hpc`

## Summary

ML Workshop now behaves like a broader LLM engineering lab rather than only a live eval cockpit.

New scope now includes:

- live model interaction through the persistent Slurm GPU server
- server / GPU / Slurm intelligence panels
- safe Slurm job template abstraction
- model registry scaffolding for base and future post-trained checkpoints
- curated post-training eval suite definitions
- trace-level diagnostics summaries
- exploratory geometry / topology lab scaffold
- stronger training observatory metrics views

The live base-model runtime remains primary. Smoke artifacts remain secondary fallback and provenance.

## Server Intelligence

Added:

- [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts)
- `GET /api/server-intelligence`

Data sources:

- `artifacts/runtime/runtime_state.json`
- live runtime `/health`
- `sinfo`
- `squeue`
- `scontrol show job`
- `nvidia-smi` where available

Surface now includes:

- current node
- current partition
- model server job id
- model server node
- model server health
- queue depth
- runtime uptime
- CUDA status
- cluster GPU information
- active job count
- queued job count

Verified live runtime context:

- model server job: `32753`
- node: `corruption`
- device: `cuda`
- GPU: `NVIDIA RTX A6000`
- checkpoint step: `499999`
- health: `healthy`

## Slurm Abstraction

Added:

- [frontend/src/lib/slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)
- `GET/POST /api/slurm`
- [frontend/src/components/SlurmWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/SlurmWorkbench.tsx)

Added approved template scripts:

- [scripts/start_model_server.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/start_model_server.slurm)
- [scripts/mlworkshop_eval_smoke.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/mlworkshop_eval_smoke.slurm)
- [scripts/run_cloze_benchmark.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_cloze_benchmark.slurm)
- [scripts/run_sentence_benchmark.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_sentence_benchmark.slurm)
- [scripts/run_checkpoint_smoke.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/run_checkpoint_smoke.slurm)
- [scripts/posttrain_placeholder.slurm](/home/b/bl/bluetopazzz/mlworkshop/scripts/posttrain_placeholder.slurm)

Supported actions:

- list templates
- render exact script
- submit template
- query job status
- read job logs
- cancel only with explicit `allowCancel=true`

No hidden job launch path was added.

## Model Registry

Added:

- [frontend/src/lib/modelRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelRegistry.ts)
- [frontend/src/components/ModelRegistryWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/ModelRegistryWorkbench.tsx)

Registry now tracks:

- base model
- future SFT slot
- future reward-model slot
- future preference-tuned slot
- future experiment-checkpoint slot

For each slot:

- checkpoint path
- tokenizer path
- config path
- step
- stage
- eval status
- server compatibility
- notes
- trace counts

Current available model:

- `small_frontier_dense/base_pretrain/checkpoint_latest`

## Eval Suite System

Added:

- [artifacts/eval_suites/suite_definitions.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/eval_suites/suite_definitions.json)
- [frontend/src/lib/evalSuites.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/evalSuites.ts)

Defined categories:

- basic language coherence
- next-token factual completion
- instruction following
- scientific explanation
- code / repo understanding
- physics reasoning
- systems / AI infrastructure prompts
- Ronnie's Lab prompts

The cockpit now renders suite metadata rather than only raw ad hoc prompts.

## Diagnostics

Added:

- [frontend/src/lib/evalDiagnostics.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/evalDiagnostics.ts)

Diagnostics now summarize:

- confidence
- entropy
- top-1 margin
- output length
- token diversity
- failure rows

These are currently trace-level summaries derived from saved eval outputs, not full token-by-token generation-time curves.

## 3D State Space / Topology Lab

Added:

- [artifacts/model_geometry/sample_geometry.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/model_geometry/sample_geometry.json)
- [frontend/src/lib/modelGeometry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/modelGeometry.ts)
- [frontend/src/components/GeometryLab.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/GeometryLab.tsx)

This is explicitly exploratory.

Current scaffold supports:

- prompt selector
- layer display
- color-by selector
- projected token geometry points
- prompt vs prediction vs generation clusters

This is a lightweight projected artifact, not a claim of validated topology analysis.

## Training Observatory

Updated:

- [frontend/src/app/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/page.tsx)

Enhancements:

- tokens/sec metric tile
- memory metric tile
- throughput chart
- learning-rate chart
- simple instability alert for train/val gap
- existing synced-log and metrics import guidance retained

The observatory is still only as complete as the copied `hpc_sync/` artifacts available locally.

## Frontend Changes

Main page now includes new sections for:

- Server Intelligence
- Slurm Job Abstraction
- Model Registry
- Post-Training Eval Suites
- Advanced Model Diagnostics
- 3D Model Geometry Lab

The existing live model workbench remains intact and continues to use the persistent GPU server as primary runtime.

## Tests

Added Python coverage for:

- server intelligence parsing
- Slurm template rendering
- model registry scaffolding
- eval suite definition schema
- geometry artifact schema

New/updated Python files:

- [mlworkshop_intel/server_intelligence.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/server_intelligence.py)
- [mlworkshop_intel/slurm_templates.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/slurm_templates.py)
- [mlworkshop_intel/model_registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/model_registry.py)
- [tests/test_lab_suite_assets.py](/home/b/bl/bluetopazzz/mlworkshop/tests/test_lab_suite_assets.py)

Verification run:

- `pytest -q`
  - `23 passed`
- `npm run lint`
  - passed
- `npm run build`
  - passed

## Runtime Verification

Still verified live:

- persistent model server job `32753`
- live generation
- live next-token
- live cloze suite
- live sentence suite
- live trace saving

Live wrapper traces now exist for:

- [artifacts/eval_runs/cloze/2026-06-03T161126913196_0000-4a22857a-a5fa-4b3b-9bd9-c3f52585fd01.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/eval_runs/cloze/2026-06-03T161126913196_0000-4a22857a-a5fa-4b3b-9bd9-c3f52585fd01.json)
- [artifacts/eval_runs/sentence_suite/2026-06-03T161130183537_0000-70c6f2fa-9253-4418-8c95-7e9f23a16c07.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/eval_runs/sentence_suite/2026-06-03T161130183537_0000-70c6f2fa-9253-4418-8c95-7e9f23a16c07.json)

## Browser Verification

Browser-through-tunnel verification was requested, but this terminal session does not provide a browser automation tool.

What was verified instead:

- production build
- local route compilation
- live runtime outputs
- saved traces
- runtime state files
- server-side module outputs

I could not truthfully provide screenshot-level or click-level browser evidence from this environment.

## Limitations

- No browser automation tool was available in-session.
- The server intelligence panel depends on shell command availability and degrades gracefully when commands are unavailable.
- The Slurm abstraction is safe-template based; it is not a general arbitrary-job authoring surface.
- The model registry currently has one real imported model and several reserved future slots.
- Diagnostics are trace-level summaries, not full hidden-state or per-step logprob observability yet.
- The geometry lab is exploratory and sample-artifact based.
- Training observatory still depends on copied `hpc_sync/` metrics and logs.

## Next Push

- add real browser/tunnel verification once an automation surface exists
- add streaming generation and comparison mode
- add richer diagnostics artifacts with per-step entropy/logprob trajectories
- add true model switching in the live server path
- add hidden-state extraction jobs and real geometry artifacts
- add controlled post-training orchestration beyond placeholders
