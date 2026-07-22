# ML Workshop State-Native Execution Report

Date: June 12, 2026

## 1. Summary

This push moved ML Workshop toward a state-native control layer rather than another UI pass. The implemented work centered on ontology, truth precedence, session-domain isolation, typed ledger indexing, registry scaffolding, planning-episode extraction, and an SSPM substrate.

The highest-value runtime fix is complete:

- `/transformer` no longer projects physics runtime sessions as transformer provenance.

The highest-value normalization scaffolds are now present:

- canonical state-space package under [mlworkshop_intel/state_space/](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space)
- generated registry artifact at [artifacts/state_space/registry.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/state_space/registry.json)
- typed ledger index at [artifacts/state_space/ledger_index.jsonl](/home/b/bl/bluetopazzz/mlworkshop/artifacts/state_space/ledger_index.jsonl)
- sample planning episode at [artifacts/planning_evals/planning-sample-episode.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/planning_evals/planning-sample-episode.json)
- SSPM decomposition artifact at [artifacts/state_space/sspm_decomposition.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/state_space/sspm_decomposition.json)

## 2. Ontology Implemented

Added the state-native package:

- [mlworkshop_intel/state_space/__init__.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/__init__.py)
- [mlworkshop_intel/state_space/ontology.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/ontology.py)
- [mlworkshop_intel/state_space/schemas.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/schemas.py)
- [mlworkshop_intel/state_space/transitions.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/transitions.py)
- [mlworkshop_intel/state_space/reducers.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/reducers.py)
- [mlworkshop_intel/state_space/projections.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/projections.py)
- [mlworkshop_intel/state_space/tensorize.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/tensorize.py)

The package now defines the canonical vocabulary requested in the plan:

- `Run`
- `Session`
- `Experiment`
- `Artifact`
- `Trace`
- `Transition`
- `Projection`
- `Reducer`
- `PlanningEpisode`
- `Checkpoint`
- `Observation`
- `Job`
- `Service`
- `Model`
- `Comparison`

## 3. Truth Precedence Implemented

Implemented in [mlworkshop_intel/state_space/truth.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/truth.py):

- `TruthSource`
- `TruthAssessment`
- `choose_canonical()`
- `reconcile_truth()`
- `explain_truth_decision()`

Truth levels are ordered as requested:

1. `LIVE_RUNTIME`
2. `SLURM_ACTIVE`
3. `RUNTIME_STATE_FILE`
4. `ARTIFACT_MANIFEST`
5. `SNAPSHOT`
6. `NOTEBOOK_PROVENANCE`
7. `FALLBACK`
8. `UNKNOWN`

## 4. Session Contamination Fix

Updated:

- [frontend/src/lib/hpcSessions.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/hpcSessions.ts)
- [frontend/src/app/transformer/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/transformer/page.tsx)

What changed:

- `HpcSession` now carries source/provenance fields:
  - `sourceType`
  - `sourceLabel`
  - `confidence`
  - `freshness`
  - `contradictionFlags`
- added `projectSessionSummaryByDomain()`
- `/transformer` now consumes a transformer-scoped session summary instead of the global mixed summary

Live verification evidence:

- bounded route fetch for `/transformer` matched `Transformer Model Server`
- bounded route fetch did not surface `Physics Control Service`
- bounded route fetch did not surface `worker-physics-runtime`

## 5. Server Intelligence Reducer Changes

Refactored [frontend/src/lib/serverIntelligence.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/serverIntelligence.ts) into three conceptual layers inside the same file:

1. raw probe collection
2. normalized runtime state
3. UI projection

Added:

- `RawServerProbes`
- `NormalizedRuntimeState`
- `collectRawProbes()`
- `normalizeRuntimeState()`

Behavior change:

- contradictions are no longer silently merged
- unreachable runtime with known compute node now emits explicit warnings instead of implying health

Live verification evidence:

- bounded `/hpc` fetch still includes `UNKNOWN`, `warning`, and `corruption`
- this is intentional truthfulness: contradiction is surfaced instead of hidden

## 6. Ledger Normalization

Added backend ledger substrate:

- [mlworkshop_intel/state_space/ledger.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/ledger.py)

Added frontend typed ledger reader:

- [frontend/src/lib/ledgerIndex.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/ledgerIndex.ts)

Updated:

- [frontend/src/app/ledger/page.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/ledger/page.tsx)
- [frontend/src/app/api/ledger/route.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/app/api/ledger/route.ts)
- [frontend/src/components/LedgerWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/LedgerWorkbench.tsx)

Result:

- `/ledger` now consumes typed ledger events from `artifacts/state_space/ledger_index.jsonl`
- root-level `*_REPORT.md` files are separated into archive/report treatment instead of default operational events
- live operational events and archived reports are rendered separately

Live verification evidence:

- bounded `/ledger` fetch matched `Operational ledger`
- bounded `/ledger` fetch matched `Reports / archive`
- bounded `/ledger` fetch matched `physics_run` and `eval_trace`

## 7. Registry Scaffold

Added backend registry generator:

- [mlworkshop_intel/state_space/registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/registry.py)
- [scripts/export_state_space_registry.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_state_space_registry.py)

Added frontend compatibility markers:

- [frontend/src/lib/experimentRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/experimentRegistry.ts)
- [frontend/src/lib/slurmJobs.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/slurmJobs.ts)
- [frontend/src/lib/stateSpaceRegistry.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/stateSpaceRegistry.ts)

Result:

- canonical registry artifact exists
- frontend server-side Slurm template enrichment can read the generated registry artifact
- experiment registry remains compatibility-safe for client imports while explicitly marking the Python-generated artifact as canonical

## 8. Planning Eval Extraction

Added:

- [mlworkshop_intel/state_space/planning.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/planning.py)

Implemented:

- `PlannerAction`
- `CriticStep`
- `RepairStep`
- `VerificationStep`
- `PlanningMetric`
- `PlanningStep`
- `PlanningEpisode`
- serialization helpers

Artifact produced:

- [artifacts/planning_evals/planning-sample-episode.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/planning_evals/planning-sample-episode.json)

This is a real schema/module extraction, not a notebook claim of empirical validity.

## 9. SSPM Substrate

The minimal SSPM substrate now exists in code, not just in review text.

Key files:

- [mlworkshop_intel/state_space/reducers.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/reducers.py)
- [mlworkshop_intel/state_space/transitions.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/transitions.py)
- [mlworkshop_intel/state_space/tensorize.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/tensorize.py)
- [mlworkshop_intel/state_space/registry.py](/home/b/bl/bluetopazzz/mlworkshop/mlworkshop_intel/state_space/registry.py)

Generated SSPM decomposition table:

- [artifacts/state_space/sspm_decomposition.json](/home/b/bl/bluetopazzz/mlworkshop/artifacts/state_space/sspm_decomposition.json)

Covered subsystems:

- `transformer_eval`
- `planning_eval`
- `hpc_orchestration`
- `physics_rollouts`
- `physics_comparisons`
- `ledger`
- `research_notes`
- `ui_projections`

## 10. Neural Microscope Spec

Created:

- [ML_WORKSHOP_NEURAL_MICROSCOPE_SPEC.md](/home/b/bl/bluetopazzz/mlworkshop/ML_WORKSHOP_NEURAL_MICROSCOPE_SPEC.md)

The spec defines four architecture-observability layers:

1. structural observability
2. dynamic observability
3. failure observability
4. geometric observability

It is tied directly to current implementation surfaces instead of being a generic aspirational note.

## 11. Additional State-Truth Cleanup

Updated [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts) to reduce stale placeholder failure summaries in user-facing dataset summaries and normalized manifests when richer observability artifacts already exist.

Visible result:

- `/physics-ai` summary cards now surface real failure signals like `Structure preservation weakness` and `Divergence instability` rather than defaulting to `Direct prediction slices unavailable`

Important limitation:

- the stale string still appears in some deeper serialized artifact payloads embedded in the route response
- the visible summary layer is corrected, but the comparison/report payload corpus is not fully normalized yet

## 12. Tests Run

Executed in `micromamba activate torch-gpu`:

- `pytest -q`
  - result: `49 passed, 6 warnings`
- `pytest -q tests/test_state_space.py`
  - result: `6 passed`
- `cd frontend && npm run lint`
  - result: passed
- `cd frontend && npm run build`
  - result: passed

Added regression coverage:

- [tests/test_state_space.py](/home/b/bl/bluetopazzz/mlworkshop/tests/test_state_space.py)

Covers:

- truth precedence
- planning episode roundtrip
- registry artifact generation
- ledger index/report separation

## 13. Live Verification

Runtime context:

- environment: `micromamba activate torch-gpu`
- frontend verified on `127.0.0.1:3000`
- port `3000` was already occupied by an existing `next-server` process, so verification was performed against that live process

Verified routes:

- `/`
- `/transformer`
- `/hpc`
- `/physics-ai`
- `/ledger`

Verification method:

- bounded-range HTTP fetches and partial-response content checks

Reason:

- full-page fetches for some routes were repeatedly killed on this host because of large streamed HTML/RSC payloads
- browser automation was not available in this execution pass

Observed route outcomes:

- `/transformer`
  - matched `Transformer Model Server`
  - did not surface `Physics Control Service` in the bounded verification path
- `/ledger`
  - matched `Operational ledger`
  - matched `Reports / archive`
  - matched typed event strings like `physics_run` and `eval_trace`
- `/hpc`
  - still exposes contradiction words like `UNKNOWN`, `warning`, and `corruption`
  - this is currently more truthful than the old silent merge behavior
- `/`
  - still exposes `offline`, `corruption`, and `warning`
  - homepage truth projection is improved only indirectly in this pass
- `/physics-ai`
  - visible summary cards show cleaned failure labels
  - deeper response payload still contains some stale placeholder strings

## 14. Remaining Risks

1. Homepage and HPC route truth presentation is more honest, but still not fully normalized around one explicit projection contract.
2. The typed ledger is a scaffold over generated JSONL, not yet a full append-only event database.
3. Frontend experiment registry is still compatibility-first because client imports prevent a direct `fs`-backed replacement in the current shape.
4. Physics placeholder failure strings still survive in some serialized comparison/report payloads.
5. Full browser automation and screenshot-based live proof were not available in this execution pass.

## 15. Next Implementation Push

1. Move homepage and HPC route status strips onto explicit truth-assessment objects instead of ad hoc label selection.
2. Finish payload-level physics comparison normalization so stale placeholder failure text is removed from embedded route data, not only visible summaries.
3. Add a server-only registry consumer for experiment definitions so the static TS registry can become a generated projection instead of a parallel source.
4. Introduce a real append-only ledger event writer instead of periodic index generation.
5. Add route-level assertions for:
   - transformer domain session isolation
   - ledger report/live-event separation
   - homepage contradiction explanations
   - physics summary placeholder suppression
