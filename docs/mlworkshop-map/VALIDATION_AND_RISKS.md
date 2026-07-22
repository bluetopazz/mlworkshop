# Validation, Gaps, and Risks

## Automated test map

The Python suite contains 49 named tests across 10 modules in this snapshot:

| Test module | Covered contract |
| --- | --- |
| `test_eval_snapshot.py` | Smoke readiness and latest-snapshot persistence. |
| `test_model_eval.py` | Blocked-runtime behavior, result structure, save/load, sentence heuristics. |
| `test_model_artifacts.py` | Checkpoint/tokenizer discovery and LFS-pointer detection. |
| `test_hpc_sessions.py` | Runtime state, session persistence, staleness, worker reachability. |
| `test_hpc_sync.py` | Log/metric parsing and imported run health. |
| `test_lab_suite_assets.py` | Scheduler parsers, template rendering, registries, suite/geometry schemas. |
| `test_physics_runtime.py` | Dataset schemas, canonical samples, run bundles, audits, launch contracts, architecture/model-state/observatory exports. |
| `test_platform_evolution_assets.py` | Lineage, notes, and placeholder assets. |
| `test_research_streams.py` | Notebook metadata and stream registry behavior. |
| `test_state_space.py` | Truth precedence, contradictions, planning, registry, and ledger. |

Run from the repository root:

```bash
pytest -q
```

Frontend checks run from `frontend/`:

```bash
npm run lint
npm run build
```

The build is the stronger integration check because it validates route/component boundaries and server/client constraints. Live Slurm, CUDA, and persistent-service behavior require environment-specific smoke tests in addition to local tests.

## What is strongly covered

- Artifact and registry schema presence.
- Honest blocked behavior when checkpoint/tokenizer/runtime evidence is absent.
- Parser behavior for malformed/partial logs and metrics.
- State-source precedence and stale-session detection.
- Physics artifact contract generation and existence of observability bundles.
- Registered Slurm template resolution.

## What is only partially covered

- Numerical equivalence between PyTorch and NumPy physics inference across all checkpoints.
- Scientific validity of physics losses and long-horizon conclusions.
- Large-scale FSDP and Triton correctness/performance across GPU types.
- End-to-end frontend mutations against a real Slurm controller.
- Persistent service concurrency, cancellation, recovery, and security boundaries.
- Notebook reproducibility from a clean environment.
- Compatibility/retention behavior for historical artifact schema versions.
- Multi-gigabyte checkpoint and corpus portability.

## Risk register

### 1. Working tree and artifact volume

The repository can exceed 165 GiB and includes huge files. Broad Git, hashing, backup, search, and CI operations may be slow or fail due to remote limits. Scope commands to source and manifest files. Avoid `git add -A` when generated trees or unrelated work are present.

### 2. Source versus snapshot ambiguity

Notebooks, package modules, reports, and generated artifacts can describe different moments. Resolve executable truth from imported package code and registries; resolve run truth from manifests and live sources; use reports as historical context.

### 3. Runtime-state staleness

JSON state files survive crashes and job completion. A `running` string is not proof of liveness. Reconcile with Slurm and service health, record timestamps/job IDs, and expose disagreement.

### 4. Checkpoint/tokenizer mismatch

Language-model weights without the exact tokenizer can produce invalid or unavailable inference. The resolver blocks missing tokenizer state, but manual path overrides can still point at incompatible artifacts. Validate vocab size and special tokens.

### 5. Metric-family confusion

Physics notebook metrics and published The Well VRMSE anchors are not interchangeable. Preserve `metric_family`, direct-comparison capability, and provenance labels in every table and verdict.

### 6. Generated files in code paths

The snapshot includes bytecode, dependencies, frontend build cache, browser evidence, and backup source. These can pollute inventories and reviews. Search/build tooling should exclude them; cleanup must be explicit because artifacts may be valuable evidence.

### 7. Bounded execution boundary

The web layer can initiate HPC work. It must stay limited to registered experiment IDs, templates, validated resource presets, and known payload schemas. Do not expose arbitrary command or path execution.

### 8. Environment coupling

Slurm partitions, node names, CUDA visibility, environment names, local ports, and filesystem locations are cluster-specific. Default values are useful locally but must not be interpreted as portable deployment configuration.

## Change checklist

When adding a new experiment or model:

1. Add/extend the domain schema and implementation.
2. Add the experiment to the Python registry, including allowed launch modes and artifact contract.
3. Add a concrete Slurm template if the job is cluster-backed.
4. Add runtime/worker handling through a bounded action.
5. Add artifact manifest fields and source-truth labels.
6. Add frontend projection and UI only after the backend contract exists.
7. Add tests for missing, partial, stale, and successful states.
8. Regenerate registry/architecture artifacts when applicable.
9. Run Python tests plus frontend lint/build.
10. Update this map when ownership or a public interface changes.

## Documentation snapshot caveat

This map was built from the current working snapshot, which contains substantial pre-existing staged changes. File counts, artifact sizes, live state, experiment results, and exact registry contents are therefore observations rather than stable promises. The architectural ownership and interface contracts should remain useful; regenerate quantitative inventories after major runs or repository cleanup.
