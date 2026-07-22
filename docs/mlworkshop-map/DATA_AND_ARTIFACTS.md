# Data and Artifact Map

## Storage overview

The repository's disk footprint is dominated by experimental data, tokenized corpora, and checkpoints rather than source. Approximate snapshot observations (excluding Git internals) are:

| Path | Approximate size | Role |
| --- | ---: | --- |
| `artifacts_transformer/` | 126 GiB | Corpora, phase token arrays, manifests, dense model and post-training outputs. |
| `artifacts_state_space_slm_300m/` | 40 GiB | State-space SLM checkpoints, bundles, diagnostics, evals, graph state, logs. |
| `artifacts/` | 85 MiB | Shared runtime, eval, Physics-AI, state-space registry, notes, and planning evidence. |
| `frontend/` | 882 MiB | Mostly installed dependencies and build cache; source is a small fraction. |
| `physics_ai/`, `transformer_lab/`, `state_space_slm_lab/`, `mlworkshop_intel/` | under 1 MiB each | Reusable source. |

The snapshot includes individual corpus text files above 100 GiB, token arrays above 70 GiB, and many 2–4 GiB checkpoint files. Avoid recursive copying, hashing, or loading of these trees in routine inventory commands.

## Shared `artifacts/` tree

```text
artifacts/
├── eval_runs/             transformer results, smoke snapshot, typed traces
├── eval_suites/           suite definitions
├── model_geometry/        model geometry projections
├── model_registry/        model lineage/registry artifacts
├── physics_ai/
│   ├── cache/             canonical named-field samples
│   ├── comparisons/       latest and ID-addressed comparisons
│   ├── mhd/<run-id>/      complete MHD run bundles
│   ├── turbulence/<run-id>/ complete turbulence run bundles
│   ├── model_graphs/      architecture graphs
│   ├── model_states/      activation/latent/correction/constraint summaries
│   └── browser_evidence/  screenshots and DOM evidence
├── planning_evals/        planning episode examples/results
├── research_notes/        structured notes store
├── runtime/               service states and session registry
└── state_space/           registry, SSPM decomposition, ledger index
```

## Physics run contract

A complete run directory may contain:

- `manifest.json`: run identity, dataset, experiment, mode, source truth, status, contract version, provenance, and capability flags.
- `report.json`: evaluation and diagnostic summary.
- `metrics.json` and `timeseries_metrics.json`: scalar and rollout measurements.
- `diagnostics.json`: scientific checks such as divergence/conservation/spectrum proxies.
- `comparison_bundle.json`: normalized references used by the frontend.
- `visualizations.json`: index of visualization payloads.
- `field_bundle/<field>/<step>.json`: field-specific slice/summary payloads.
- `volume_bundle/<field>.json` and `volumes/`: volume sampling and slice data.
- `aligned_predictions/*.npy`: ground truth, classical/hybrid predictions, errors, and relative improvement where genuinely available.
- `research_observatory/`: tensors, activations, latent geometry, topology, rollouts, slices, diagnostics, and a verdict.

Capability flags matter. Published baseline imports generally have metric curves but no aligned model tensors; notebook/module-backed runs can still be incomplete. Consumers must check manifests and file existence.

## Transformer artifact tree

`artifacts_transformer/` separates corpus, tokenizer, token phases, launch metadata, and model/post-training runs. Important classes:

- `corpus/`: imported and phase-specific text. These are the largest files.
- `tokenizer/`: SentencePiece model/vocab and metadata.
- `phase_tokens/`: train/validation NumPy arrays for base/adaptation stages.
- `manifests/` and `launch/`: reproducibility and job metadata.
- `small_frontier_dense*`: checkpoints and evaluation/training state for base and SFT variants.
- `posttrain/`: post-training datasets/results.

The live model registry normally points at a `checkpoint_latest` path plus exact tokenizer metadata. Moving one without updating the other creates a blocked runtime.

## State-space SLM artifact tree

`artifacts_state_space_slm_300m/` contains:

- `checkpoints/<run>/<stage>/`: periodic and latest PyTorch checkpoints.
- `bundles/`: portable model/tokenizer/config references.
- `diagnostics/`: training and system measurements.
- `evals/` and `statebench/`: behavioral results.
- `graph_state/`: graph memory snapshots.
- `logs/`: worker output and metrics.
- `reports/`: run summaries.
- `slurm/`: rendered/submitted job metadata.

Debug runs intentionally duplicate large checkpoints to compare isolated configurations. Retention should be managed explicitly rather than by broad cleanup.

## Other experimental stores

- `sspm_adversarial_competition_artifacts/`: SSPM, pandas, and PyTorch adversarial comparisons.
- `sspm_adversarial_stabilized_artifacts/`: stricter stabilized repeats.
- `sspm_alpha_work_trace_artifacts/`: operation/work trace results by scale.
- `sspm_app_architecture_artifacts/`: HTML/JSON application architecture dashboards.
- `sspm_caveat_exploit_artifacts/`: fixed/variable degree and output-size caveat matrix.
- `sspm_multigpu_sharding_artifacts/`: multi-GPU sharding results.
- `sspm_full_system_diagnostic/`: plots and diagnostic report.
- `isos_farm_frames/`: rendered simulation frames.
- `hpc_sync/`: manually/imported log and metric snapshots; its README defines the import convention.

## Provenance rules

Each operational artifact should answer:

1. Which experiment/model/dataset produced it?
2. When and on which job/node was it produced?
3. Is it live state, a runtime-state file, an artifact manifest, or a fallback report?
4. Which metric family and schema/contract version does it use?
5. Which raw files or checkpoints support it?
6. Does it contain real aligned predictions, derived summaries, or published references?

The ledger indexes this evidence but does not make all evidence equivalent. Reports are deliberately marked non-operational.

## Source-control and handling guidance

- Do not treat size as authority: a large checkpoint is not usable without its config/tokenizer/provenance.
- Avoid committing caches (`__pycache__`, `.pytest_cache`, `.next`) and installed dependencies.
- Use Git LFS or an external artifact store for large checkpoints/corpora when remote constraints require it; the model-artifact resolver explicitly detects pointer files.
- Never load multi-gigabyte arrays just to list metadata; use filesystem stat, manifests, mmap-capable readers, or bounded slice utilities.
- Do not delete checkpoints, corpora, or generated evidence as part of documentation or routine test cleanup.
- Keep latest aliases and immutable step/run IDs together so operators have convenience plus reproducibility.
