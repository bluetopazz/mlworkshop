# Engineering evidence index

This page is a short path from portfolio claims to inspectable code, tests, and
runtime records. Reports describe dated snapshots; package code and manifests
remain the implementation sources of truth.

## Model implementation and training

- [Decoder-only transformer implementation](../transformer_lab/modeling.py):
  RMSNorm, RoPE, grouped-query attention, SwiGLU, optional MoE, and tied
  embeddings.
- [Transformer training runtime](../transformer_lab/training.py) and
  [distributed worker](../transformer_lab/fsdp_worker.py): schedules, batching,
  evaluation, checkpointing, diagnostics, and FSDP entry points.
- [Hybrid state-space/attention implementation](../state_space_slm_lab/model.py):
  recurrent state, local attention, graph-memory adapters, and hybrid blocks.
- [Post-training objectives](../transformer_lab/posttrain.py): instruction,
  preference, and reward-example contracts.
- [Model lineage record](MODEL_LINEAGES.md): architecture-specific checkpoints,
  corrected token accounting, and interpretation boundaries.

## Evaluation and reliability

- [Model evaluation runtime](../mlworkshop_intel/model_eval.py): artifact
  loading, tokenizer compatibility, generation, next-token ranking, cloze and
  sentence probes, sampling controls, and trace persistence.
- [Artifact resolver](../mlworkshop_intel/model_artifacts.py): exact
  checkpoint/tokenizer paths, vocabulary and special-token checks, and LFS
  pointer detection.
- [Model evaluation tests](../tests/test_model_eval.py) and
  [artifact tests](../tests/test_model_artifacts.py): successful, missing,
  blocked, and persistence paths.
- [GPU reconciliation report](../ML_WORKSHOP_HPC_RECONCILIATION_REPORT.md):
  strict checkpoint load, tokenizer verification, real generation and
  next-token paths, eight focused backend tests, and Slurm GPU execution.
- [Validation and risk map](mlworkshop-map/VALIDATION_AND_RISKS.md): 49 named
  tests across 10 modules in the documented snapshot plus partial-coverage and
  environment-coupling boundaries.

## Cluster and service integration

- [Slurm job definitions](../scripts/): bounded evaluation, turbulence, MHD,
  worker, and service jobs.
- [Evaluation smoke job](../scripts/mlworkshop_eval_smoke.slurm): GPU/runtime
  compatibility verification.
- [FastAPI physics service](../scripts/serve_physics_ai.py): typed, bounded
  experiment and artifact interfaces.
- [Next.js console](../frontend/): model, evaluation, HPC, physics, and ledger
  observability surfaces.
- [Codebase map](mlworkshop-map/CODEBASE.md) and
  [interfaces map](mlworkshop-map/INTERFACES_AND_OPERATIONS.md): ownership and
  HTTP/runtime boundaries.

## Scientific-ML systems

- [Physics datasets](../physics_ai/datasets/), [models](../physics_ai/models/),
  [experiments](../physics_ai/experiments/), and [losses](../physics_ai/losses/)
  separate data contracts, trainable models, experiment execution, and physics
  penalties.
- Slurm-backed turbulence and MHD baseline/hybrid definitions live in
  [`scripts/`](../scripts/).
- Scientific validity, checkpoint portability, long-horizon conclusions, and
  multi-GPU/Triton performance remain bounded as documented in the validation
  map.

## Public boundary

The public umbrella preserves historical implementation and public-safe
evidence. New split implementation repositories remain private while source
licenses, data provenance, claims, and reproducibility are audited. Checkpoints,
datasets, credentials, and private operational controls are not published.
Historical Slurm files may retain cluster-specific user paths and node settings;
those values are disclosed as non-portable environment context, not reusable
credentials or deployment configuration.
