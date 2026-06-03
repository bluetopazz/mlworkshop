# ML Workshop Base Model Unification Architecture Review

## 1. Executive Summary

ML Workshop now has two major assets that need to be unified:

1. The existing ML Workshop research cockpit and transformer/scientific-ML codebase.
2. The newly imported dense base-pretrain checkpoint from `bluetopazz/mlworkshop-base-model`.

The checkpoint is not merely a downloaded artifact. It is a completed base-pretrain state for the `transformer_systems` stream:

- Path: `artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`
- Size: `1,456,210,794` bytes
- SHA256: `332c834278b1e0c0e2452bb54ef7c87b5c9f37aea3f166635eaa30e6e58b4041`
- Step: `499999`
- Stage: `base_pretrain`
- Run name: `small_frontier_dense`
- Architecture: dense decoder-only transformer, 32k vocab, 18 layers, 768 hidden size, RoPE, RMSNorm, SwiGLU, GQA, QK norm, tied embeddings

The immediate architectural goal should be to make this checkpoint a first-class **local model artifact** inside ML Workshop without turning the cockpit into an unsafe execution surface.

The right unification model is:

```text
manual HPC training artifact
    -> local artifact registry
    -> checkpoint manifest / integrity layer
    -> model loader + evaluation harness
    -> evaluation reports
    -> frontend model card / readiness / eval results
    -> Ayuba project intelligence context
```

The wrong model would be:

```text
checkpoint file appears
    -> frontend pretends model is live
    -> arbitrary generation endpoint
    -> uncontrolled prompt playground
    -> no provenance, no eval manifest, no safety boundary
```

## 2. Current State

### Repository Identity

`mlworkshop` is a research workshop for:

- transformer systems
- turbulence forecasting
- MHD / hybrid PINN-style modeling
- bounded scientific model-family routing

The unifying thesis is structure-aware machine learning: named physics fields, explicit transformer phases, scientific diagnostics, and controlled research workflows.

### Current Cockpit

The Next.js cockpit currently focuses on:

- manual HPC sync snapshots
- Slurm log reader
- training metric observatory
- post-run readiness checklist
- four-stream research map
- Physics-AI / PINN / scientific-agent panels

This cockpit was intentionally built before checkpoint ingestion. It still says:

- no checkpoint downloads
- checkpoint contents are not ingested
- post-run evaluation should wait for checkpoint integrity

Those statements were correct before the local base checkpoint existed. They now need to evolve into:

- no remote checkpoint download from the app
- no remote job control
- checkpoint imported manually
- checkpoint visible through local artifact registry
- checkpoint loading/evaluation is explicit and bounded

## 3. Imported Base Model Facts

The checkpoint was inspected with `torch.load(..., map_location="cpu")`.

Top-level checkpoint keys:

- `model_cfg`
- `model_state_dict`
- `optimizer_state_dict`
- `rng_state`
- `saved_at_unix`
- `stage_cfg`
- `step`
- `train_cfg`

### Model Config

```json
{
  "vocab_size": 32000,
  "max_seq_len": 2048,
  "d_model": 768,
  "n_heads": 12,
  "n_kv_heads": 4,
  "n_layers": 18,
  "mlp_ratio": 3.5,
  "dropout": 0.0,
  "attn_dropout": 0.0,
  "resid_dropout": 0.0,
  "rms_norm_eps": 1e-5,
  "rope_base": 10000.0,
  "tie_embeddings": true,
  "qk_norm": true,
  "sliding_window": null,
  "moe_num_experts": 0,
  "moe_top_k": 2,
  "moe_every_n_layers": 0,
  "moe_aux_loss_coef": 0.01,
  "init_std": 0.02
}
```

### Training Config

```json
{
  "seed": 42,
  "weight_decay": 0.1,
  "grad_clip": 1.0,
  "beta1": 0.9,
  "beta2": 0.95,
  "use_bf16": true,
  "activation_checkpointing": true,
  "log_interval": 10,
  "eval_batches": 20,
  "run_name": "small_frontier_dense",
  "stage_name": "base_pretrain"
}
```

### Stage Config

```json
{
  "name": "base_pretrain",
  "stage_type": "pretrain",
  "max_steps": 500000,
  "learning_rate": 0.0003,
  "min_lr_scale": 0.1,
  "warmup_steps": 4000,
  "grad_accum_steps": 8,
  "micro_batch_size": 2,
  "seq_len": 2048,
  "eval_interval": 500,
  "save_interval": 1000,
  "notes": "Broad pretraining with repo-local structure kept in the mixture. Long-run base pretraining."
}
```

### Important Path Issue

The checkpoint embeds HPC-local token paths:

```text
/home/b/bl/bluetopazzz/mlworkshop/artifacts_transformer/phase_tokens/base_train_tokens.npy
/home/b/bl/bluetopazzz/mlworkshop/artifacts_transformer/phase_tokens/base_val_tokens.npy
```

Those paths are not valid on the local machine. This is fine for checkpoint evaluation if we only load model weights, but it matters for resume, exact validation replay, and provenance.

## 4. Existing Architecture Surfaces

### Transformer Runtime

Relevant modules:

- `transformer_lab/modeling.py`
- `transformer_lab/training.py`
- `transformer_lab/fsdp_worker.py`
- `transformer_lab/tokenization.py`
- `transformer_lab/evals.py`
- `transformer_lab/posttrain.py`

The transformer code is already modular enough to support checkpoint loading and eval. The model class has:

- cache-aware generation
- RoPE
- GQA
- QK norm
- tied embeddings
- diagnostic capture

The FSDP worker already knows how to:

- save full model state dict
- save optimizer state
- save RNG state
- resume from `checkpoint_latest.pt`

### Cockpit Intelligence Layer

Relevant modules:

- `mlworkshop_intel/hpc_sync.py`
- `mlworkshop_intel/research_streams.py`
- `frontend/src/lib/hpcSync.ts`
- `frontend/src/lib/researchStreams.ts`
- `frontend/src/app/page.tsx`

The intelligence layer currently understands:

- Slurm logs
- `metrics.jsonl`
- notebook metadata
- stream registry

It does **not** yet understand:

- checkpoint manifests
- tokenizer manifests
- model cards
- evaluation reports
- local generation/eval status
- checkpoint integrity
- compatibility between checkpoint config and local code

## 5. Main Architectural Gap

The base model is currently physically present but semantically invisible.

The file exists here:

```text
artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt
```

But the cockpit and intelligence registry still think the transformer stream is only:

- remote training observability
- manual logs/metrics
- post-run readiness

The project needs a new layer:

```text
Model Artifact Intelligence
```

This layer should answer:

- What checkpoints exist locally?
- Are they real binary checkpoints or Git LFS pointers?
- What SHA/size do they have?
- What model config do they encode?
- What stage/run do they belong to?
- Is the tokenizer available?
- Is the checkpoint compatible with local `ResearchTransformer`?
- Is it eval-ready?
- Has it been evaluated?
- What eval report belongs to it?
- What is allowed and forbidden with this checkpoint?

## 6. Proposed Unified Architecture

### Layer 1: Artifact Registry

Create a registry module:

```text
mlworkshop_intel/model_artifacts.py
```

Core schemas:

```python
ModelArtifact
CheckpointSummary
TokenizerSummary
EvalReadiness
ModelCompatibilityReport
```

The artifact registry should scan:

```text
artifacts_transformer/
  small_frontier_dense/
    base_pretrain/
      checkpoint_latest.pt
      model_metadata.json
```

It should produce a lightweight JSON summary without loading every tensor unless requested.

Required checks:

- file exists
- file size
- SHA256
- whether file is an LFS pointer
- checkpoint keys
- step
- model config
- train config
- stage config
- optimizer state present
- RNG state present
- local code compatibility
- tokenizer availability
- eval readiness

### Layer 2: Checkpoint Integrity CLI

Add a script:

```text
scripts/summarize_model_artifacts.py
```

Example:

```bash
python scripts/summarize_model_artifacts.py \
  --artifact-root artifacts_transformer \
  --write artifacts_transformer/imports/model_artifacts_summary.json
```

The CLI should be read-only by default.

### Layer 3: Local Model Loader

Create:

```text
transformer_lab/checkpoints.py
```

Responsibilities:

- load checkpoint metadata
- instantiate `ResearchTransformer(ModelConfig(**model_cfg))`
- load `model_state_dict`
- optionally ignore optimizer state for eval
- validate missing/unexpected keys
- return a structured compatibility report

Do **not** put ad hoc checkpoint loading into the frontend.

### Layer 4: Evaluation Harness

Create:

```text
transformer_lab/evaluation_runner.py
```

First safe eval slices:

- checkpoint integrity
- tokenizer compatibility
- fixed prompt smoke test
- repo-science prompt suite
- systems LM prompt suite
- instruction/reasoning prompt suite
- perplexity on local validation tokens only if tokenizer/tokens are available

Output:

```text
artifacts_transformer/evals/
  small_frontier_dense/
    base_pretrain/
      eval_report.json
      generations.jsonl
      eval_summary.md
```

### Layer 5: Frontend Model Card

Add a cockpit section:

```text
Base Model Registry
```

Show:

- checkpoint present
- file size
- SHA
- training step
- model architecture
- stage
- artifact timestamp
- eval readiness
- tokenizer status
- latest eval report
- safety notes

This should replace the old blanket “No checkpoint downloads” language with the more accurate:

```text
Manual checkpoint import. No remote job control. No arbitrary serving.
```

### Layer 6: Ayuba Context

Once artifact summaries and eval reports exist, Ayuba should ingest only:

- checkpoint metadata
- eval summary
- readiness status
- warnings
- provenance

Ayuba should not ingest:

- checkpoint tensors
- generated bulk outputs
- private token data
- remote HPC paths except as provenance strings

## 7. What Should Not Happen Yet

Do not immediately build:

- a public chat interface
- arbitrary user prompting endpoint
- auto fine-tuning
- remote Slurm control
- checkpoint upload/download from the frontend
- automatic deletion/replacement of checkpoints
- model-serving daemon that starts without explicit user action

The base model should first be made inspectable, then evaluated, then optionally served locally in a controlled eval-only mode.

## 8. Unification With Physics-AI Streams

The base model should not replace the Physics-AI surfaces. It should become the transformer stream’s first mature artifact.

The four-stream architecture should become:

```text
Transformer Systems
  local base checkpoint
  eval harness
  post-training scaffold
  diagnostic model card

Turbulence Forecasting
  notebook metadata
  future model/eval artifacts

MHD / Hybrid PINN
  notebook metadata
  future model/eval artifacts

Scientific Modeling Agent
  routing prototype
  future benchmark artifacts
```

This suggests a general pattern:

```text
ResearchStream
  -> Source metadata
  -> Artifact registry
  -> Eval registry
  -> Model card
  -> Next actions
```

Transformer Systems should be the first stream to graduate into this fuller lifecycle because it now has a real trained checkpoint.

## 9. Required Data Contracts

### Model Artifact Summary

```json
{
  "generated_at": "...",
  "artifact_root": "artifacts_transformer",
  "artifacts": [
    {
      "id": "small_frontier_dense/base_pretrain/checkpoint_latest",
      "stream_id": "transformer_systems",
      "run_name": "small_frontier_dense",
      "stage": "base_pretrain",
      "path": "artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt",
      "exists": true,
      "size_bytes": 1456210794,
      "sha256": "332c834278b1e0c0e2452bb54ef7c87b5c9f37aea3f166635eaa30e6e58b4041",
      "is_lfs_pointer": false,
      "checkpoint_keys": ["model_cfg", "model_state_dict", "optimizer_state_dict", "rng_state", "saved_at_unix", "stage_cfg", "step", "train_cfg"],
      "step": 499999,
      "model_cfg": {},
      "train_cfg": {},
      "stage_cfg": {},
      "optimizer_state_present": true,
      "rng_state_present": true,
      "tokenizer_status": "missing|present|unknown",
      "eval_status": "not_run|ready|blocked|completed",
      "warnings": []
    }
  ],
  "safety": {
    "remote_job_control_disabled": true,
    "frontend_checkpoint_upload_disabled": true,
    "arbitrary_serving_disabled": true
  }
}
```

### Eval Report

```json
{
  "checkpoint_id": "small_frontier_dense/base_pretrain/checkpoint_latest",
  "generated_at": "...",
  "status": "completed|partial|failed",
  "slices": [
    {
      "id": "systems_lm",
      "prompt_count": 4,
      "score": null,
      "notes": [],
      "warnings": []
    }
  ],
  "generations_path": "artifacts_transformer/evals/small_frontier_dense/base_pretrain/generations.jsonl",
  "summary": {}
}
```

## 10. Risk Review

### Disk Risk

The local machine is space-constrained. After deleting the temporary import clone, available disk recovered to about `29Gi`. The checkpoint itself is still 1.4GB.

Any eval runner should avoid writing huge generation dumps, full hidden-state dumps, or duplicated checkpoints.

### Tokenizer Risk

The checkpoint has `vocab_size=32000`, but no tokenizer artifact is currently visible under `artifacts_transformer/`.

Before meaningful generation, we need the exact SentencePiece `.model` used for training. Without it:

- model loading can work
- generation cannot be decoded properly
- eval prompt encoding is blocked
- perplexity on raw text is blocked

### HPC Path Risk

The checkpoint embeds remote token paths. This is acceptable metadata, but local resume/eval must not assume those paths exist.

### Safety Risk

The frontend should not become an uncontrolled chat surface. Evaluation should remain explicit, local, bounded, and documented.

## 11. Recommended Next Implementation Push

### Phase 1: Artifact Registry

Implement:

- `mlworkshop_intel/model_artifacts.py`
- `scripts/summarize_model_artifacts.py`
- tests for pointer detection, SHA, checkpoint summary, missing tokenizer
- JSON artifact summary under `artifacts_transformer/imports/model_artifacts_summary.json`

### Phase 2: Frontend Model Card

Implement:

- `frontend/src/lib/modelArtifacts.ts`
- Base Model Registry panel
- Checkpoint integrity panel
- Eval readiness panel
- Update safety language from “No checkpoint downloads” to “Manual checkpoint import / no remote job control”

### Phase 3: Checkpoint Loader

Implement:

- `transformer_lab/checkpoints.py`
- CPU metadata loader
- model instantiation
- state-dict compatibility check
- no generation yet

### Phase 4: Tokenizer Recovery

Find/import:

- SentencePiece `.model`
- `.vocab`
- token manifest if available

If missing, recover from HPC or GitHub artifact repo. This is the main blocker to real qualitative eval.

### Phase 5: Eval Harness

Implement:

- integrity eval
- fixed prompt eval once tokenizer exists
- repo-science eval
- systems LM eval
- generation capture with capped output sizes

### Phase 6: Ayuba Integration

Feed only summaries:

- model artifact summary
- eval report
- readiness status
- warnings
- next actions

## 12. Bottom Line

The base checkpoint and ML Workshop should be unified through an artifact/evaluation architecture, not through a premature model-serving UI.

The next best move is:

```text
make the base checkpoint visible, verified, summarized, and eval-ready
```

Then:

```text
recover tokenizer artifacts
run bounded evals
surface results in the cockpit
feed summaries into Ayuba
```

This keeps ML Workshop honest: it becomes a real research intelligence cockpit around a trained model, while preserving the current safety boundary that the app does not control remote jobs or perform uncontrolled autonomy.
