# ML Workshop Base Model Frontend Integration Report

## What Changed

ML Workshop now treats the imported `small_frontier_dense/base_pretrain` checkpoint as a first-class local model artifact. The cockpit exposes a Base Model Registry panel that can inspect the checkpoint, show architecture/readiness metadata, and launch a bounded local smoke test from the frontend.

## Artifact Integrated

- Checkpoint: `artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`
- Metadata: `artifacts_transformer/small_frontier_dense/base_pretrain/model_metadata.json`
- Size: `1456210794` bytes
- SHA256: `332c834278b1e0c0e2452bb54ef7c87b5c9f37aea3f166635eaa30e6e58b4041`
- Step: `499999`
- Stage: `base_pretrain`
- Status: local binary checkpoint present; not an LFS pointer

## Architecture Metadata

The checkpoint contains:

- `model_cfg`
- `model_state_dict`
- `optimizer_state_dict`
- `rng_state`
- `saved_at_unix`
- `stage_cfg`
- `step`
- `train_cfg`

Model configuration:

- `d_model`: `768`
- `n_layers`: `18`
- `n_heads`: `12`
- `n_kv_heads`: `4`
- `vocab_size`: `32000`
- `max_seq_len`: `2048`
- `qk_norm`: `true`
- `tie_embeddings`: `true`

## Backend / API Layer

Added:

- `mlworkshop_intel/model_artifacts.py`
- `scripts/summarize_model_artifacts.py`
- `scripts/test_base_model_checkpoint.py`
- `frontend/src/app/api/model-artifacts/route.ts`
- `frontend/src/app/api/model-test/route.ts`

The Next.js API layer is the current ML Workshop backend surface. It reads local artifact summaries and can spawn the bounded Python smoke test. It does not expose arbitrary model serving or checkpoint upload.

## Frontend Changes

Added:

- `frontend/src/components/BaseModelConsole.tsx`
- `frontend/src/lib/modelArtifacts.ts`

Updated:

- `frontend/src/app/page.tsx`
- `frontend/src/app/globals.css`

The cockpit now includes a `Base Model` navigation target and a Base Model Registry panel with:

- artifact path, size, SHA, LFS pointer status
- checkpoint step
- architecture metrics
- tokenizer readiness
- optimizer/RNG state presence
- smoke-test controls and result display

## Smoke Test Result

Command:

```bash
/opt/anaconda3/bin/python scripts/test_base_model_checkpoint.py --repo-root . --seq-len 8 --batch-size 1 --write artifacts_transformer/evals/small_frontier_dense/base_pretrain/smoke_test_report.json
```

Result:

- status: `passed`
- strict state dict load: passed
- missing keys: `[]`
- unexpected keys: `[]`
- random-token forward pass: passed
- input shape: `[1, 8]`
- logits shape: `[1, 8, 32000]`
- text prompt eval: blocked

## Safety Boundaries

Still disabled:

- remote Slurm control
- SSH-based job inspection
- checkpoint upload from frontend
- arbitrary model serving
- text prompt evaluation without the exact tokenizer

The current frontend test is intentionally bounded: it loads the model locally, performs strict state-dict validation, and runs one tiny random-token forward pass.

## Current Limitation

The exact SentencePiece tokenizer artifact is not present locally. Because of that, real prompt-based evaluation, generation, and qualitative testing remain blocked. The system marks this clearly instead of pretending text testing is available.

## Verification Results

```bash
/opt/anaconda3/bin/python -m pytest -q
# 11 passed

npm run lint
# passed

npm run build
# passed
```

## Recommended Next Step

Recover and import the exact tokenizer used for the remote training run. Once present, add a qualitative evaluation harness with fixed prompts, deterministic generation settings, output capture, and report persistence.
