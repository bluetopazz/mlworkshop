# ML Workshop HPC Handoff — Local Model Eval Worksuite

## Branch

`feature/model-eval-worksuite-local`

## Commit Hash

`ab0d2a8170454a10cedb83937bea59c1a429674e`

## Local Implementation Summary

This branch packages the local ML Workshop model-evaluation/frontend work. It is intended to preserve the local intelligence-engineering worksuite while keeping large model artifacts and runtime outputs out of Git.

Implemented locally:

- Base model artifact registry and inspection layer.
- Local checkpoint metadata scanner.
- Bounded checkpoint smoke-test script.
- Next.js API routes for model artifact status and smoke testing.
- Model Evaluation Worksuite frontend.
- Model control panel with inference settings.
- Free generation lab UI.
- Next-token inspector UI.
- Cloze / final-word completion test UI.
- Coherent sentence test suite UI.
- Token probability visualization components.
- Eval result dashboard UI.
- Python evaluation service contracts for generation, next-token inspection, cloze tests, sentence suites, and result persistence.
- Local JSONL eval result store support.
- Tests for model artifact discovery and model eval unavailable/result-store behavior.
- Reports documenting the base-model integration and model-evaluation worksuite.

## Tokenizer Status

The exact SentencePiece tokenizer artifact is missing locally.

Because of that, prompt generation, decoded next-token inspection, cloze scoring, and sentence continuation tests intentionally return structured `unavailable` states. The local code does not fake tokenizer integration and does not fabricate model outputs.

## Model Checkpoint Status

The base checkpoint exists locally at:

`artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`

Observed local checkpoint facts:

- Step: `499999`
- Size: about `1.4 GB`
- SHA256 observed locally: `332c834278b1e0c0e2452bb54ef7c87b5c9f37aea3f166635eaa30e6e58b4041`
- Strict state-dict load: passed in local smoke test.
- Random-token forward pass: passed in local smoke test.

The checkpoint is intentionally excluded from this Git branch.

## Files Intentionally Excluded

Do not expect this branch to contain:

- model checkpoint files
- tokenizer binaries
- `artifacts_transformer/`
- `artifacts/eval_runs/`
- logs
- cache folders
- generated data
- HPC runtime artifacts
- copied Slurm outputs
- large local training artifacts

The `.gitignore` update keeps `artifacts/eval_runs/` out of Git.

## HPC Agent Boundary

This branch was prepared by the local coding agent only.

The local agent does not have HPC access and did not attempt HPC access. A separate HPC agent should handle cluster-side reconciliation.

## Manual Reconciliation Warning

The HPC agent should reconcile this branch manually.

Do not blindly merge over HPC-side state. In particular, verify:

- exact tokenizer artifact location
- checkpoint compatibility
- any branch divergence in transformer model code
- artifact path conventions
- eval output paths
- whether the HPC environment should provide a persistent inference service instead of CLI-backed evaluation

The intended merge direction is careful integration, not overwrite.
