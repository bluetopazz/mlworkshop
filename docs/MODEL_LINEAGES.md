# Model lineages

ML Workshop preserves multiple language-model experiments. The two checkpoint
steps most visible in this repository belong to different architectures,
artifact trees, and training campaigns.

## Lineage map

| Field | `small_frontier_dense` | `state_space_slm_300m` |
| --- | --- | --- |
| Model class | `ResearchTransformer` | `StateSpaceSLM` |
| Architecture | Conventional decoder-only transformer with RMSNorm, RoPE, grouped-query attention, SwiGLU, and tied embeddings | Hybrid recurrent state-space and attention model with convolution/recurrent state plus graph-memory and MoE experiments |
| Public implementation | [`transformer_lab/modeling.py`](../transformer_lab/modeling.py) | [`state_space_slm_lab/model.py`](../state_space_slm_lab/model.py) |
| Training entry point | [`transformer_lab/fsdp_worker.py`](../transformer_lab/fsdp_worker.py) | [`state_space_slm_lab/fsdp_worker.py`](../state_space_slm_lab/fsdp_worker.py) |
| Artifact family | `artifacts_transformer/small_frontier_dense/base_pretrain/` | `artifacts_state_space_slm_300m/checkpoints/<run>/<stage>/` |
| Durable checkpoint | step 499999 | step 114000 |
| Public use | Checkpoint inspection, generation, next-token analysis, and the evaluation cockpit | Preserved historical rank-zero lineage and corrected continuation boundary |

The checkpoint numbers are not two descriptions of one run.

## Dense transformer: step 499999

The `small_frontier_dense` checkpoint is loaded as a
`ResearchTransformer`. Its recovered configuration records:

- 18 transformer layers;
- `d_model=768`;
- 12 attention heads and 4 key/value heads;
- a 32,000-token SentencePiece vocabulary;
- a 2,048-token context length;
- QK normalization, tied embeddings, and a 3.5 MLP ratio.

The public GPU reconciliation verified strict state-dict loading, tokenizer
compatibility, a forward pass, generation, next-token decoding, and eight
focused backend tests. See
[ML Workshop HPC Reconciliation Report](../ML_WORKSHOP_HPC_RECONCILIATION_REPORT.md).

## Hybrid state-space model: step 114000

The historical `state_space_slm_300m` campaign used a separate
`StateSpaceSLM` architecture. Its repeating block pattern included recurrent
state-space blocks, graph-enabled variants, attention blocks, and MoE
experiments.

The launcher started two ranks but did not wrap the model in DDP or FSDP and did
not synchronize gradients. Each rank therefore trained independently. Only
rank zero wrote the preserved checkpoint.

### Corrected token accounting

Checkpoint-effective work for the saved rank-zero model is:

```text
2 sequences per microbatch
x 2,048 tokens per sequence
x 8 gradient-accumulation microbatches
= 32,768 checkpoint-effective tokens per optimizer step

114,000 durable checkpoint steps
x 32,768 tokens per step
= 3,735,552,000 checkpoint-effective tokens
```

The historical metric multiplied by `world_size=2` and reported
`7,471,104,000` tokens. That doubled value describes aggregate processing
across two unsynchronized models; it is not the exposure of the saved rank-zero
checkpoint.

The metric log continued to step 114490, but no durable checkpoint preserved
those additional 490 steps. They are excluded from the checkpoint and from any
resume or portfolio claim.

## Interpretation boundary

The step-114000 checkpoint is coherent and resumable as a named rank-zero
lineage. It is not evidence of synchronized distributed training. Its
historical corpus is byte-verified, but upstream revision and overlap questions
remain unresolved, so this repository does not make held-out generalization
claims from that run.

The step-499999 dense model has its own artifact and evaluation history. Results,
metrics, or maturity statements must remain attached to their named lineage.
