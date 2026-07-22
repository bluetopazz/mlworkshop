from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Literal

BlockType = Literal[
    "ssm",
    "ssm_graph",
    "attention",
    "attention_graph",
    "ssm_moe",
    "attention_moe",
]

@dataclass
class StateSpaceModelConfig:
    vocab_size: int
    max_seq_len: int = 2048
    d_model: int = 768
    n_layers: int = 20

    n_heads: int = 12
    n_kv_heads: int = 4
    rope_base: float = 10000.0
    sliding_window: Optional[int] = 512
    qk_norm: bool = True

    ssm_conv_kernel: int = 4
    ssm_dt: float = 0.01
    ssm_init_floor: float = 1e-4

    use_graph: bool = True
    graph_num_nodes: int = 512
    graph_dim: int = 768
    graph_top_k: int = 16
    graph_dropout: float = 0.0
    graph_write_enabled: bool = True

    mlp_ratio: float = 3.5
    moe_num_experts: int = 4
    moe_top_k: int = 2
    moe_aux_loss_coef: float = 0.01

    dropout: float = 0.0
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02

    use_fused_resident_ssm_autograd: bool = True
    prefer_sdpa_attention: bool = True
    use_torch_compile: bool = False

    block_pattern: tuple[BlockType, ...] = (
        "ssm",
        "ssm_graph",
        "attention",
        "ssm_moe",
        "attention_graph",
    )

@dataclass
class GraphUpdateConfig:
    enabled: bool = True
    update_rate: float = 0.05
    decay: float = 0.995
    prune_threshold: float = 1e-4
    max_edges: int = 50_000
    min_confidence_to_write: float = 0.55
    min_reliability_to_write: float = 0.60
    confirmation_bonus: float = 1.50
    contradiction_penalty: float = 0.50
    allow_model_self_writes: bool = False
    require_user_or_tool_evidence: bool = True

@dataclass
class TrainConfig:
    seed: int = 42
    run_name: str = "state_space_slm_300m"
    stage_name: str = "base_pretrain"

    learning_rate: float = 3e-4
    min_lr_scale: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    max_steps: int = 500_000
    warmup_steps: int = 4_000
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    seq_len: int = 2048

    use_bf16: bool = True
    activation_checkpointing: bool = True
    fsdp_enabled: bool = True

    log_interval: int = 10
    eval_interval: int = 500
    eval_batches: int = 20
    save_interval: int = 1000
    milestone_save_steps: tuple[int, ...] = (
        1_000,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        150_000,
        200_000,
        250_000,
        300_000,
        350_000,
        400_000,
        450_000,
        500_000,
    )

    eval_every_checkpoint: bool = True
    statebench_every_n_saves: int = 5
    generation_every_n_saves: int = 5

@dataclass
class EvalConfig:
    eval_name: str = "checkpoint_eval"
    max_eval_batches: int = 20
    generation_prompts_path: str = ""
    run_statebench: bool = True
    run_generation_samples: bool = True
    run_graph_diagnostics: bool = True
    run_router_diagnostics: bool = True
    run_state_probe: bool = True
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 50

@dataclass
class StageConfig:
    name: str
    stage_type: str
    train_tokens_path: str
    val_tokens_path: str
    max_steps: int
    learning_rate: float
    warmup_steps: int
    notes: str = ""

def block_type_for_layer(cfg: StateSpaceModelConfig, layer_idx: int):
    return cfg.block_pattern[layer_idx % len(cfg.block_pattern)]
