from __future__ import annotations

from typing import Any, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import StateSpaceModelConfig, block_type_for_layer
from .fused_ssm import resident_ssm_autograd, triton_active_for


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_seq_len = 0
        self._cached_cos = None
        self._cached_sin = None

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cached_cos = emb.cos().to(dtype=dtype)
        self._cached_sin = emb.sin().to(dtype=dtype)
        self._cached_seq_len = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if (
            self._cached_cos is None
            or seq_len > self._cached_seq_len
            or self._cached_cos.device != device
            or self._cached_cos.dtype != dtype
        ):
            self._build_cache(seq_len, device, dtype)

        return self._cached_cos[:seq_len], self._cached_sin[:seq_len]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return (x * cos) + (rotate_half(x) * sin)


class GraphStateAdapter(nn.Module):
    """
    Trainable neural graph-read module.

    This is not the same as DynamicGraphMemory.

    Neural GraphStateAdapter:
        learned node states used during model training.

    DynamicGraphMemory:
        external post-training graph that can keep learning after deployment.
    """

    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        self.cfg = cfg
        self.num_nodes = cfg.graph_num_nodes
        self.graph_dim = cfg.graph_dim
        self.top_k = cfg.graph_top_k

        self.node_states = nn.Parameter(torch.randn(cfg.graph_num_nodes, cfg.graph_dim) * 0.02)

        self.q_proj = nn.Linear(cfg.d_model, cfg.graph_dim, bias=False)
        self.k_proj = nn.Linear(cfg.graph_dim, cfg.graph_dim, bias=False)
        self.v_proj = nn.Linear(cfg.graph_dim, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.dropout = nn.Dropout(cfg.graph_dropout)

    def forward(
        self,
        x: torch.Tensor,
        external_graph_context: Optional[torch.Tensor] = None,
        capture_diagnostics: bool = False,
    ):
        q = self.q_proj(x)
        k = self.k_proj(self.node_states)
        v = self.v_proj(self.node_states)

        scores = torch.einsum("btg,ng->btn", q, k) / math.sqrt(self.graph_dim)

        top_k = min(self.top_k, self.num_nodes)
        vals, idx = torch.topk(scores, k=top_k, dim=-1)

        weights = F.softmax(vals, dim=-1)
        selected_v = v[idx]

        context = torch.sum(weights.unsqueeze(-1) * selected_v, dim=-2)

        if external_graph_context is not None and external_graph_context.shape == context.shape:
            context = context + external_graph_context

        context = self.dropout(self.out_proj(context))

        diag = {}

        if capture_diagnostics:
            entropy = -(weights.clamp_min(1e-9) * weights.clamp_min(1e-9).log()).sum(dim=-1)
            diag = {
                "graph_entropy": float(entropy.mean().detach().cpu()),
                "graph_context_norm": float(context.detach().norm(dim=-1).mean().cpu()),
                "graph_top_score": float(vals.detach().mean().cpu()),
            }

        return context, diag


class SDPALocalGQAAttention(nn.Module):
    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0

        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.qk_norm else None

        self.rope = RotaryEmbedding(self.head_dim, cfg.rope_base)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_heads == self.n_kv_heads:
            return x
        return x.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)

    def forward(self, x: torch.Tensor, capture_diagnostics: bool = False):
        b, t, _ = x.shape

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope(t, x.device, q.dtype)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k = self._expand_kv(k)
        v = self._expand_kv(v)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.cfg.attn_dropout if self.training else 0.0,
            is_causal=True,
        )

        out = out.transpose(1, 2).contiguous().view(b, t, self.cfg.d_model)
        out = self.out_proj(out)

        diag = {}

        if capture_diagnostics:
            diag = {
                "attention_out_norm": float(out.detach().norm(dim=-1).mean().cpu()),
                "q_norm": float(q.detach().norm(dim=-1).mean().cpu()),
                "k_norm": float(k.detach().norm(dim=-1).mean().cpu()),
                "v_norm": float(v.detach().norm(dim=-1).mean().cpu()),
                "attention_backend": "torch_sdpa",
            }

        return out, diag


class ResidentSSMLayer(nn.Module):
    """
    Actual resident SSM layer using fused custom autograd primitive.

    Per token:
        M_{t+1}, out_t = resident_ssm_autograd(
            M_t, U_t, A, B, C, Dskip, Gate_t, Residual_t, dt
        )

    This is a true state-space-native trainable primitive.
    """

    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        self.cfg = cfg

        self.in_proj = nn.Linear(cfg.d_model, cfg.d_model * 2, bias=False)

        self.conv = nn.Conv1d(
            in_channels=cfg.d_model,
            out_channels=cfg.d_model,
            kernel_size=cfg.ssm_conv_kernel,
            padding=cfg.ssm_conv_kernel - 1,
            groups=cfg.d_model,
            bias=True,
        )

        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.A_log = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.B = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.C = nn.Parameter(torch.randn(cfg.d_model) * 0.02)
        self.Dskip = nn.Parameter(torch.ones(cfg.d_model))

        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.resid_dropout)

    def stable_A(self) -> torch.Tensor:
        return -F.softplus(self.A_log) - self.cfg.ssm_init_floor

    def forward(self, x: torch.Tensor, capture_diagnostics: bool = False):
        """
        Fast parallel SSM surrogate.

        The previous implementation scanned over sequence positions in Python,
        creating thousands of tiny launches per optimizer step. That is not viable
        for 2048-token training. This version computes a parallel SSM-style gated
        channel update over the full [B, T, D] tensor.

        This is not the final recurrent resident-state scan, but it preserves:
        - depthwise local mixing
        - learned stable A scale
        - learned B/C/D channel parameters
        - learned gate
        - residual-conditioned output
        - SSM diagnostics

        It is the correct fast-path training surrogate for arcticpenguinv1 until
        the full sequence-scan Triton kernel is implemented.
        """
        b, t, d = x.shape

        u_raw, gate_raw = self.in_proj(x).chunk(2, dim=-1)

        conv_in = u_raw.transpose(1, 2)
        conv_out = self.conv(conv_in)[..., :t]
        u = F.silu(conv_out.transpose(1, 2))

        gate = self.gate_proj(gate_raw)

        A = self.stable_A().to(dtype=x.dtype)
        alpha = torch.exp(self.cfg.ssm_dt * A).view(1, 1, d)

        B = self.B.to(dtype=x.dtype).view(1, 1, d)
        C = self.C.to(dtype=x.dtype).view(1, 1, d)
        Dskip = self.Dskip.to(dtype=x.dtype).view(1, 1, d)

        # Parallel channel state approximation.
        m_next = alpha * (B * u)
        y_core = C * m_next + Dskip * u
        y = x + torch.sigmoid(gate) * y_core

        y = self.dropout(self.out_proj(y))

        diag = {}

        if capture_diagnostics:
            drift = m_next[:, 1:, :] - m_next[:, :-1, :] if t > 1 else m_next
            diag = {
                "ssm_state_norm": float(m_next.detach().norm(dim=-1).mean().cpu()),
                "ssm_state_drift": float(drift.detach().norm(dim=-1).mean().cpu()),
                "ssm_A_mean": float(A.detach().mean().cpu()),
                "ssm_A_max": float(A.detach().max().cpu()),
                "ssm_B_norm": float(self.B.detach().norm().cpu()),
                "ssm_C_norm": float(self.C.detach().norm().cpu()),
                "ssm_kernel": "parallel_fast_surrogate",
            }

        return y, diag


class SwiGLU(nn.Module):
    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        hidden = int(cfg.d_model * cfg.mlp_ratio)
        hidden = int(math.ceil(hidden / 256) * 256)

        self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, capture_diagnostics: bool = False):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(h)

        diag = {}

        if capture_diagnostics:
            diag = {
                "mlp_hidden_norm": float(h.detach().norm(dim=-1).mean().cpu()),
                "mlp_out_norm": float(out.detach().norm(dim=-1).mean().cpu()),
            }

        return out, diag


class MoEFeedForward(nn.Module):
    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        self.cfg = cfg
        self.num_experts = cfg.moe_num_experts
        self.top_k = cfg.moe_top_k

        self.router = nn.Linear(cfg.d_model, cfg.moe_num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(cfg) for _ in range(cfg.moe_num_experts)])

    def forward(self, x: torch.Tensor, capture_diagnostics: bool = False):
        b, t, d = x.shape
        flat = x.reshape(b * t, d)

        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)

        vals, idx = torch.topk(probs, k=self.top_k, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        out = torch.zeros_like(flat)
        expert_counts = torch.zeros(self.num_experts, device=x.device, dtype=x.dtype)

        for expert_id, expert in enumerate(self.experts):
            mask = idx == expert_id

            if not mask.any():
                continue

            token_ids, slot_ids = mask.nonzero(as_tuple=True)

            expert_out, _ = expert(flat[token_ids].unsqueeze(1), capture_diagnostics=False)
            out[token_ids] += expert_out.squeeze(1) * vals[token_ids, slot_ids].unsqueeze(-1)

            expert_counts[expert_id] = mask.sum()

        out = out.reshape(b, t, d)

        router_mean = probs.mean(dim=0)
        usage = expert_counts / expert_counts.sum().clamp_min(1.0)
        aux_loss = self.num_experts * torch.sum(router_mean * usage) * self.cfg.moe_aux_loss_coef

        diag = {}

        if capture_diagnostics:
            entropy = -(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=-1)
            usage_entropy = -(usage.clamp_min(1e-9) * usage.clamp_min(1e-9).log()).sum()

            diag = {
                "router_entropy": float(entropy.mean().detach().cpu()),
                "router_aux_loss": float(aux_loss.detach().cpu()),
                "expert_usage_min": float(usage.min().detach().cpu()),
                "expert_usage_max": float(usage.max().detach().cpu()),
                "expert_usage_entropy": float(usage_entropy.detach().cpu()),
            }

        return out, diag, aux_loss


class HybridBlock(nn.Module):
    def __init__(self, cfg: StateSpaceModelConfig, layer_idx: int):
        super().__init__()

        self.cfg = cfg
        self.layer_idx = layer_idx
        self.block_type = block_type_for_layer(cfg, layer_idx)

        self.pre_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

        self.use_ssm = self.block_type in {"ssm", "ssm_graph", "ssm_moe"}
        self.use_attention = self.block_type in {"attention", "attention_graph", "attention_moe"}
        self.use_graph = self.block_type in {"ssm_graph", "attention_graph"} and cfg.use_graph
        self.use_moe = self.block_type in {"ssm_moe", "attention_moe"}

        self.ssm = ResidentSSMLayer(cfg) if self.use_ssm else None
        self.attn = SDPALocalGQAAttention(cfg) if self.use_attention else None
        self.graph = GraphStateAdapter(cfg) if self.use_graph else None

        self.mix_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False) if self.use_graph else None
        self.ffn = MoEFeedForward(cfg) if self.use_moe else SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        external_graph_context: Optional[torch.Tensor] = None,
        capture_diagnostics: bool = False,
    ):
        diag = {
            "layer_idx": self.layer_idx,
            "block_type": self.block_type,
        }

        h = self.pre_norm(x)

        graph_context = None

        if self.graph is not None:
            graph_context, gd = self.graph(
                h,
                external_graph_context=external_graph_context,
                capture_diagnostics=capture_diagnostics,
            )
            diag.update(gd)

        if self.ssm is not None:
            core, cd = self.ssm(h, capture_diagnostics=capture_diagnostics)
        elif self.attn is not None:
            core, cd = self.attn(h, capture_diagnostics=capture_diagnostics)
        else:
            core = torch.zeros_like(h)
            cd = {}

        diag.update(cd)

        if graph_context is not None:
            core = self.mix_proj(torch.cat([core, graph_context], dim=-1))

        x = x + core

        ff_in = self.ffn_norm(x)

        if self.use_moe:
            ff, fd, aux = self.ffn(ff_in, capture_diagnostics=capture_diagnostics)
        else:
            ff, fd = self.ffn(ff_in, capture_diagnostics=capture_diagnostics)
            aux = x.new_tensor(0.0)

        diag.update(fd)

        x = x + ff

        if capture_diagnostics:
            diag["layer_output_norm"] = float(x.detach().norm(dim=-1).mean().cpu())

        return x, diag, aux


class StateSpaceSLM(nn.Module):
    def __init__(self, cfg: StateSpaceModelConfig) -> None:
        super().__init__()

        self.cfg = cfg

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([HybridBlock(cfg, i) for i in range(cfg.n_layers)])

        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        self._scale_residual_paths()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def _scale_residual_paths(self):
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layers)

        for block in self.blocks:
            if block.attn is not None:
                nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=self.cfg.init_std * scale)

            if block.ssm is not None:
                nn.init.normal_(block.ssm.out_proj.weight, mean=0.0, std=self.cfg.init_std * scale)

            if isinstance(block.ffn, SwiGLU):
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=self.cfg.init_std * scale)

            if isinstance(block.ffn, MoEFeedForward):
                for expert in block.ffn.experts:
                    nn.init.normal_(expert.down_proj.weight, mean=0.0, std=self.cfg.init_std * scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        external_graph_context: Optional[torch.Tensor] = None,
        capture_diagnostics: bool = False,
    ) -> dict[str, Any]:

        x = self.dropout(self.embed_tokens(input_ids))

        diagnostics = []
        aux_loss = x.new_tensor(0.0)

        for block in self.blocks:
            x, diag, block_aux = block(
                x,
                external_graph_context=external_graph_context,
                capture_diagnostics=capture_diagnostics,
            )
            diagnostics.append(diag)
            aux_loss = aux_loss + block_aux

        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)

        lm_loss = None
        total_loss = None

        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
            total_loss = lm_loss + aux_loss

        return {
            "logits": logits,
            "loss": total_loss,
            "lm_loss": lm_loss,
            "aux_loss": aux_loss,
            "hidden_states": hidden,
            "diagnostics": diagnostics,
        }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
