
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int
    d_model: int
    n_heads: int
    n_layers: int
    mlp_ratio: int
    dropout: float
    bias: bool
    tie_weights: bool = True

def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0

        self.n_heads = cfg.n_heads
        self.d_model = cfg.d_model
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

        self.last_scores = None
        self.last_attn = None

        self.last_q_norm = None
        self.last_k_norm = None
        self.last_v_norm = None
        self.last_entropy = None

        self.last_q_norm_by_head = None
        self.last_k_norm_by_head = None
        self.last_v_norm_by_head = None
        self.last_entropy_by_head = None

        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, capture_diagnostics=False):
        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if capture_diagnostics:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)

            out = attn @ v

            self.last_scores = scores.detach()
            self.last_attn = attn.detach()

            q_norm_by_head = q.detach().norm(dim=-1).mean(dim=(0, 2)).float().cpu()
            k_norm_by_head = k.detach().norm(dim=-1).mean(dim=(0, 2)).float().cpu()
            v_norm_by_head = v.detach().norm(dim=-1).mean(dim=(0, 2)).float().cpu()

            p = attn.detach().clamp_min(1e-9)
            ent = -(p * p.log()).sum(dim=-1)  # [B, H, T]
            entropy_by_head = ent.mean(dim=(0, 2)).float().cpu()

            self.last_q_norm_by_head = q_norm_by_head.tolist()
            self.last_k_norm_by_head = k_norm_by_head.tolist()
            self.last_v_norm_by_head = v_norm_by_head.tolist()
            self.last_entropy_by_head = entropy_by_head.tolist()

            self.last_q_norm = float(q_norm_by_head.mean().item())
            self.last_k_norm = float(k_norm_by_head.mean().item())
            self.last_v_norm = float(v_norm_by_head.mean().item())
            self.last_entropy = float(entropy_by_head.mean().item())
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=True,
            )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden_dim = cfg.d_model * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.d_model, hidden_dim, bias=cfg.bias)
        self.fc2 = nn.Linear(hidden_dim, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

        self.last_hidden_norm = None
        self.last_output_norm = None

    def forward(self, x, capture_diagnostics=False):
        h = F.gelu(self.fc1(x))
        out = self.fc2(h)
        out = self.dropout(out)

        if capture_diagnostics:
            self.last_hidden_norm = h.detach().norm(dim=-1).mean().item()
            self.last_output_norm = out.detach().norm(dim=-1).mean().item()

        return out

class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_index):
        super().__init__()
        self.layer_index = layer_index

        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)

        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = FeedForward(cfg)

        self.last_pre_attn_norm = None
        self.last_post_attn_norm = None
        self.last_post_mlp_norm = None
        self.last_output = None

    def forward(self, x, capture_diagnostics=False):
        if capture_diagnostics:
            self.last_pre_attn_norm = x.detach().norm(dim=-1).mean().item()

        x = x + self.attn(self.ln1(x), capture_diagnostics=capture_diagnostics)

        if capture_diagnostics:
            self.last_post_attn_norm = x.detach().norm(dim=-1).mean().item()

        x = x + self.mlp(self.ln2(x), capture_diagnostics=capture_diagnostics)

        if capture_diagnostics:
            self.last_post_mlp_norm = x.detach().norm(dim=-1).mean().item()
            self.last_output = x.detach()

        return x

class KBDecoderTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.d_model)

        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.head.weight = self.token_embedding.weight

        self.last_hidden_states = []
        self.last_logits = None

    def forward(self, idx, targets=None, capture_hidden_states=False, capture_diagnostics=False):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "Sequence length exceeds configured block_size."

        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)[None, :, :]

        hidden_states = []
        for block in self.blocks:
            x = block(x, capture_diagnostics=capture_diagnostics)
            if capture_hidden_states:
                hidden_states.append(x.detach())

        x = self.ln_f(x)
        logits = self.head(x)

        self.last_hidden_states = hidden_states
        self.last_logits = logits.detach()

        loss = None
        if targets is not None:
            B2, T2, V = logits.shape
            loss = F.cross_entropy(logits.view(B2 * T2, V), targets.view(B2 * T2))

        return logits, loss

def estimate_parameter_count(cfg):
    d = cfg.d_model
    hidden = d * cfg.mlp_ratio

    total = cfg.vocab_size * d + cfg.block_size * d
    per_layer = 4 * d * d + 2 * d * hidden + 4 * d
    total += cfg.n_layers * per_layer
    total += 2 * d

    if not cfg.tie_weights:
        total += cfg.vocab_size * d

    return total
