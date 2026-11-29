"""One Llama-style pre-norm decoder block, assembled from our RMSNorm, RoPE and attention.

Submodule names match Hugging Face's, so the same weights load with a strict load_state_dict.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.attention import causal_gqa_attention
from src.engine.norm import rms_norm

KV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ModelConfig:
    """Sizes of a tiny Llama-style model. Defaults are for tests and figures only."""

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 16
    rms_eps: float = 1e-5
    rope_theta: float = 1e4
    qkv_bias: bool = False  # bias on q_proj, k_proj, v_proj only
    tie_word_embeddings: bool = False  # lm_head shares the embedding matrix


class RMSNorm(nn.Module):
    """Owns the weight; the arithmetic is rms_norm."""

    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class SelfAttention(nn.Module):
    """q/k/v projections, causal GQA with RoPE, then the output projection."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        hidden, d, bias = config.hidden_size, config.head_dim, config.qkv_bias
        self.q_proj = nn.Linear(hidden, config.num_heads * d, bias=bias)
        self.k_proj = nn.Linear(hidden, config.num_kv_heads * d, bias=bias)
        self.v_proj = nn.Linear(hidden, config.num_kv_heads * d, bias=bias)
        self.o_proj = nn.Linear(config.num_heads * d, hidden, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, past_kv: KV | None = None
    ) -> tuple[torch.Tensor, KV]:
        B, T, _ = x.shape

        def split_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(B, T, -1, self.head_dim).transpose(1, 2)  # (B, heads, T, d)

        q = split_heads(self.q_proj(x))  # (B, H, T, d)
        k = split_heads(self.k_proj(x))  # (B, K, T, d)
        v = split_heads(self.v_proj(x))  # (B, K, T, d)
        out, present_kv = causal_gqa_attention(q, k, v, cos, sin, past_kv=past_kv)
        merged = out.transpose(1, 2).reshape(B, T, -1)  # (B, T, H * d)
        return self.o_proj(merged), present_kv


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)  # (B, T, intermediate)
        return self.down_proj(gated)  # (B, T, hidden)


class DecoderLayer(nn.Module):
    """x + attention(norm(x)), then h + mlp(norm(h))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.self_attn = SelfAttention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_eps)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, past_kv: KV | None = None
    ) -> tuple[torch.Tensor, KV]:
        attended, present_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv)
        h = x + attended  # (B, T, hidden)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h, present_kv
