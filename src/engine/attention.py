"""RoPE and causal grouped-query attention (correctness-focused PyTorch reference).

Arithmetic order and BF16 rounding follow Hugging Face's Llama eager attention.
Only default RoPE is supported (no frequency scaling).
"""

import torch

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)


def rope_tables(
    position_ids: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return RoPE (cos, sin), shaped ``(*position_ids.shape, head_dim)``.

    ``position_ids`` is an integer tensor shaped ``(T,)`` or ``(B, T)``. Angles,
    cos and sin are computed in FP32 and then cast to ``dtype``.
    """
    if dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"dtype must be FP32 or BF16, got {dtype}")
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if position_ids.ndim not in (1, 2):
        raise ValueError(f"position_ids must be (T,) or (B, T), got {tuple(position_ids.shape)}")

    even_index = torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device)
    inv_freq = 1.0 / (theta ** (even_index / head_dim))  # (d/2,)
    angles = position_ids[..., None].float() * inv_freq  # (..., T, d/2)
    angles = torch.cat((angles, angles), dim=-1)  # (..., T, d)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``(B, H, T, d)``, computing in ``x.dtype``.

    ``cos`` and ``sin`` are shaped ``(T, d)`` (shared by the batch) or
    ``(B, T, d)``. Element ``i`` is paired with element ``i + d/2``.
    """
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"x must be FP32 or BF16, got {x.dtype}")
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        raise TypeError(f"cos ({cos.dtype}) and sin ({sin.dtype}) must be {x.dtype}")
    if x.ndim != 4 or x.shape[-1] % 2 != 0:
        raise ValueError(f"x must be (B, H, T, d) with even d, got {tuple(x.shape)}")
    B, _, T, d = x.shape
    if cos.shape != sin.shape or cos.shape not in ((T, d), (B, T, d)):
        raise ValueError(
            f"cos and sin must both be {(T, d)} or {(B, T, d)}, "
            f"got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )

    if cos.ndim == 3:
        cos, sin = cos[:, None], sin[:, None]  # (B, 1, T, d): broadcast over heads
    first, second = x.chunk(2, dim=-1)  # each (B, H, T, d/2)
    rotated_half = torch.cat((-second, first), dim=-1)  # (B, H, T, d)
    return x * cos + rotated_half * sin


def causal_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Causal grouped-query attention over projected, not yet rotated, q/k/v.

    Args:
        q: ``(B, H, T, d)``.
        k, v: ``(B, K, T, d)``, where ``K`` divides ``H``.
        cos, sin: RoPE tables for the ``T`` new positions (normally ``P`` to
            ``P + T - 1``; not checked), ``(T, d)`` or ``(B, T, d)``.
        past_kv: ``(past_k, past_v)``, each ``(B, K, P, d)``; ``past_k`` is
            already rotated. ``None`` means ``P = 0``.

    Returns:
        ``out`` of shape ``(B, H, T, d)``, and ``(present_k, present_v)``, each
        ``(B, K, P + T, d)``, to pass back as ``past_kv``. Without a past,
        ``present_v`` is ``v`` itself, not a copy. Inputs are not modified.
    """
    _validate_qkv(q, k, v, past_kv)

    q = apply_rope(q, cos, sin)  # (B, H, T, d); also validates the tables
    k = apply_rope(k, cos, sin)  # (B, K, T, d)
    if past_kv is not None:
        past_k, past_v = past_kv
        k = torch.cat((past_k, k), dim=2)  # (B, K, S, d), S = P + T
        v = torch.cat((past_v, v), dim=2)  # (B, K, S, d)
    present_kv = (k, v)

    _, H, T, d = q.shape
    _, K, S, _ = k.shape
    group_size = H // K
    k_heads = k.repeat_interleave(group_size, dim=1)  # (B, H, S, d)
    v_heads = v.repeat_interleave(group_size, dim=1)  # (B, H, S, d)

    scores = (q @ k_heads.transpose(-2, -1)) * d**-0.5  # (B, H, T, S)
    key_position = torch.arange(S, device=q.device)  # (S,)
    query_position = (S - T) + torch.arange(T, device=q.device)  # (T,)
    visible = key_position <= query_position[:, None]  # (T, S)
    scores = scores.masked_fill(~visible, float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return weights @ v_heads, present_kv


def _validate_qkv(q, k, v, past_kv) -> None:
    """Check q, k, v and the past. The RoPE tables are checked by apply_rope."""
    past = () if past_kv is None else tuple(past_kv)
    if q.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"q must be FP32 or BF16, got {q.dtype}")
    if any(t.dtype != q.dtype for t in (k, v, *past)):
        raise TypeError(f"k, v and past_kv must have the dtype of q ({q.dtype})")

    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must be 4-dimensional")
    B, H, T, d = q.shape
    K = k.shape[1]
    if T == 0:
        raise ValueError("T must be at least 1")
    if k.shape != (B, K, T, d) or v.shape != k.shape:
        raise ValueError(
            f"k and v must both be (B={B}, K, T={T}, d={d}), "
            f"got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if K == 0 or H % K != 0:
        raise ValueError(f"H ({H}) must be a multiple of K ({K})")
    if past:
        past_k, past_v = past
        if past_k.ndim != 4 or past_v.shape != past_k.shape:
            raise ValueError("past_k and past_v must be 4-dimensional with equal shapes")
        P = past_k.shape[2]
        if past_k.shape != (B, K, P, d):
            raise ValueError(f"past must be (B={B}, K={K}, P, d={d}), got {tuple(past_k.shape)}")
