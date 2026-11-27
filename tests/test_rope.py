"""RoPE tests for src/engine/attention.py: rope_tables and apply_rope.

Reference: Hugging Face LlamaRotaryEmbedding and apply_rotary_pos_emb.
Check: |out - ref| <= atol + rtol * |ref|.

  comparison          fp32 (atol, rtol)   bf16
  tables vs HF        exact               exact
  apply_rope vs HF    1e-6, 1e-6          exact
"""

import pytest
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

from src.engine.attention import apply_rope, rope_tables

DTYPES = [torch.float32, torch.bfloat16]
APPLY_TOL = {torch.float32: (1e-6, 1e-6), torch.bfloat16: (0.0, 0.0)}


def hf_tables(position_ids, d, theta, dtype):
    """HF (cos, sin), each (B, T, d). position_ids is (B, T)."""
    config = LlamaConfig(
        hidden_size=d, num_attention_heads=1, head_dim=d,
        rope_parameters={"rope_type": "default", "rope_theta": theta},
    )
    return LlamaRotaryEmbedding(config)(torch.zeros(1, dtype=dtype), position_ids)


def assert_close(out, ref, tol):
    atol, rtol = tol
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    out, ref = out.double(), ref.double()
    assert torch.isfinite(ref).all()
    excess = (out - ref).abs() - (atol + rtol * ref.abs())
    assert (excess <= 0).all(), f"{int((~(excess <= 0)).sum())} elements out of tolerance"


# Nonzero starts, gaps, and large positions where fp32 angle rounding shows.
POSITIONS = {
    "1d": torch.arange(9),
    "1d_offset": torch.arange(131000, 131017),
    "1d_single": torch.tensor([37]),
    "2d": torch.stack([torch.arange(11), torch.arange(500, 511), torch.arange(0, 33, 3)]),
}


@pytest.mark.parametrize("positions", POSITIONS.values(), ids=POSITIONS.keys())
@pytest.mark.parametrize("theta", [1e4, 5e5])
@pytest.mark.parametrize("d", [2, 8, 64, 128])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_tables_match_hf(dtype, d, theta, positions):
    cos, sin = rope_tables(positions, d, theta, dtype)
    batched = positions if positions.ndim == 2 else positions[None]
    ref_cos, ref_sin = hf_tables(batched, d, theta, dtype)
    if positions.ndim == 1:  # (T,) positions give (T, d) tables
        ref_cos, ref_sin = ref_cos[0], ref_sin[0]
    assert_close(cos, ref_cos, (0.0, 0.0))
    assert_close(sin, ref_sin, (0.0, 0.0))


@pytest.mark.parametrize("batched_tables", [False, True], ids=["shared", "per_batch"])
@pytest.mark.parametrize("shape", [(1, 1, 1, 2), (2, 8, 17, 8), (3, 2, 5, 64), (1, 4, 33, 128)])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_apply_rope_matches_hf(dtype, shape, batched_tables):
    B, _, T, d = shape
    torch.manual_seed(0)
    x = torch.randn(shape).to(dtype)
    # Different positions per batch row, so mixing up rows is detected.
    positions = torch.arange(T) + 100 * torch.arange(B)[:, None] + 3
    if not batched_tables:
        positions = positions[:1]
    cos, sin = hf_tables(positions, d, 1e4, dtype)
    ref, _ = apply_rotary_pos_emb(x, x, cos, sin)
    if not batched_tables:
        cos, sin = cos[0], sin[0]

    before = [t.clone() for t in (x, cos, sin)]
    out = apply_rope(x, cos, sin)
    assert_close(out, ref, APPLY_TOL[dtype])
    for now, old in zip((x, cos, sin), before):
        assert torch.equal(now, old), "input was modified"


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int64], ids=str)
def test_rope_tables_rejects_unsupported_dtype(dtype):
    with pytest.raises(TypeError):
        rope_tables(torch.arange(4), 8, 1e4, dtype)


def test_rope_tables_rejects_odd_head_dim():
    with pytest.raises(ValueError):
        rope_tables(torch.arange(4), 7, 1e4, torch.float32)


@pytest.mark.parametrize(
    "x_dtype, cos_dtype, sin_dtype",
    [
        (torch.float64, torch.float64, torch.float64),  # unsupported
        (torch.float32, torch.bfloat16, torch.float32),  # mismatched cos
        (torch.bfloat16, torch.bfloat16, torch.float32),  # mismatched sin
    ],
    ids=str,
)
def test_apply_rope_rejects_bad_dtypes(x_dtype, cos_dtype, sin_dtype):
    x = torch.ones(2, 4, 5, 8, dtype=x_dtype)
    with pytest.raises(TypeError):
        apply_rope(x, torch.ones(5, 8, dtype=cos_dtype), torch.ones(5, 8, dtype=sin_dtype))


@pytest.mark.parametrize(
    "x_shape, table_shape",
    [
        ((2, 4, 5, 7), (5, 7)),  # odd d
        ((2, 4, 5, 8), (5, 6)),  # wrong d
        ((2, 4, 5, 8), (4, 8)),  # wrong T
        ((2, 4, 5, 8), (1, 8)),  # T = 1 would broadcast silently
        ((2, 4, 5, 8), (3, 5, 8)),  # wrong B
    ],
)
def test_apply_rope_rejects_bad_shapes(x_shape, table_shape):
    with pytest.raises(ValueError):
        apply_rope(torch.ones(x_shape), torch.ones(table_shape), torch.ones(table_shape))
