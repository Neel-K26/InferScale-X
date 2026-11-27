"""Attention and cache tests for src/engine/attention.py: causal_gqa_attention.

References: HF eager helpers, one HF LlamaAttention layer (never a full model) and
float64 SDPA. Rope tables come from HF. Check: |out - ref| <= atol + rtol * |ref|.
vs SDPA bf16: 2e-2, 2e-2, set from HF's own measured error; the HF check is the strict one."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import DynamicCache, LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaAttention, apply_rotary_pos_emb, eager_attention_forward, repeat_kv)

from src.engine.attention import causal_gqa_attention
from tests.test_rope import assert_close, hf_tables

DTYPES = pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
HF_TOL = {torch.float32: (1e-6, 1e-5), torch.bfloat16: (0.0, 0.0)}
SDPA_TOL = {torch.float32: (1e-5, 1e-5), torch.bfloat16: (2e-2, 2e-2)}
HEADS = pytest.mark.parametrize("H, K", [(8, 8), (8, 2), (8, 1)], ids=["mha", "gqa", "k1"])
SIZES = pytest.mark.parametrize("B, T, d", [(1, 1, 8), (2, 7, 16), (1, 33, 64), (3, 5, 2)])

def make_inputs(H, K, B, T, d, P, dtype):
    """q, k, v, past (None if P == 0) and per-batch positions (B, T)."""
    g = torch.Generator().manual_seed(1000 * T + 10 * P + K)
    rand = lambda *shape: torch.randn(shape, generator=g).to(dtype)
    q, k, v = rand(B, H, T, d), rand(B, K, T, d), rand(B, K, T, d)
    past = (rand(B, K, P, d), rand(B, K, P, d)) if P else None
    positions = P + 7 + torch.arange(T) + 100 * torch.arange(B)[:, None]
    return q, k, v, past, positions

def causal_mask(T, S):
    """(T, S) bool, True = visible. New query i sees keys j <= (S - T) + i."""
    return torch.arange(S) <= S - T + torch.arange(T)[:, None]

def hf_mask(T, S, dtype):
    return torch.zeros(T, S, dtype=dtype).masked_fill(~causal_mask(T, S), torch.finfo(dtype).min)

def reference_kv(q, k, v, cos, sin, past):
    """Rotate new q and k with HF, then prepend the past (already rotated)."""
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if past is not None:
        k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
    return q, k, v

def hf_reference(q, k, v, positions, past):
    q, k, v = reference_kv(q, k, v, *hf_tables(positions, q.shape[-1], 1e4, q.dtype), past)
    mask = hf_mask(q.shape[2], k.shape[2], q.dtype)
    module = SimpleNamespace(num_key_value_groups=q.shape[1] // k.shape[1], training=False)
    out, _ = eager_attention_forward(module, q, k, v, mask, scaling=q.shape[-1] ** -0.5)
    return out.transpose(1, 2), (k, v)

def sdpa_reference(q, k, v, positions, past):
    q, k, v = q.double(), k.double(), v.double()
    past = None if past is None else tuple(t.double() for t in past)
    q, k, v = reference_kv(q, k, v, *hf_tables(positions, q.shape[-1], 1e4, torch.float64), past)
    k, v = (repeat_kv(t, q.shape[1] // k.shape[1]) for t in (k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask(q.shape[2], k.shape[2]))

def run(q, k, v, positions, past):
    tables = hf_tables(positions, q.shape[-1], 1e4, q.dtype)
    cos, sin = (t[0] if len(t) == 1 else t for t in tables)  # shared tables are (T, d)
    return causal_gqa_attention(q, k, v, cos, sin, past_kv=past)

@pytest.mark.parametrize("P", [0, 5])
@SIZES
@HEADS
@DTYPES
def test_matches_references(dtype, H, K, B, T, d, P):
    q, k, v, past, positions = make_inputs(H, K, B, T, d, P, dtype)
    inputs = (q, k, v, *(past or ()))
    before = [t.clone() for t in inputs]
    out, (present_k, present_v) = run(q, k, v, positions, past)
    assert all(torch.equal(now, old) for now, old in zip(inputs, before)), "input was modified"
    ref, (ref_k, ref_v) = hf_reference(q, k, v, positions, past)
    assert_close(out, ref, HF_TOL[dtype])
    assert_close(out.double(), sdpa_reference(q, k, v, positions, past), SDPA_TOL[dtype])
    # Cache: rotated keys at the KV head count (not repeated), values unchanged.
    assert_close(present_k, ref_k, (0.0, 0.0) if dtype == torch.bfloat16 else (1e-6, 1e-6))
    assert torch.equal(present_v, ref_v) and present_v.dtype == dtype

@pytest.mark.parametrize("chunks", [[12], [1] * 12, [5, 3, 1, 3]], ids=["full", "single", "prefill"])
@HEADS
@DTYPES
def test_cached_decoding_matches_full_sdpa(dtype, H, K, chunks):
    q, k, v, _, positions = make_inputs(H, K, 2, 12, 16, 0, dtype)
    positions = positions[:1]
    full = sdpa_reference(q, k, v, positions, None)
    past, start = None, 0
    for n in chunks:
        step = slice(start, start + n)
        out, past = run(q[:, :, step], k[:, :, step], v[:, :, step], positions[:, step], past)
        assert_close(out.double(), full[:, :, step], SDPA_TOL[dtype])
        start += n
        assert past[0].shape == past[1].shape == (2, K, start, 16)

@HEADS
@DTYPES
def test_matches_hf_llama_attention_layer(dtype, H, K):
    torch.manual_seed(0)
    config = LlamaConfig(hidden_size=H * 16, num_attention_heads=H, num_key_value_heads=K,
                         head_dim=16, num_hidden_layers=1, attn_implementation="eager")
    layer = LlamaAttention(config, layer_idx=0).to(dtype).eval()
    hidden = torch.randn(2, 9, H * 16).to(dtype)
    cache, past, start = DynamicCache(config=config), None, 0
    split = lambda x: x.view(2, x.shape[1], -1, 16).transpose(1, 2)
    with torch.no_grad():
        for n in (5, 1, 3):
            x, positions = hidden[:, start:start + n], torch.arange(start, start + n)[None]
            mask = hf_mask(n, start + n, dtype)[None, None]
            tables = hf_tables(positions, 16, config.rope_parameters["rope_theta"], dtype)
            ref, _ = layer(x, tables, attention_mask=mask, cache=cache)
            q, k, v = (split(proj(x)) for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
            out, past = causal_gqa_attention(q, k, v, tables[0][0], tables[1][0], past_kv=past)
            assert_close(layer.o_proj(out.transpose(1, 2).reshape(2, n, -1)), ref, HF_TOL[dtype])
            start += n

@DTYPES
def test_future_tokens_do_not_change_earlier_outputs(dtype):
    q, k, v, past, positions = make_inputs(8, 2, 2, 9, 16, 3, dtype)
    before, _ = run(q, k, v, positions, past)
    q2, k2, v2 = (torch.cat((t[:, :, :4], 1 - 3 * t[:, :, 4:]), dim=2) for t in (q, k, v))
    after, _ = run(q2, k2, v2, positions, past)
    assert torch.equal(after[:, :, :4], before[:, :, :4])
    assert not torch.equal(after[:, :, 4:], before[:, :, 4:])

SHAPES = dict(q=(2, 4, 5, 8), k=(2, 2, 5, 8), v=(2, 2, 5, 8), cos=(5, 8), sin=(5, 8),
              past_k=(2, 2, 3, 8), past_v=(2, 2, 3, 8))  # a valid call, in argument order

def call(shapes={}, dtypes={}):
    *args, past_k, past_v = (torch.ones(shapes.get(n, shape), dtype=dtypes.get(n, torch.float32))
                             for n, shape in SHAPES.items())
    return causal_gqa_attention(*args, past_kv=(past_k, past_v))

@pytest.mark.parametrize("dtypes", [
    *({n: torch.bfloat16} for n in SHAPES), *(dict.fromkeys(SHAPES, t) for t in (torch.half, torch.double)),
], ids=[*SHAPES, "all_fp16", "all_fp64"])
def test_rejects_bad_dtypes(dtypes):
    pytest.raises(TypeError, call, dtypes=dtypes)

@pytest.mark.parametrize("shapes", [
    {"k": (2, 3, 5, 8), "v": (2, 3, 5, 8), "past_k": (2, 3, 3, 8), "past_v": (2, 3, 3, 8)},
    {n: (*shape[:-1], 7) for n, shape in SHAPES.items()},
    {n: tuple(0 if size == 5 else size for size in shape) for n, shape in SHAPES.items()},
    {"q": (4, 5, 8)}, {"k": (2, 2, 4, 8)}, {"v": (2, 1, 5, 8)}, {"cos": (4, 8)}, {"sin": (5, 6)},
    {"past_k": (1, 2, 3, 8), "past_v": (1, 2, 3, 8)}, {"past_v": (2, 2, 2, 8)},
    {"past_k": (2, 2, 3, 6), "past_v": (2, 2, 3, 6)},
], ids=["H%K", "odd_d", "T=0", "q_ndim", "k_T", "v_K", "cos_T", "sin_d", "past_B", "past_P", "past_d"])
def test_rejects_bad_shapes(shapes):
    pytest.raises(ValueError, call, shapes)
