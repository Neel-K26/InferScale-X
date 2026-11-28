"""KVCache tests. References: HF DynamicCache for contents, hand-computed byte counts.
Stored tensors must match HF's exactly (the cache only stores what it is given)."""

import pytest
import torch
from transformers import DynamicCache

from src.engine.attention import causal_gqa_attention, rope_tables
from src.engine.kv_cache import KVCache

DTYPES = [(torch.float32, 4), (torch.bfloat16, 2)]


@pytest.mark.parametrize("dtype, itemsize", DTYPES, ids=["fp32", "bf16"])
def test_growth_contents_and_memory(dtype, itemsize):
    B, K, d, layers = 2, 3, 8, 3
    torch.manual_seed(0)
    cache, hf, total = KVCache(layers), DynamicCache(), 0
    assert cache.memory_bytes() == 0
    for n in (5, 1, 1, 3):
        total += n
        for layer in range(layers):
            keys, values = (torch.randn(B, K, n, d).to(dtype) for _ in range(2))
            hf_keys, hf_values = hf.update(keys, values, layer)
            past = cache.get(layer)
            full = (keys, values) if past is None else tuple(
                torch.cat((old, new), dim=2) for old, new in zip(past, (keys, values)))
            cache.update(layer, *full)
            assert torch.equal(cache.get(layer)[0], hf_keys)
            assert torch.equal(cache.get(layer)[1], hf_values)
            assert cache.seq_len(layer) == total == hf.get_seq_length(layer)
            assert cache.memory_bytes(layer) == 2 * B * K * total * d * itemsize
        assert cache.memory_bytes() == layers * 2 * B * K * total * d * itemsize


def test_layers_are_independent_and_reset_clears_all():
    cache = KVCache(3)
    keys = torch.ones(1, 2, 4, 8)
    cache.update(1, keys, keys.clone())
    assert cache.get(0) is None and cache.get(2) is None
    assert [cache.seq_len(i) for i in range(3)] == [0, 4, 0]
    assert cache.memory_bytes() == cache.memory_bytes(1) == 2 * 1 * 2 * 4 * 8 * 4
    cache.reset()
    assert all(cache.get(i) is None for i in range(3))
    assert cache.memory_bytes() == 0 and cache.seq_len(1) == 0


@pytest.mark.parametrize("dtype, itemsize", DTYPES, ids=["fp32", "bf16"])
def test_stored_attention_tensors_own_no_hidden_memory(dtype, itemsize):
    """For contiguous q/k/v, logical bytes equal the backing storage bytes."""
    cache = KVCache(1)
    for start, n in ((0, 5), (5, 1)):
        q, k, v = (torch.randn(1, 2, n, 8).to(dtype) for _ in range(3))
        cos, sin = rope_tables(torch.arange(start, start + n), 8, 1e4, dtype)
        _, present = causal_gqa_attention(q, k, v, cos, sin, past_kv=cache.get(0))
        cache.update(0, *present)
        assert sum(t.untyped_storage().nbytes() for t in cache.get(0)) == cache.memory_bytes()


@pytest.mark.parametrize("layer", [-1, 2])
def test_rejects_bad_layer_index(layer):
    cache = KVCache(2)
    for call in (lambda: cache.get(layer), lambda: cache.seq_len(layer),
                 lambda: cache.memory_bytes(layer),
                 lambda: cache.update(layer, torch.ones(1), torch.ones(1))):
        pytest.raises(IndexError, call)
