"""PagedKVCache tests. The cache only copies values, so every comparison is exact (rtol = 0).

References: HF DynamicCache for stored contents; for generation, the dense KVCache
(token IDs and per-step logits) and HF's uncached greedy IDs as the independent check.
"""

import random

import pytest
import torch
from transformers import DynamicCache

from src.engine.block_allocator import OutOfBlocks
from src.engine.kv_cache import KVCache
from src.engine.model import greedy_decode
from src.engine.paged_kv_cache import PagedKVCache
from tests.test_decoder import DTYPES
from tests.test_model import build_pair, hf_greedy, prompt


def scrambled(num_layers, num_blocks, block_size, seed=0):
    """A paged cache whose free list is shuffled, so block tables are scattered."""
    cache = PagedKVCache(num_layers, num_blocks, block_size)
    ids = [f"filler-{i}" for i in range(num_blocks)]
    for seq in ids:
        cache.allocator.allocate(seq, block_size)
    for seq in random.Random(seed).sample(ids, len(ids)):
        cache.allocator.free(seq)
    return cache


def decode_with_logits(model, ids, new_tokens, cache):
    steps = []
    hook = model.register_forward_hook(lambda m, args, out: steps.append(out[:, -1].clone()))
    try:
        tokens = greedy_decode(model, ids, new_tokens, cache=cache)
    finally:
        hook.remove()
    return tokens, torch.stack(steps)


@pytest.mark.parametrize("block_size", [1, 4, 7, 64])
@pytest.mark.parametrize("seed", range(3))
@DTYPES
def test_generation_matches_dense_cache(dtype, seed, block_size):
    model, reference = build_pair(dtype, seed=seed)
    ids = prompt(3, 8, seed=100 + seed)
    # 3 rows of at most 8 + 48 - 1 = 55 cached tokens, plus some spare blocks.
    cache = scrambled(2, 3 * -(-55 // block_size) + 2, block_size, seed)
    paged_ids, paged_logits = decode_with_logits(model, ids, 48, cache)
    dense = KVCache(2)
    dense_ids, dense_logits = decode_with_logits(model, ids, 48, dense)
    assert torch.equal(paged_ids, dense_ids)
    assert torch.equal(paged_logits, dense_logits)
    assert torch.equal(paged_ids, hf_greedy(reference, ids, 48))
    assert paged_ids[:, 8:].unique().numel() > 1  # not one token repeated everywhere
    for layer in range(2):
        assert all(torch.equal(a, b) for a, b in zip(cache.get(layer), dense.get(layer)))
        assert cache.seq_len(layer) == 55
        assert cache.memory_bytes(layer) == dense.memory_bytes(layer)
    tables = [cache.allocator.block_table(row) for row in range(3)]
    if block_size < 55:  # guard: the tables really are out of physical order
        assert any(list(t) != list(range(t[0], t[0] + len(t))) for t in tables)


@pytest.mark.parametrize("block_size", [1, 3, 4, 16])
@DTYPES
def test_contents_match_hf_dynamic_cache(dtype, block_size):
    B, K, d, layers = 3, 2, 8, 3
    torch.manual_seed(0)
    cache, hf = scrambled(layers, 60, block_size), DynamicCache()
    history = [None] * layers
    for n in (5, 1, 1, 3, 4):
        for layer in range(layers):
            new = [torch.randn(B, K, n, d).to(dtype) for _ in range(2)]
            expected = hf.update(*new, layer)
            full = new if history[layer] is None else [
                torch.cat(pair, dim=2) for pair in zip(history[layer], new)]
            history[layer] = full
            cache.update(layer, *full)
            for got, want in zip(cache.get(layer), expected):
                assert got.dtype == dtype and got.is_contiguous() and torch.equal(got, want)
    assert cache.memory_bytes() == layers * 2 * B * K * 14 * d * new[0].element_size()
    assert cache.pool_bytes() == layers * 2 * 60 * K * block_size * d * new[0].element_size()


def kv(B=2, K=2, S=5, d=8, dtype=torch.float32):
    return torch.randn(B, K, S, d, dtype=dtype), torch.randn(B, K, S, d, dtype=dtype)


def test_full_pool_changes_nothing_and_reset_reuses_it():
    cache = PagedKVCache(num_layers=2, num_blocks=5, block_size=4)
    first = kv(S=8)  # 2 rows * 2 blocks = 4 of 5 blocks
    cache.update(0, *first)
    cache.update(1, *first)
    # 9 tokens need one more block per row: 2 needed, 1 free.
    pytest.raises(OutOfBlocks, cache.update, 0, *kv(S=9))
    assert cache.allocator.free_blocks == 1
    assert [cache.allocator.length(row) for row in range(2)] == [8, 8]
    for layer in range(2):
        assert cache.seq_len(layer) == 8
        assert all(torch.equal(a, b) for a, b in zip(cache.get(layer), first))
    cache.reset()
    assert cache.get(0) is None and cache.memory_bytes() == cache.pool_bytes() == 0
    again = kv(B=1, K=3, S=20, d=4, dtype=torch.bfloat16)  # all 5 blocks, new shape
    cache.update(0, *again)
    assert all(torch.equal(a, b) for a, b in zip(cache.get(0), again))
    assert cache.get(1) is None and cache.seq_len(1) == 0


def test_generation_that_runs_out_of_blocks_leaves_layers_consistent():
    model, _ = build_pair(torch.float32)
    cache = PagedKVCache(2, num_blocks=6, block_size=4)  # 3 rows: at most 8 tokens each
    pytest.raises(OutOfBlocks, greedy_decode, model, prompt(3, 8), 5, cache=cache)
    assert [cache.seq_len(0), cache.seq_len(1)] == [8, 8]


@pytest.mark.parametrize("change", [
    dict(B=3), dict(K=1), dict(d=4), dict(dtype=torch.bfloat16), dict(S=4),
], ids=["batch", "kv_heads", "dim", "dtype", "shrunk"])
def test_rejects_incompatible_update(change):
    cache = PagedKVCache(1, 8, 4)
    stored = kv()
    cache.update(0, *stored)
    pytest.raises(ValueError, cache.update, 0, *kv(**({"S": 6} | change)))
    assert cache.seq_len(0) == 5
    assert all(torch.equal(a, b) for a, b in zip(cache.get(0), stored))


def test_rejects_mismatched_values_and_bad_layer():
    cache = PagedKVCache(2, 8, 4)
    pytest.raises(ValueError, cache.update, 0, kv()[0], kv(S=6)[1])
    for layer in (-1, 2):
        for call in (cache.get, cache.seq_len, cache.memory_bytes):
            pytest.raises(IndexError, call, layer)
        pytest.raises(IndexError, cache.update, layer, *kv())


def test_greedy_decode_rejects_a_used_or_unwanted_cache():
    model, _ = build_pair(torch.float32)
    used = PagedKVCache(2, 16, 4)
    greedy_decode(model, prompt(1, 4), 2, cache=used)
    pytest.raises(ValueError, greedy_decode, model, prompt(1, 4), 2, cache=used)
    pytest.raises(ValueError, greedy_decode, model, prompt(1, 4), 2, False, KVCache(2))
