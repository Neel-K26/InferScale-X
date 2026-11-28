"""Model tests. Reference: Hugging Face LlamaForCausalLM (eager, tests only) with the same weights.
Logits: |out - ref| <= atol + rtol * |ref|. fp32: 1e-5, 1e-5. bf16: exact.
Token IDs: identical for cached, uncached and Hugging Face greedy decoding."""

import pytest
import torch
from transformers import DynamicCache, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from src.engine.decoder import ModelConfig
from src.engine.kv_cache import KVCache
from src.engine.model import LlamaModel, greedy_decode
from tests.test_decoder import DTYPES, KV_HEADS, TOL, hf_config
from tests.test_rope import assert_close


def build_pair(dtype, config=ModelConfig(), seed=0):
    """Our randomly initialised model, and HF carrying exactly the same weights."""
    ours = LlamaModel(config, seed=seed)
    reference = LlamaForCausalLM(hf_config(config))
    weights = {(k if k.startswith("lm_head.") else f"model.{k}"): v
               for k, v in ours.state_dict().items()}
    reference.load_state_dict(weights, strict=True)
    ours.to(dtype).eval(), reference.to(dtype).eval()
    # Module.to() also casts HF's inv_freq buffer, but from_pretrained keeps it in FP32.
    # Rebuild it with HF's own class, so the reference behaves like a loaded checkpoint.
    reference.model.rotary_emb = LlamaRotaryEmbedding(reference.config)
    assert reference.model.rotary_emb.inv_freq.dtype == torch.float32
    return ours, reference


def prompt(B, T, seed=1):
    return torch.randint(0, ModelConfig.vocab_size, (B, T), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("B, T", [(1, 1), (2, 9), (3, 33)])
@KV_HEADS
@DTYPES
def test_logits_match_hf(dtype, kv_heads, B, T):
    ours, reference = build_pair(dtype, ModelConfig(num_kv_heads=kv_heads))
    ids = prompt(B, T)
    with torch.no_grad():
        assert_close(ours(ids), reference(ids, use_cache=False).logits, TOL[dtype])


@DTYPES
def test_cached_chunk_logits_and_cache_match_hf(dtype):
    ours, reference = build_pair(dtype)
    ids, cache, hf_cache, start = prompt(2, 12), KVCache(2), DynamicCache(), 0
    with torch.no_grad():
        for n in (7, 1, 1, 3):
            chunk = ids[:, start:start + n]
            ref = reference(chunk, cache=hf_cache, use_cache=True).logits
            assert_close(ours(chunk, cache), ref, TOL[dtype])
            start += n
            for i in range(2):
                assert cache.seq_len(i) == start
                for mine, theirs in zip(cache.get(i), (hf_cache.layers[i].keys, hf_cache.layers[i].values)):
                    assert_close(mine, theirs, TOL[dtype])


def hf_greedy(reference, ids, new_tokens):
    """Uncached greedy loop over HF's forward."""
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = reference(ids, use_cache=False).logits[:, -1]
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), dim=1)
    return ids


@pytest.mark.parametrize("seed", range(5))
@DTYPES
def test_cached_uncached_and_hf_greedy_ids_are_identical(dtype, seed):
    ours, reference = build_pair(dtype, seed=seed)
    ids = prompt(3, 8, seed=100 + seed)
    cached = greedy_decode(ours, ids, 48, use_cache=True)
    uncached = greedy_decode(ours, ids, 48, use_cache=False)
    assert cached.shape == (3, 56) and torch.equal(cached[:, :8], ids)
    assert torch.equal(cached, uncached)
    assert torch.equal(uncached, hf_greedy(reference, ids, 48))
    # Guard against a vacuous pass: the output isn't one token repeated everywhere.
    assert cached[:, 8:].unique().numel() > 1


def test_same_seed_same_weights_and_zero_new_tokens():
    first, second, other = (LlamaModel(ModelConfig(), seed=s).state_dict() for s in (3, 3, 4))
    assert all(torch.equal(first[k], second[k]) for k in first)
    assert not torch.equal(first["lm_head.weight"], other["lm_head.weight"])
    ids = prompt(2, 4)
    assert torch.equal(greedy_decode(LlamaModel(ModelConfig()), ids, 0), ids)
