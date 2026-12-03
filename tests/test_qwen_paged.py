"""Slow, optional: PagedKVCache on real Qwen2.5-0.5B weights (CPU), against HF and our dense cache.

Run:  .venv/bin/python -m pytest tests/test_qwen_paged.py -m slow -v -s -rs
Same prompts and 32 greedy tokens as tests/test_qwen.py, whose helpers it reuses.
Per dtype and prompt, with a scattered block table (block size 16):
  - paged token IDs equal HF cached IDs and our dense-cache IDs;
  - paged last-position logits are BITWISE equal to our dense cache at every step;
  - paged logits match HF cached: fp32 atol = rtol = 1e-5, bf16 exact.
Never holds our model and HF's together. scattered_cache: 2 spare blocks, shuffled.
"""

import gc
import random
import pytest
import torch

from scripts.download_qwen import local_snapshot
from src.engine.loader import load_model
from src.engine.model import greedy_decode
from src.engine.paged_kv_cache import PagedKVCache
from tests import test_qwen as base
from tests.test_decoder import TOL
from tests.test_rope import assert_close
pytestmark = pytest.mark.slow
base.LOG_PATH = base.LOG_PATH.with_name("qwen_paged_run.log")  # keep the dense-cache log intact
BLOCK_SIZE = 16
DTYPES = {torch.bfloat16: "bf16", torch.float32: "fp32"}  # BF16 first: weights load as BF16


def scattered_cache(num_layers, prompt_length, seed=0):
    blocks = -(-(prompt_length + base.NEW_TOKENS - 1) // BLOCK_SIZE) + 2
    cache = PagedKVCache(num_layers, blocks, BLOCK_SIZE)
    fillers = [f"filler-{i}" for i in range(blocks)]
    for name in fillers:
        cache.allocator.allocate(name, BLOCK_SIZE)
    for name in random.Random(seed).sample(fillers, blocks):
        cache.allocator.free(name)
    return cache


def decode_paged(model, ids, cache):
    steps = []

    def keep_last_logits(module, args, out):  # must return None, or it replaces the output
        steps.append(out[:, -1].clone())
        base.check_memory()

    hook = model.register_forward_hook(keep_last_logits)
    try:
        tokens = greedy_decode(model, ids, base.NEW_TOKENS, cache=cache)
    finally:
        hook.remove()
    return tokens, torch.stack(steps)


def bitwise_equal(a, b):
    """Same dtype, shape and bits (so -0.0 and 0.0 differ, unlike torch.equal)."""
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(as_int), b.view(as_int))


@pytest.fixture(scope="module")
def runs():
    if (path := local_snapshot()) is None:
        pytest.skip("weights not downloaded: run python -m scripts.download_qwen")
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = {k: tokenizer(text, return_tensors="pt").input_ids for k, text in base.PROMPTS.items()}
    torch.set_num_threads(base.THREADS)
    ours, hf = {}, {}
    base.log("ours: loading weights")
    model = load_model(path)
    for dtype, name in DTYPES.items():
        model.to(dtype)  # no-op for BF16; exact upcast for FP32
        for key, ids in prompts.items():
            base.log(f"ours {name}: {key} dense, then paged")
            cache = scattered_cache(len(model.layers), ids.shape[1])
            dense = base.decode_ours(model, ids, True)
            ours[dtype, key] = dense, decode_paged(model, ids, cache), cache.allocator.block_table(0)
    del model, cache; gc.collect()  # noqa: E702
    base.log("hf: loading weights")
    model = Qwen2ForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager",
                                             local_files_only=True, low_cpu_mem_usage=True).eval()
    for dtype, name in DTYPES.items():
        if next(model.parameters()).dtype != dtype:
            model.to(dtype)  # inv_freq is already FP32, so this keeps it unchanged
        for key, ids in prompts.items():
            base.log(f"hf {name}: {key} cached")
            hf[dtype, key] = base.decode_hf(model, ids, True)
    return tokenizer, ours, hf


@pytest.mark.parametrize("prompt", base.PROMPTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=list(DTYPES.values()))
def test_paged_matches_dense_and_hf(runs, dtype, prompt):
    tokenizer, ours, hf = runs
    (dense_ids, dense_logits), (paged_ids, paged_logits), table = ours[dtype, prompt]
    hf_ids, hf_logits = hf[dtype, prompt]
    print(f"\n{dtype} block table {list(table)}: {tokenizer.decode(paged_ids[0, -base.NEW_TOKENS:])!r}")
    assert list(table) != list(range(table[0], table[0] + len(table))), "table is not scattered"
    assert torch.equal(paged_ids, dense_ids), "paged IDs differ from our dense cache"
    assert bitwise_equal(paged_logits, dense_logits), "paged logits not bitwise equal to dense"
    assert torch.equal(paged_ids, hf_ids), "paged IDs differ from HF cached"
    assert_close(paged_logits, hf_logits, TOL[dtype])
