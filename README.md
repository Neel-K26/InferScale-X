# InferScale-X

A small LLM inference engine in PyTorch, written to be understood and checked, not to replace vLLM.
Against Hugging Face, BF16 matched exactly on CPU, an NVIDIA L4 and an MI300X; FP32 matched on CPU but
exceeded the tolerance on both GPUs, with identical token IDs. The engine's speed has not been benchmarked.

![One decoder block on a cached step: RMSNorm, attention with RoPE and a KV cache, RMSNorm, MLP](docs/visuals/04_decoder.png)

## Scope

- Its own RMSNorm, RoPE, grouped-query attention, KV caches and decoder. Hugging Face's model code is never
  used as the implementation; it is the reference in tests.
- Loads Qwen2 checkpoints only (no RoPE scaling, no sliding window).
- Greedy decoding only; prompts in a batch must have equal length; no end-of-sequence stopping.
- Not a serving system: no scheduler, no batching of incoming requests, no HTTP API.

## What is in it

| Part | Code | Walkthrough |
|---|---|---|
| RMSNorm | [`norm.py`](src/engine/norm.py) | [01](docs/walkthrough/01_norm.md) |
| RoPE and causal grouped-query attention | [`attention.py`](src/engine/attention.py) | [02](docs/walkthrough/02_attention.md) |
| KV cache (concatenating) | [`kv_cache.py`](src/engine/kv_cache.py) | [03](docs/walkthrough/03_kv_cache.md) |
| Decoder block | [`decoder.py`](src/engine/decoder.py) | [04](docs/walkthrough/04_decoder.md) |
| Model and greedy decoding | [`model.py`](src/engine/model.py) | [05](docs/walkthrough/05_model.md) |
| Qwen2 checkpoint loader | [`loader.py`](src/engine/loader.py) | [06](docs/walkthrough/06_loader.md) |
| Paged KV block allocator | [`block_allocator.py`](src/engine/block_allocator.py) | [07](docs/walkthrough/07_block_allocator.md) |
| Paged KV cache | [`paged_kv_cache.py`](src/engine/paged_kv_cache.py) | [08](docs/walkthrough/08_paged_kv_cache.md) |

![RoPE rotating two pairs of a head vector, and the causal mask with a cache offset](docs/visuals/02_attention.png)

## Verification against Hugging Face

Qwen2.5-0.5B, 3 prompts (English, code, Chinese), 32 greedy tokens, with and without the cache where the
test has both. **Pass** means identical token IDs, and logits exactly equal in BF16 or within
`atol = rtol = 1e-5` in FP32.

| Run | BF16 | FP32 |
|---|---|---|
| CPU, dense cache | 3 of 3 pass | 3 of 3 pass |
| CPU, paged cache | 3 of 3 pass | 3 of 3 pass |
| NVIDIA L4, dense cache | 3 of 3 pass | **0 of 3 pass**; token IDs match |
| MI300X (VF), dense cache | 3 of 3 pass | **0 of 3 pass**; token IDs match |

The FP32 failures are logit differences; the largest were 3.719e-05 on the L4 and 3.910e-05 on the MI300X.
The tolerance was not changed. The paged cache has never been run on a GPU. Versions and per-case results:
[earlier cloud runs](docs/results/engine_vs_hf.md), [MI300X](docs/results/mi300x_session1/c1_engine_check.md).

## The paged KV cache

Keys and values live in fixed-size blocks; a block table per sequence says which, in order. Before attention
the blocks are gathered back into one contiguous tensor, so there is **no fused kernel**, there is more
copying than with the concatenating cache, and the gather cost has not been measured. On CPU its logits are
asserted bitwise equal to the concatenating cache's ([test](tests/test_qwen_paged.py)).

![Blocks scattered in the pool being gathered in block-table order](docs/visuals/08_paged_kv_cache.png)

## Allocator study

A simulation of block bookkeeping on an **invented workload**: no tensors, no model, no timings.
Requests arrive, grow one token per step and finish; one that cannot get a block is evicted and starts over.
"Headroom" is the share of the pool that admission keeps free. Completed requests:

| Headroom | Paged, block 1 | Paged, block 16 | Contiguous, 256 reserved |
|---|---|---|---|
| 0% | 131.4 | 619.0 | 867.6 |
| 5% | 1,917.4 | 1,795.0 | 813.0 |

- **With no headroom the contiguous baseline completed the most**: 867.6, against at most 619.0 for paged.
- At 5, 10 and 20% headroom every paged block size completed more than the baseline did at any headroom.
- Best tested paged setting: block 1 at 5%, 1,917.4 requests and 70.98 tokens per step, against the
  baseline's best of 867.6 and 32.06.

**Limits:** one length distribution, one pool size, one admission and eviction policy, five seeds with means
only. Block-table memory and the cost of reading scattered blocks are not measured, so this is not a case for
one-slot blocks. The baseline reserves the maximum length for every request; a smarter contiguous allocator
would waste less. Full table: [allocator_study.md](docs/results/allocator_study.md).

![Block tables for a few sequences, and completed requests, goodput, evictions and fragmentation by headroom](docs/visuals/07_block_allocator.png)

## MI300X results

These measure **vLLM 0.27.1**, not this engine (except the verification row above). Pre-registered, then run
on **a single virtualised MI300X (VF)** with an **invented workload** and prefix caching off.
Details, tables and sources: **[docs/mi300x_results.md](docs/mi300x_results.md)**.

| Question | Result |
|---|---|
| vLLM baseline, Qwen2.5-7B, output tokens/s | 227.0 at concurrency 1; 9,488.6 at concurrency 64 |
| AITER on vs off | No clear difference at any concurrency |
| Batch-1 decode, predicted from memory bandwidth vs measured (tokens/s) | 278.0 predicted from measured copy bandwidth; 229.3 measured |
| FP8 vs BF16 batch-1 decode speedup | 1.065x measured; the prediction of 1.856x was not met |
| FP8 output tokens vs BF16 | 4 or 5 of 64 prompts identical for all 128 tokens |

- Attention ran on `ROCM_ATTN` in every launch. The only AITER use the server logs show is RMSNorm.
- The FP8 runs are **not comparable** with the other numbers: both of their arms returned token IDs.
- Token agreement is **descriptive only and says nothing about answer quality**.
- No claim is made about the cause of any gap, and no profiling was done.

## Study guide

**1 of 10 lessons written (RMSNorm, as a pilot).** A lesson walks through one part of the engine in steps, with
values computed by the real code: read it as [Markdown](docs/guide/rmsnorm.md), or step through it in the page.

To open the page, clone the repository and open [`docs/guide/site/index.html`](docs/guide/site/index.html) in a
browser. It needs no server and makes no network requests. It has been checked in Chrome only.

A link to a hosted copy will be added after deployment; there is none yet.

## How to run the tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest
```

The default run is CPU only and downloads no model weights: it builds tiny random models. Tests marked `slow`
are excluded. They load real Qwen2.5-0.5B weights, so run them one file at a time on a machine with plenty of
memory, not on a small laptop:

```bash
.venv/bin/python -m scripts.download_qwen                       # about 1 GB
.venv/bin/python -m pytest tests/test_qwen.py -m slow -v -s     # also tests/test_qwen_paged.py
```

`tests/test_qwen_cuda.py` additionally needs a CUDA or ROCm build of PyTorch.

## Not done

- No fused paged attention kernel.
- Real-weight verification uses 3 prompts only.
- No answer-quality evaluation of FP8.
- No profiling yet.
- The serving and allocator workloads are invented, not real traffic.
- One GPU: nothing multi-GPU or distributed.
- No sampling, end-of-sequence stopping, padding or unequal-length batches.
- The paged cache has not run on a GPU, and the engine has not been benchmarked.

License: MIT
