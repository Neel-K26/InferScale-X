# InferScale-X

[![CI](https://github.com/Neel-K26/InferScale-X/actions/workflows/ci.yml/badge.svg)](https://github.com/Neel-K26/InferScale-X/actions/workflows/ci.yml)

## What it is

A small LLM inference engine in PyTorch, written to be understood and checked, not to replace vLLM. It has its own
RMSNorm, RoPE, grouped-query attention, KV caches (dense and paged) and decoder, loads Qwen2 checkpoints, and decodes
greedily. Hugging Face's model code is never used as the implementation; it is the reference in tests.

The repository also holds a pre-registered serving study of **vLLM** on one MI300X (not of this engine), a block-allocator
simulation, a line-by-line walkthrough of every module, and a step-through study guide (two of ten lessons so far).

The story behind it is told in the AMD Developer Community blog post
[From an IIT Bombay vLLM meetup to an AMD MI300X: building a small LLM inference engine](https://devcommunity.amd.com/t/from-an-iit-bombay-vllm-meetup-to-an-amd-mi300x-building-a-small-llm-inference-engine/10868).

![One decoder block on a cached step: RMSNorm, attention with RoPE and a KV cache, RMSNorm, MLP](docs/visuals/04_decoder.png)

## Verified results

Qwen2.5-0.5B, 3 prompts (English, code, Chinese), 32 greedy tokens, with and without the cache where the
test has both. **Pass** means identical token IDs, and logits exactly equal in BF16 or within
`atol = rtol = 1e-5` in FP32.

| Run | BF16 | FP32 |
|---|---|---|
| CPU, dense cache | 3 of 3 pass | 3 of 3 pass |
| CPU, paged cache | 3 of 3 pass | 3 of 3 pass |
| NVIDIA L4, dense cache | 3 of 3 pass | **0 of 3 pass**; token IDs match |
| MI300X (VF), dense cache | 3 of 3 pass | **0 of 3 pass**; token IDs match |

BF16 logits are identical to Hugging Face's on the CPU, the NVIDIA L4 and the AMD MI300X. FP32 matched on CPU but
exceeded the tolerance on both GPUs, with identical token IDs; the largest logit differences were 3.719e-05 on the
L4 and 3.910e-05 on the MI300X. The tolerance was not changed. The paged cache has never been run on a GPU.
Versions and per-case results: [earlier cloud runs](docs/results/engine_vs_hf.md),
[MI300X](docs/results/mi300x_session1/c1_engine_check.md).

Test suite: 976 tests pass on CPU with `make test`. A further 18 are marked `slow`, load real Qwen2.5-0.5B weights and
are excluded by default; they produced the table above on the owner's cloud machines.

## Quickstart

Python 3.12 or newer (the CPU suite was run on 3.14.4; the real-weight runs used 3.12.3). The default run is CPU only and
downloads no model weights.

```bash
git clone https://github.com/Neel-K26/InferScale-X.git
cd InferScale-X
make install          # virtualenv, pinned requirements (CPU PyTorch), editable install
make test             # the CPU test suite
make lint             # ruff, correctness rules only
```

Without `make`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest
```

A tiny model with random weights (the tokens mean nothing; this only shows the call):

```python
import torch
from src.engine.decoder import ModelConfig
from src.engine.model import LlamaModel, greedy_decode

model = LlamaModel(ModelConfig(), seed=0).eval()
prompt = torch.tensor([[1, 2, 3, 4]])                  # (batch, prompt_len) token IDs
print(greedy_decode(model, prompt, max_new_tokens=8))  # the prompt followed by 8 greedy tokens
```

Real weights: `load_model(directory)` in [`loader.py`](src/engine/loader.py) reads a Qwen2 checkpoint. To rerun the
real-weight tests, use a machine with plenty of memory, not a small laptop, and run one file at a time:

```bash
.venv/bin/python -m scripts.download_qwen                       # about 1 GB
.venv/bin/python -m pytest tests/test_qwen.py -m slow -v -s     # also tests/test_qwen_paged.py
```

`tests/test_qwen_cuda.py` additionally needs a CUDA or ROCm build of PyTorch.

## Repo layout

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

| Path | Contents |
|---|---|
| `src/engine/` | The engine (table above) |
| `tests/` | One test file per module, plus tests of the docs, results and tooling |
| `docs/walkthrough/` | Line-by-line walkthroughs, with tensor shapes |
| `docs/visuals/` | Scripts and figures, one per module |
| `docs/results/` | Sanitised result files; every number in this README comes from here |
| `docs/mi300x_results.md` | The MI300X write-up, generated from `docs/results/` |
| `docs/guide/` | Study guide: generated Markdown and the offline page |
| `scripts/` | MI300X session scripts, the results and guide generators, the allocator simulation, the weight downloader |
| `.github/workflows/ci.yml`, `Makefile`, `CHANGELOG.md` | CI (lint and CPU tests), shortcuts, release notes |

![RoPE rotating two pairs of a head vector, and the causal mask with a cache offset](docs/visuals/02_attention.png)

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

## MI300X measurements

These measure **vLLM 0.27.1 serving Qwen2.5-7B**, not this engine (the only engine result from this machine is the
verification row above). Pre-registered, then run on **a single virtualised MI300X (VF)** with an **invented
workload** and prefix caching off. Details, tables and sources: **[docs/mi300x_results.md](docs/mi300x_results.md)**.

| Question | Result |
|---|---|
| vLLM baseline, Qwen2.5-7B, output tokens/s | 227.0 at concurrency 1; 9,488.6 at concurrency 64 |
| AITER on vs off | No clear difference at any concurrency |
| Batch-1 decode, predicted from memory bandwidth vs measured (tokens/s) | 278.0 predicted from measured copy bandwidth; 229.3 measured |
| FP8 vs BF16 batch-1 decode speedup | 1.065x measured; the prediction of 1.856x was not met |
| FP8 output tokens vs BF16 | 4 or 5 of 64 prompts identical for all 128 tokens |

- The FP8 runs are **not comparable** with the other numbers: both of their arms returned token IDs.
- Token agreement is **descriptive only and says nothing about answer quality**.
- No claim is made about the cause of any gap, and no profiling was done.

## AITER on and off

The C3 comparison launched vLLM with `VLLM_ROCM_USE_AITER` set to 1 and to 0 and compared whole-server throughput
and time to first token. It found no clear difference at any concurrency. That is a statement about the whole server
on this workload, not about any one kernel.

- **The switch did change non-attention operations.** With it on, the server logs show vLLM's priority list put `aiter`
  first for `rms_norm` and `fused_add_rms_norm`, and the modules `module_aiter_core` and `module_rmsnorm_quant` were
  imported. With it off, or in the baseline, the list shows `native` only. The logs do not show which kernel ran on any
  call, so the import of the RMSNorm-plus-quantisation module is the only trace of quantisation fusion, and it is not
  evidence that one was used ([log extract](docs/results/mi300x_session1/aiter_rmsnorm_log_lines.md)).
- **Attention was `ROCM_ATTN` in all five launches**, AITER on or off. C3 therefore does not compare attention kernels,
  and AITER's attention backend was not tested.
- vLLM [PR #74310](https://github.com/vllm-project/vllm/pull/74310), which would rank `ROCM_AITER_FA` above `ROCM_ATTN`
  when `VLLM_ROCM_USE_AITER=1` on CDNA 3 and 4, was still open when this was checked on 2026-12-25. We have not tested
  that backend.

## Known limitations

- The **paged KV cache has never been run on a GPU**. It gathers blocks back into one contiguous tensor before
  attention: there is no fused kernel, there is more copying than with the concatenating cache, and the gather cost
  has not been measured. On CPU its logits are asserted bitwise equal to the concatenating cache's
  ([test](tests/test_qwen_paged.py)).
- **The engine has not been benchmarked.** No speed claim is made about it.
- **Greedy decoding only**: no sampling and no end-of-sequence stopping.
- **Dense (concatenating) and gather-based paged KV caches only.**
- Prompts in a batch must have equal length; no padding. Not a serving system: no scheduler, no batching of incoming
  requests, no HTTP API.
- Loads Qwen2 checkpoints only (no RoPE scaling, no sliding window); single-file checkpoints only.
- Real-weight verification uses 3 prompts. FP32 does not meet the tolerance on the two GPUs tested.
- No answer-quality evaluation of FP8. One GPU: nothing multi-GPU or distributed.
- The serving and allocator workloads are invented, not real traffic.

![Blocks scattered in the pool being gathered in block-table order](docs/visuals/08_paged_kv_cache.png)

## How it was built

Most of the code, tests and documentation were written with **Claude Code** (Anthropic's coding assistant); commits
written with it carry a `Co-Authored-By` trailer. The working rules are in [`CLAUDE.md`](CLAUDE.md): the design of each
module (shapes, data flow, edge cases) is proposed and approved before code is written; each module ships with tests
against an independent reference (float64 or Hugging Face) with stated tolerances; benchmarks are labelled with exact
hardware and software versions; real weights and heavy runs are never done on the laptop, only in the cloud by the
owner. Read the code as written by an AI assistant under human direction: what backs it is the tests and the result
files, not who typed it.

## Study guide

**3 of 10 lessons written (RMSNorm, RoPE, GQA attention).** A lesson walks through one part of the engine in steps, with
values computed by the real code: read it as [Markdown](docs/guide/rmsnorm.md), or step through it in the page.

To open the page, clone the repository and open [`docs/guide/site/index.html`](docs/guide/site/index.html) in a
browser. It needs no server and makes no network requests. It has been checked in Chrome only.

A hosted copy is at [inferscale-x-site.vercel.app](https://inferscale-x-site.vercel.app). On 2026-12-25 its page files were byte-identical to
`docs/guide/site/` as it was then; lessons added later appear there only after it is redeployed. On the hosted copy the lesson's links into the repository (the walkthrough and result files) do not work yet.

## License

MIT. See [`LICENSE`](LICENSE).
