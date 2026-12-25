# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow [SemVer](https://semver.org/);
before 1.0 anything may change.

## [Unreleased]

### Docs
- `docs/fp8_path_audit.md`: what the C6 server logs and launch commands show about the FP8 run, and what they do not.

### Study guide
- Lesson 2 (RoPE): eight steps run on the engine's `rope_tables` and `apply_rope`, with a break-it exercise (interleaved angles)
  whose failing tests are checked by running them. The build helpers moved to `scripts/guide/core.py`.
- Lesson 3 (GQA attention): eight steps run on `causal_gqa_attention`, including the cache size of the 24-layer, 2-KV-head model
  (100,663,296 bytes at batch 8 and 1,024 tokens) and the causal mask with a cache offset. Its break-it exercise (`repeat` instead
  of `repeat_interleave`) fails 24 of 94 tests in `tests/test_attention.py`, all in the grouped case.

## [0.1.0] - 2026-12-25

First release.

### Engine (`src/engine/`)
- RMSNorm (Hugging Face's rounding order), RoPE and causal grouped-query attention.
- Concatenating (dense) KV cache and a gather-based paged KV cache with a block allocator.
- Llama-style decoder block and model, greedy decoding with and without the cache.
- Loader for single-file Qwen2 checkpoints (Qwen2.5-0.5B checked).

### Verification
- Qwen2.5-0.5B against Hugging Face, 3 prompts and 32 greedy tokens: BF16 logits exactly equal on CPU, an NVIDIA L4 and
  an MI300X (VF). FP32 passes on CPU and misses the 1e-5 tolerance on both GPUs, with identical token IDs.
- 962 CPU tests, each against an independent reference (float64 or Hugging Face); 18 `slow` real-weight tests.

### Studies and results
- Block-allocator simulation on an invented workload (`docs/results/allocator_study.md`).
- Pre-registered vLLM 0.27.1 study of Qwen2.5-7B on one MI300X (VF): baseline, AITER on/off, power, predicted vs measured
  batch-1 decode, FP8 vs BF16. Sanitised result files in `docs/results/`; write-up generated into
  `docs/mi300x_results.md`. This measures vLLM, not this engine.

### Documentation
- Line-by-line walkthroughs and a figure for each module.
- Study guide pilot: one lesson (RMSNorm) as Markdown and as an offline page; nine lessons not written.
- README with results, quickstart, limitations and a disclosure that Claude Code was used.
- Companion blog post on the AMD Developer Community: <https://devcommunity.amd.com/t/from-an-iit-bombay-vllm-meetup-to-an-amd-mi300x-building-a-small-llm-inference-engine/10868>.

### Tooling
- `pip install -e .` now installs the dependencies and an importable `src` package (it installed neither before).
- Makefile (`install`, `test`, `lint`, `guide`), ruff with correctness rules only, GitHub Actions workflow for lint and
  CPU tests (not yet run on GitHub at the time of the release commit).
- MIT license.

### Known issues
- The paged cache has never run on a GPU; the engine has not been benchmarked; decoding is greedy only.
- Session 1's engine-check header recorded transformers 5.15.0; the tests ran with 5.24.1 (noted in
  `docs/mi300x_results.md`).
