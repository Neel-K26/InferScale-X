<!--
# run_id: 20261208T085444Z
# kernel: Linux 6.8.0-138-generic
# gpu_index: 0
# gpu_name: AMD Instinct MI300X VF
# commit: cc926bb03abe5f0f65d15596e9d4de5925cd73a1
# branch: master
# dirty_files: 0
# image_tag: vllm/vllm-openai-rocm@sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7
# image_id: sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7
# image_repo_digests: ["vllm/vllm-openai-rocm@sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7"]
# amd_smi: AMDSMI Tool: 26.5.0+2b22ab01 | AMDSMI Library version: 26.5.0 | ROCm version: 7.14.0 | amdgpu version: 6.19.14.31400000 | ionic version: N/A
# prompts_sha256: d7c1c01fa0ba72dd66377c5f34ae2f7afa3ab8d4e12aef01c6bca5b088195b9c
# workload: requests=128 max_tokens=128 temperature=0 ignore_eos=true concurrencies='1 4 16 64' repeats=3 prefix_caching=disabled(the fixed prompt set repeats)
# python_container: 3.12.13
# torch_version: 2.11.0+gitd0c8b1f
# vllm_version: 0.27.1
# transformers_version: 5.15.0
# huggingface_hub_version: 1.27.0
# torch_hip: 7.2.53211
# rocm_container: 7.2.3
# container_env: AITER_ROCM_ARCH=gfx942;gfx950 HIP_FORCE_DEV_KERNARG=1 HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=1 HSA_NO_SCRATCH_RECLAIM=1 PYTORCH_NVML_BASED_CUDA_CHECK=1 PYTORCH_ROCM_ARCH=gfx90a;gfx942;gfx950;gfx1100;gfx1101;gfx1200;gfx1201;gfx1150;gfx1151 ROCM_PATH=/opt/rocm 
# serve_cmd: see the per-label provenance table below (one server launch per label)
-->

# Session-1 summary

Synthetic fixed workload. Median (min-max) over valid repeats. Start-up time is NOT in any throughput figure.

## Provenance per label (from each run's own header)

| label | commit | dirty files | image id | serve command |
|---|---|---|---|---|
| aiter_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_rev_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_rev_off | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=0 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_rev_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| aiter_rev_on | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env VLLM_ROCM_USE_AITER=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| baseline | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| baseline | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| baseline | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |
| baseline | cc926bb03abe5f0f65d15596e9d4de5925cd73a1 | 0 | sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7 | `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching` |

## Attention backend selected in each launch (from its server log)

| label | backend | log line |
|---|---|---|
| aiter_off | ROCM_ATTN | `3333) INFO 12-08 09:07:38 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].` |
| aiter_on | ROCM_ATTN | `09:01:24 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_FA', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].` |
| aiter_rev_off | ROCM_ATTN | `4117) INFO 12-08 09:13:38 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].` |
| aiter_rev_on | ROCM_ATTN | `09:18:29 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_FA', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].` |
| baseline | ROCM_ATTN | `1497) INFO 12-08 08:55:16 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].` |

**aiter_on and aiter_off selected the SAME attention backend (ROCM_ATTN): this on/off comparison does not compare attention backends.**

**aiter_rev_on and aiter_rev_off selected the SAME attention backend (ROCM_ATTN): this on/off comparison does not compare attention backends.**

## C2/C3 per label and concurrency

| label | c | valid | output tok/s | median TTFT s | decode tok/s per request | mean W | J/output token | p99 TTFT s (exploratory) |
|---|---|---|---|---|---|---|---|---|
| aiter_off | 1 | 3/3 | 228.7 (228.7-228.7) | 0.010 (0.010-0.010) | 230.9 (230.9-231.0) | 715 (714-718) | 3.126 (3.121-3.139) | 0.011 (0.011-0.011) |
| aiter_off | 4 | 3/3 | 802.7 (802.2-803.3) | 0.016 (0.016-0.016) | 204.3 (204.0-204.3) | 730 (719-730) | 0.909 (0.896-0.910) | 0.020 (0.020-0.020) |
| aiter_off | 16 | 3/3 | 2770.9 (2761.4-2775.8) | 0.021 (0.021-0.025) | 177.6 (177.6-177.9) | 684 (680-686) | 0.246 (0.246-0.248) | 0.031 (0.031-0.032) |
| aiter_off | 64 | 3/3 | 9457.8 (9407.8-9475.7) | 0.060 (0.052-0.060) | 159.7 (159.4-160.2) | 748 (748-750) | 0.079 (0.079-0.080) | 0.089 (0.089-0.090) |
| aiter_on | 1 | 3/3 | 229.8 (229.8-230.0) | 0.010 (0.010-0.010) | 232.1 (232.0-232.3) | 725 (724-725) | 3.154 (3.148-3.155) | 0.012 (0.011-0.013) |
| aiter_on | 4 | 3/3 | 807.3 (807.0-807.9) | 0.016 (0.016-0.016) | 205.5 (205.4-205.7) | 735 (733-735) | 0.910 (0.908-0.911) | 0.020 (0.020-0.021) |
| aiter_on | 16 | 3/3 | 2786.3 (2785.2-2796.3) | 0.024 (0.023-0.027) | 179.5 (179.2-179.7) | 688 (662-696) | 0.247 (0.238-0.249) | 0.033 (0.031-0.035) |
| aiter_on | 64 | 3/3 | 9574.4 (9563.1-9585.5) | 0.052 (0.052-0.059) | 161.1 (161.0-161.5) | 718 (617-750) | 0.075 (0.064-0.078) | 0.088 (0.084-0.089) |
| aiter_rev_off | 1 | 3/3 | 227.1 (227.1-227.2) | 0.010 (0.010-0.010) | 229.4 (229.4-229.5) | 701 (698-702) | 3.087 (3.074-3.090) | 0.011 (0.011-0.012) |
| aiter_rev_off | 16 | 3/3 | 2768.0 (2757.6-2775.3) | 0.025 (0.024-0.026) | 178.1 (177.6-178.3) | 680 (678-684) | 0.246 (0.246-0.246) | 0.032 (0.031-0.032) |
| aiter_rev_on | 1 | 3/3 | 228.8 (228.8-228.8) | 0.010 (0.010-0.010) | 231.0 (231.0-231.0) | 715 (711-716) | 3.127 (3.109-3.128) | 0.011 (0.011-0.011) |
| aiter_rev_on | 16 | 3/3 | 2790.4 (2789.5-2798.0) | 0.022 (0.021-0.025) | 179.4 (179.2-179.6) | 685 (680-688) | 0.246 (0.244-0.246) | 0.033 (0.031-0.034) |
| baseline | 1 | 3/3 | 227.0 (227.0-227.4) | 0.010 (0.010-0.010) | 229.3 (229.2-229.5) | 706 (704-706) | 3.108 (3.099-3.111) | 0.011 (0.011-0.012) |
| baseline | 4 | 3/3 | 799.4 (799.1-799.8) | 0.016 (0.016-0.018) | 203.4 (203.3-204.2) | 725 (723-727) | 0.907 (0.904-0.909) | 0.020 (0.020-0.020) |
| baseline | 16 | 3/3 | 2753.4 (2749.9-2764.7) | 0.026 (0.023-0.026) | 177.2 (177.2-177.4) | 679 (679-682) | 0.247 (0.246-0.248) | 0.031 (0.031-0.035) |
| baseline | 64 | 3/3 | 9488.6 (9428.9-9488.9) | 0.052 (0.049-0.063) | 159.6 (159.5-160.2) | 743 (734-749) | 0.079 (0.077-0.079) | 0.089 (0.086-0.093) |

## C3 AITER on vs off

Ratio = ON / OFF of the medians. Rule: a difference only if the ratio is beyond 1.05 and the ranges do not overlap.

| c | throughput ON/OFF | median TTFT ON/OFF |
|---|---|---|
| 1 | 1.005: no clear difference | 1.002: no clear difference |
| 4 | 1.006: no clear difference | 1.024: no clear difference |
| 16 | 1.006: no clear difference | 1.155: no clear difference |
| 64 | 1.012: no clear difference | 0.872: no clear difference |

## Order check (reversed launch order, concurrency 1 and 16 only)

Ratio = ON / OFF of the medians. Rule: a difference only if the ratio is beyond 1.05 and the ranges do not overlap.

| c | throughput ON/OFF | median TTFT ON/OFF |
|---|---|---|
| 1 | 1.008: no clear difference | 0.964: no clear difference |
| 16 | 1.008: no clear difference | 0.892: no clear difference |

## C5 predicted vs measured batch-1 decode tokens/s (no claim about the cause)

Formula: tokens_per_s = BW / (W + K * ctx); W = 14,141,245,440 B; K = 57,344 B per context token; ctx = 100.
Measured = (output tokens - 1) / (last token time - first token time) per request at concurrency 1, median 229.3 (229.2-229.5).

| bandwidth figure | GB/s | predicted tok/s | measured tok/s | measured / predicted | gap tok/s |
|---|---|---|---|---|---|
| published_peak (NOT VERIFIED) | 5300 | 374.6 | 229.3 | 0.612 | -145.4 |
| measured_copy | 3933 | 278.0 | 229.3 | 0.825 | -48.7 |

The published-peak figure is not verified. Copy bandwidth counts reads and writes.

## Server start-up (logged separately, excluded from all throughput figures)

| label | cold start | seconds to ready |
|---|---|---|
| aiter_off | False | 36 |
| aiter_on | False | 51 |
| aiter_rev_off | False | 36 |
| aiter_rev_on | False | 36 |
| baseline | True | 41 |
