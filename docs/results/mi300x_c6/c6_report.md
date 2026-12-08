<!--
# run_id: c6_20261208T094619Z
# kernel: Linux 6.8.0-138-generic
# gpu_index: 0
# gpu_name: AMD Instinct MI300X VF
# commit: 7ce6ff232c5f00032b2fc7bc65002fce6dd46fd3
# branch: master
# dirty_files: 0
# image_tag: vllm/vllm-openai-rocm@sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7
# image_id: sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7
# image_repo_digests: ["vllm/vllm-openai-rocm@sha256:bb44b39aea26798cce43030a98bf48efd0322ca7147367db86e38b96bd80f0e7"]
# amd_smi: AMDSMI Tool: 26.5.0+2b22ab01 | AMDSMI Library version: 26.5.0 | ROCm version: 7.14.0 | amdgpu version: 6.19.14.31400000 | ionic version: N/A
# prompts_sha256: d7c1c01fa0ba72dd66377c5f34ae2f7afa3ab8d4e12aef01c6bca5b088195b9c
# python_container: 3.12.13
# torch_version: 2.11.0+gitd0c8b1f
# vllm_version: 0.27.1
# transformers_version: 5.15.0
# huggingface_hub_version: 1.27.0
# torch_hip: 7.2.53211
# rocm_container: 7.2.3
# workload: C6: requests=128 max_tokens=128 temperature=0 ignore_eos=true concurrencies='1 16' one run per launch, 3 launches per arm, prefix_caching=disabled, return_token_ids=true (NOT comparable with session 1)
# container_env: AITER_ROCM_ARCH=gfx942;gfx950 HIP_FORCE_DEV_KERNARG=1 HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=1 HSA_NO_SCRATCH_RECLAIM=1 PYTORCH_NVML_BASED_CUDA_CHECK=1 PYTORCH_ROCM_ARCH=gfx90a;gfx942;gfx950;gfx1100;gfx1101;gfx1200;gfx1201;gfx1150;gfx1151 ROCM_PATH=/opt/rocm 
-->

# C6: FP8 vs BF16 (Qwen2.5-7B, invented workload)

**Both arms use loadgen's token-ID option, so these absolute numbers are NOT comparable with session 1's tables.**

## Speed (median and min-max over launches; speedup = FP8 / BF16 of the medians)

| metric | concurrency | BF16 | FP8 | valid launches (BF16, FP8) | speedup |
|---|---|---|---|---|---|
| decode tok/s per request | 1 | 230.1 (229.9-230.7) | 245.2 (244.0-245.7) | 3, 3 | 1.065x |
| output tok/s | 1 | 228.0 (227.7-228.6) | 242.3 (241.2-242.7) | 3, 3 | 1.063x |
| output tok/s | 16 | 2767.5 (2753.4-2768.1) | 2884.8 (2875.8-2892.5) | 3, 3 | 1.042x |

**Predicted speedup (written before any server): 1.856x (primary)**; 1.999x if the LM head were FP8 too. Compare with the decode tok/s row. No claim about the cause of any gap.

## Agreement of greedy token IDs with BF16 launch 1 (descriptive only, NOT a quality measure)

| compared run | prompts identical for all 128 tokens | first divergence in bins 1, 2-8, 9-32, 33-64, 65-128 |
|---|---|---|
| FP8 launch 1 | 4/64 (6.2%) | 2, 8, 25, 16, 9 |
| FP8 launch 2 | 5/64 (7.8%) | 2, 8, 25, 17, 7 |
| FP8 launch 3 | 5/64 (7.8%) | 2, 8, 25, 17, 7 |
| BF16 launch 2 (control) | 64/64 (100.0%) | 0, 0, 0, 0, 0 |
| BF16 launch 3 (control) | 64/64 (100.0%) | 0, 0, 0, 0, 0 |

First differing position per prompt (p<prompt index>@<token position>):

- FP8 launch 1: p0@29, p1@116, p2@34, p3@28, p4@85, p5@109, p7@27, p8@4, p9@23, p10@9, p11@34, p12@24, p13@59, p14@12, p15@46, p17@1, p18@24, p19@5, p20@9, p21@1, p22@26, p23@25, p24@17, p25@84, p26@93, p27@61, p28@64, p29@7, p30@66, p31@12, p32@15, p33@48, p34@126, p35@54, p36@7, p37@62, p39@57, p40@36, p41@38, p42@120, p43@21, p44@103, p45@14, p46@37, p47@2, p48@5, p49@13, p50@6, p51@38, p53@24, p54@14, p55@23, p56@48, p57@23, p58@18, p59@32, p60@15, p61@15, p62@46, p63@2
- FP8 launch 2: p0@29, p2@34, p3@24, p4@53, p5@107, p7@27, p8@4, p9@23, p10@9, p11@34, p12@24, p13@59, p14@12, p15@46, p17@1, p18@24, p19@5, p20@9, p21@1, p22@26, p23@25, p24@17, p25@84, p26@93, p27@61, p28@64, p29@7, p30@66, p31@12, p32@15, p33@48, p34@126, p35@54, p36@7, p37@62, p39@57, p40@36, p41@38, p42@120, p43@21, p44@103, p45@14, p46@37, p47@2, p48@5, p49@13, p50@6, p51@38, p53@24, p54@14, p55@23, p56@48, p57@23, p58@18, p59@32, p60@15, p61@15, p62@46, p63@2
- FP8 launch 3: p0@17, p1@23, p2@34, p3@97, p4@53, p7@27, p8@4, p9@23, p10@9, p11@34, p12@24, p13@59, p14@12, p15@46, p17@1, p18@24, p19@5, p20@9, p21@1, p22@26, p23@25, p24@17, p25@84, p26@93, p27@61, p28@64, p29@7, p30@66, p31@12, p32@15, p33@48, p34@126, p35@54, p36@7, p37@62, p39@57, p40@36, p41@38, p42@120, p43@21, p44@103, p45@14, p46@37, p47@2, p48@5, p49@13, p50@6, p51@38, p53@24, p54@14, p55@23, p56@48, p57@23, p58@18, p59@32, p60@15, p61@15, p62@46, p63@2
- BF16 launch 2 (control): none
- BF16 launch 3 (control): none

## Checks from each server log

| launch | quantization | KV cache dtype | model loading GiB | attention backend |
|---|---|---|---|---|
| c6_bf16_1 | None | auto | 14.27 | ROCM_ATTN |
| c6_fp8_1 | fp8 | auto | 8.16 | ROCM_ATTN |
| c6_bf16_2 | None | auto | 14.27 | ROCM_ATTN |
| c6_fp8_2 | fp8 | auto | 8.16 | ROCM_ATTN |
| c6_bf16_3 | None | auto | 14.27 | ROCM_ATTN |
| c6_fp8_3 | fp8 | auto | 8.16 | ROCM_ATTN |

Expected loaded weights: BF16 14.19 GiB; FP8 8.11 GiB (primary) or 7.60 GiB (LM head too).

## Serve commands

- c6_bf16_1: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching`
- c6_fp8_1: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching --quantization fp8`
- c6_bf16_2: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching`
- c6_fp8_2: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching --quantization fp8`
- c6_bf16_3: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching`
- c6_fp8_3: `env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching --quantization fp8`
