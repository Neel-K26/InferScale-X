# FP8 path audit (C6: Qwen2.5-7B, vLLM 0.27.1, one MI300X VF)

A reader asked whether the FP8 run took the FP8 path on ROCm or quietly fell back to BF16. This file quotes what the raw server logs and launch commands of the C6 study say, and lists what they do not say. It states no cause for the measured speedup (1.065x measured against 1.856x predicted, [`mi300x_results.md`](mi300x_results.md), section C6).

**Where the raw files are.** There is no `results/mi300x/` directory. The files are under `results/raw/mi300x_c6_copy/mi300x_c6/c6_20261208T094619Z/`. `results/raw/` is git-ignored, so these raw files are **not in the public repository**; the quoted lines below are the evidence. Quotes are verbatim, each with its file and line number; a quote that starts or ends with `…` is a fragment of a longer line. File names are shortened to `server_c6_<launch>.log` in the same directory.

## 1. Files

In that directory, for each of the six launches `c6_bf16_1`, `c6_bf16_2`, `c6_bf16_3`, `c6_fp8_1`, `c6_fp8_2`, `c6_fp8_3`:

- `server_<launch>.log`: the vLLM server's output (424 to 479 lines)
- `serve_cmd_<launch>.txt`: the launch command
- also `startup_<launch>.json`, `startup_<launch>_lines.txt`, `vram_before_<launch>`, `c6_report.md` and `prediction_c6.json` (the last two are committed in sanitised form under `docs/results/mi300x_c6/`)

## 2. Launch commands

`serve_cmd_c6_bf16_1.txt`, line 1:

```
env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching
```

`serve_cmd_c6_fp8_1.txt`, line 1:

```
env HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo vllm serve /work/results/raw/_cache/models/qwen2.5-7b --served-model-name qwen7b --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port 8001 --seed 0 --no-enable-prefix-caching --quantization fp8
```

The commands of launches 2 and 3 are identical to those of launch 1 in the same arm. The FP8 command is the BF16 command with ` --quantization fp8` appended, and nothing else differs. Neither command has `--kv-cache-dtype`.

## 3. Quoted log lines

### 3.1 Quantization method

- `server_c6_bf16_1.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=None, quantization_config=None`…
- `server_c6_bf16_2.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=None, quantization_config=None`…
- `server_c6_bf16_3.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=None, quantization_config=None`…
- `server_c6_fp8_1.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=fp8, quantization_config=None`…
- `server_c6_fp8_2.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=fp8, quantization_config=None`…
- `server_c6_fp8_3.log:14`: …`dtype=torch.bfloat16, max_seq_len=2048`…`quantization=fp8, quantization_config=None`…

- `server_c6_fp8_1.log:19`: `(EngineCore pid=7636) INFO 12-08 09:49:01 [__init__.py:665] Selected ROCmFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod`
- `server_c6_fp8_2.log:19`: `(EngineCore pid=8610) INFO 12-08 09:53:45 [__init__.py:665] Selected ROCmFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod`
- `server_c6_fp8_3.log:19`: `(EngineCore pid=9421) INFO 12-08 09:58:04 [__init__.py:665] Selected ROCmFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod`

The BF16 logs have no `Selected …` line for a linear method.

### 3.2 Weights loaded

- `server_c6_bf16_1.log:31`: `(EngineCore pid=7230) INFO 12-08 09:46:54 [model_runner.py:329] Model loading took 14.27 GiB and 5.968910 seconds`
- `server_c6_bf16_2.log:31`: `(EngineCore pid=8205) INFO 12-08 09:51:38 [model_runner.py:329] Model loading took 14.27 GiB and 6.037070 seconds`
- `server_c6_bf16_3.log:31`: `(EngineCore pid=9016) INFO 12-08 09:55:57 [model_runner.py:329] Model loading took 14.27 GiB and 5.930714 seconds`
- `server_c6_fp8_1.log:86`: `(EngineCore pid=7636) INFO 12-08 09:49:07 [model_runner.py:329] Model loading took 8.16 GiB and 6.386179 seconds`
- `server_c6_fp8_2.log:86`: `(EngineCore pid=8610) INFO 12-08 09:53:51 [model_runner.py:329] Model loading took 8.16 GiB and 6.433335 seconds`
- `server_c6_fp8_3.log:86`: `(EngineCore pid=9421) INFO 12-08 09:58:10 [model_runner.py:329] Model loading took 8.16 GiB and 6.357271 seconds`

No line in any log prints the dtype of an individual weight tensor.

### 3.3 `kv_cache_dtype`

- `server_c6_bf16_1.log:14`: …`kv_cache_dtype=auto`…
- `server_c6_bf16_2.log:14`: …`kv_cache_dtype=auto`…
- `server_c6_bf16_3.log:14`: …`kv_cache_dtype=auto`…
- `server_c6_fp8_1.log:14`: …`kv_cache_dtype=auto`…
- `server_c6_fp8_2.log:14`: …`kv_cache_dtype=auto`…
- `server_c6_fp8_3.log:14`: …`kv_cache_dtype=auto`…

The same logs give the KV-cache capacity:

- `server_c6_bf16_1.log:38`: `(EngineCore pid=7230) INFO 12-08 09:46:58 [gpu_worker.py:563] Available KV cache memory: 159.96 GiB`  
  `server_c6_bf16_1.log:39`: `(EngineCore pid=7230) INFO 12-08 09:46:58 [kv_cache_utils.py:2235] GPU KV cache size: 2,995,168 tokens`  
  arithmetic: 159.96 GiB / 2,995,168 tokens = 57,344 bytes per token
- `server_c6_bf16_2.log:38`: `(EngineCore pid=8205) INFO 12-08 09:51:42 [gpu_worker.py:563] Available KV cache memory: 159.96 GiB`  
  `server_c6_bf16_2.log:39`: `(EngineCore pid=8205) INFO 12-08 09:51:42 [kv_cache_utils.py:2235] GPU KV cache size: 2,995,168 tokens`  
  arithmetic: 159.96 GiB / 2,995,168 tokens = 57,344 bytes per token
- `server_c6_bf16_3.log:38`: `(EngineCore pid=9016) INFO 12-08 09:56:01 [gpu_worker.py:563] Available KV cache memory: 159.96 GiB`  
  `server_c6_bf16_3.log:39`: `(EngineCore pid=9016) INFO 12-08 09:56:01 [kv_cache_utils.py:2235] GPU KV cache size: 2,995,168 tokens`  
  arithmetic: 159.96 GiB / 2,995,168 tokens = 57,344 bytes per token
- `server_c6_fp8_1.log:94`: `(EngineCore pid=7636) INFO 12-08 09:49:27 [gpu_worker.py:563] Available KV cache memory: 164.96 GiB`  
  `server_c6_fp8_1.log:95`: `(EngineCore pid=7636) INFO 12-08 09:49:27 [kv_cache_utils.py:2235] GPU KV cache size: 3,088,800 tokens`  
  arithmetic: 164.96 GiB / 3,088,800 tokens = 57,344 bytes per token
- `server_c6_fp8_2.log:93`: `(EngineCore pid=8610) INFO 12-08 09:53:57 [gpu_worker.py:563] Available KV cache memory: 166.08 GiB`  
  `server_c6_fp8_2.log:94`: `(EngineCore pid=8610) INFO 12-08 09:53:57 [kv_cache_utils.py:2235] GPU KV cache size: 3,109,856 tokens`  
  arithmetic: 166.08 GiB / 3,109,856 tokens = 57,343 bytes per token
- `server_c6_fp8_3.log:93`: `(EngineCore pid=9421) INFO 12-08 09:58:16 [gpu_worker.py:563] Available KV cache memory: 166.08 GiB`  
  `server_c6_fp8_3.log:94`: `(EngineCore pid=9421) INFO 12-08 09:58:16 [kv_cache_utils.py:2235] GPU KV cache size: 3,109,856 tokens`  
  arithmetic: 166.08 GiB / 3,109,856 tokens = 57,343 bytes per token

### 3.4 Attention backend

- `server_c6_bf16_1.log:19`: `(EngineCore pid=7230) INFO 12-08 09:46:48 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`
- `server_c6_bf16_2.log:19`: `(EngineCore pid=8205) INFO 12-08 09:51:33 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`
- `server_c6_bf16_3.log:19`: `(EngineCore pid=9016) INFO 12-08 09:55:52 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`
- `server_c6_fp8_1.log:20`: `(EngineCore pid=7636) INFO 12-08 09:49:01 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`
- `server_c6_fp8_2.log:20`: `(EngineCore pid=8610) INFO 12-08 09:53:45 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`
- `server_c6_fp8_3.log:20`: `(EngineCore pid=9421) INFO 12-08 09:58:04 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: ['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].`

### 3.5 Warnings, and searches for a fallback

Counts of lines containing each term, case-insensitive, in each of the six logs:

| term | bf16_1 | bf16_2 | bf16_3 | fp8_1 | fp8_2 | fp8_3 |
|---|---|---|---|---|---|---|
| `fnuz` | 0 | 0 | 0 | 0 | 0 | 0 |
| `falling back` | 0 | 0 | 0 | 0 | 0 | 0 |
| `fall back` | 0 | 0 | 0 | 0 | 0 | 0 |
| `fallback` | 0 | 0 | 0 | 0 | 0 | 0 |
| `e4m3` | 0 | 0 | 0 | 0 | 0 | 0 |
| `float8` | 0 | 0 | 0 | 0 | 0 | 0 |
| `error` | 0 | 0 | 0 | 0 | 0 | 0 |
| `traceback` | 0 | 0 | 0 | 0 | 0 | 0 |

`dtype` occurs in these logs only in the argument echo and the engine config line quoted in 3.1 and 3.3. `fp8` and `quant` occur in the FP8 logs only in the argument echo (line 7), the config line (14), the `Selected …` line (19), and as part of the word `TURBOQUANT` in the attention-backend line of both arms (3.4); in the BF16 logs only in that `TURBOQUANT` line and as `quantization=None` in the config line.

`WARNING` lines in `server_c6_fp8_1.log` that `server_c6_bf16_1.log` does not have (ignoring time stamps and process IDs): 54 lines from `layerwise.py:210`, at lines 25 to 81. The first and the last, cut after 230 characters:

- `server_c6_fp8_1.log:25`: `(EngineCore pid=7636) WARNING 12-08 09:49:02 [layerwise.py:210] Allocating 0.0 MB of device memory to buffers to load ['QKVParallelLinear', 'QKVParallelLinear'] layers. This extra memory usage can be avoided by ordering weights by`…
- `server_c6_fp8_1.log:81`: `(EngineCore pid=7636) WARNING 12-08 09:49:06 [layerwise.py:210] Allocating 0.5 MB of device memory to buffers to load ['QKVParallelLinear', 'QKVParallelLinear', 'QKVParallelLinear', 'QKVParallelLinear', 'QKVParallelLinear', 'QKVPa`…

The FP8 launches 2 and 3 have the same warning at the same count: fp8_2: 54, fp8_3: 54.

Warnings both arms print, in launch 1 (shutdown lines left out):

- `server_c6_bf16_1.log:12`: `(APIServer pid=7135) WARNING 12-08 09:46:42 [rocm.py:123] Using CUDA_VISIBLE_DEVICES on ROCm is deprecated and support will be removed in vLLM v0.26.0. Please use HIP_VISIBLE_DEVICES instead.`
- `server_c6_bf16_1.log:13`: `WARNING 12-08 09:46:43 [rocm.py:123] Using CUDA_VISIBLE_DEVICES on ROCm is deprecated and support will be removed in vLLM v0.26.0. Please use HIP_VISIBLE_DEVICES instead.`
- `server_c6_bf16_1.log:20`: `(EngineCore pid=7230) WARNING 12-08 09:46:48 [compilation.py:1347] Op 'sparse_attn_indexer' doesn't exist (or wasn't imported/registered), enabling with '+sparse_attn_indexer' has no effect`
- `server_c6_bf16_1.log:51`: `(APIServer pid=7135) WARNING 12-08 09:47:05 [model.py:1637] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'max_tokens': 2048}`. If this is not intended, please relaunch vLLM instance with `--generation-config `

### 3.6 Start-up time, for completeness

- `server_c6_bf16_1.log:47`: `(EngineCore pid=7230) INFO 12-08 09:47:04 [core.py:348] init engine (profile, create kv cache, warmup model) took 10.21 s (compilation: 2.43 s)`
- `server_c6_fp8_1.log:103`: `(EngineCore pid=7636) INFO 12-08 09:49:41 [core.py:348] init engine (profile, create kv cache, warmup model) took 33.80 s (compilation: 16.40 s)`

## 4. How the FP8 weights were produced

By online quantization, from the same BF16 model directory, through the `--quantization fp8` flag. The evidence: the FP8 command differs from the BF16 command only by that flag (section 2); both commands load the same path; the FP8 log names `Fp8PerTensorOnlineLinearMethod` (3.1); and the BF16 launch loads 14.27 GiB from that path (3.2), so the path holds BF16 weights. No pre-quantized FP8 checkpoint was used.

## 5. What else differs between the launches

In the launch command, nothing but `--quantization fp8`. In the logs, the differences that appear are: the `Selected …` line, the `layerwise.py` warnings, the model size (14.27 against 8.16 GiB), the KV-cache capacity (3.3) and a longer start-up (3.6). The launches alternated between the arms (`docs/mi300x_c6_fp8_plan.md`) and each started a fresh server. Both arms used the token-ID option of the load generator (`prediction_c6.json`, `workload`).

## 6. How the 1.856x prediction was computed

Sources: `docs/mi300x_c6_fp8_plan.md` (section "Predicted speedup"), `scripts/mi300x/c6.py` (`predict`), `docs/results/mi300x_c6/prediction_c6.json`.

> predicted speedup = BF16 bytes read per decoded token ÷ FP8 bytes read per decoded token  
> Context 100 tokens, KV cache in BF16, one embedding row; the same accounting as C5.  
> (`docs/mi300x_c6_fp8_plan.md`, lines 21 and 23)

In `predict`: the bytes of every `self_attn` and `mlp` weight are halved for FP8; the LM head, the embedding, biases and norm weights keep their BF16 size; the KV-cache term `layers × 2 × kv_heads × head_dim × 2 bytes × ctx` is the same in the numerator and the denominator, with `ctx = 100`. The result is 14,146,979,840 / 7,621,691,392 = 1.856. `prediction_c6.json` lists four assumptions to verify from the log: `quantization=fp8`; linear weights in the layers are FP8; LM head stays BF16; KV cache stays BF16.

Against the launch configuration and logs above:

| assumption | what the logs show |
|---|---|
| `quantization=fp8` | present in the engine config of all three FP8 launches (3.1) |
| linear weights are FP8, LM head BF16 | not printed. Model loading took 8.16 GiB; `prediction_c6.json` expects 8.108 GiB if only the layers' linear weights are FP8 and 7.600 GiB if the LM head is FP8 too (`expected_loaded_weights_GiB`). 8.16 is closer to the first |
| KV cache stays BF16 | the config says `kv_cache_dtype=auto` in both arms and there is no `--kv-cache-dtype` flag; the resolved dtype is not printed. The capacity lines give about 57,344 bytes per token in all six launches, which is the figure the prediction's KV term works out to for 2-byte elements (3.3) |
| context 100 tokens | not a launch setting. The launches set `--max-model-len 2048`, which is a limit. The prompt lengths are not in the logs |

The prediction counts bytes only; its formula has no term for anything else.

## What the logs do NOT show

- **Which kernel ran.** The one kernel line (`Selected ROCmFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod`) is a selection made at load time. No line shows which kernels executed during decoding, how long any took, or whether any call used another path. No profiling was done.
- **A fallback or its absence, beyond the absence of text.** No line contains `fallback`, `falling back` or `fall back`, and none contains `fnuz`, `e4m3` or `float8` (3.5). That is the absence of those words, not proof that no fallback occurred.
- **The FP8 format and scale layout.** No log line names the FP8 variant. The method name says per-tensor; nothing in the log says how activations were handled.
- **The dtype of any individual tensor.** Only the total loaded size is printed.
- **The LM head's dtype.** Only the total size is printed (see the table in section 6).
- **The resolved KV-cache dtype.** The config says `auto`; the resolved value is not printed.
- **What the `layerwise.py` warnings mean.** They are quoted in 3.5; the logs say nothing beyond their text.
- **The actual context length of the requests**, so whether `ctx = 100` matches the workload.
- **The cause of the gap between 1.065x and 1.856x.** None is stated or implied here.
