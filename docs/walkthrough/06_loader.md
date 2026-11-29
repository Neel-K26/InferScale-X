# 06: Loading Qwen2.5-0.5B

Covers the new code: `src/engine/loader.py`, the QKV bias and tied-embedding changes, and
`scripts/download_qwen.py`. Line numbers match the files as written. Figure:
[`06_loader.png`](../visuals/06_loader.png), made by [`06_loader.py`](../visuals/06_loader.py).

**Idea.** A checkpoint is a set of named tensors plus a `config.json`. If our module names and
shapes match, loading means translating the config and attaching each tensor by name.

## What this checkpoint needs

| Feature | Evidence |
|---|---|
| q/k/v biases | `model.safetensors` has `.bias` tensors for q, k and v, and none for `o_proj` or the MLP. |
| Tied embeddings | `tie_word_embeddings` is true, and no `lm_head.weight` is stored. |

Sizes: vocab 151936, hidden 896, intermediate 4864, 24 layers, `H=14`, `K=2`, `d=64`,
`theta=1e6`, `eps=1e-6`, BF16.

## `loader.py`: setup (lines 1–10)

| Line | Code | What and why |
|---|---|---|
| 1 | docstring | Scope: a local Qwen2 checkpoint. |
| 3–4 | `json`, `Path` | Read the config and join paths. |
| 6–7 | `torch`, `load_file` | `load_file` reads safetensors, a format that holds only tensor data and a JSON header. |
| 9–10 | our config and model | No HF model code. |

## `config_from_hf` (lines 13–38)

| Line | Code | What and why |
|---|---|---|
| 13–14 | signature | Takes the parsed JSON, so it can be tested without files. |
| 15–16 | `model_type` | Only `qwen2`. Another family could load by name but compute something different. |
| 17–18 | activation | Our MLP only does SiLU. |
| 19–20 | sliding window | Our mask has no window. This checkpoint has the key set to false. |
| 21–22 | `rope = ...` | RoPE settings appear in two layouts: top-level `rope_theta` (this file) or a `rope_parameters` dict (newer transformers). |
| 23–24 | RoPE scaling | Only default RoPE is implemented. |
| 25–31 | sizes | HF names translated to ours. |
| 32 | `head_dim` | Taken from the config if present, otherwise `896 // 14 = 64`. |
| 33–34 | `rms_eps`, `rope_theta` | Both differ from our tiny-model defaults, so they must come from the file. |
| 35–36 | `qkv_bias=True` | There is no such key in this `config.json`. HF's `Qwen2Attention` always creates the three biases. |
| 37 | tying | Read from the file. |

## `load_model` (lines 41–62)

| Line | Code | What and why |
|---|---|---|
| 41–47 | signature, docstring | Returns the model in the stored dtype, BF16 here. Single-file checkpoints only. |
| 48–49 | read config | Parse, then translate. |
| 50–51 | `with torch.device("meta")` | Parameters get shapes and no memory, so no 494M random FP32 values are allocated only to be thrown away. |
| 53 | `load_file(...)` | With this safetensors version's default `mmap` backend, tensors are backed by the file. Pages are read when first used, and the OS can drop and re-read them. |
| 54 | strip `model.` | `model.layers.0…` → `layers.0…`; every other part of the name already matches. |
| 55 | tied? | Only then does the head need filling in. |
| 56–57 | stored head check | A tied config with a separate stored head is contradictory; picking one silently could be wrong. |
| 58 | `weights["lm_head.weight"] = ...` | Same tensor, `(151936, 896)`. No copy. |
| 59–60 | `load_state_dict(..., strict=True, assign=True)` | `strict` fails on any missing or unexpected name; wrong shapes also fail. `assign` makes the loaded tensors the parameters instead of copying into existing ones (there is no storage to copy into). |
| 61 | `model.tie_weights()` | `assign=True` makes two parameter objects. Tying again makes them one, so a later `.to(dtype)` converts the matrix once and they stay shared. |
| 62 | `return model.eval()` | Evaluation mode, the usual state for inference. |

## Changes to the engine

| File and lines | Code | What and why |
|---|---|---|
| `decoder.py` 31–32 | two config flags | Off by default, so the tiny Llama model is unchanged. |
| `decoder.py` 53–56 | `bias=bias` on q, k, v | `q = x·W_qᵀ + b_q`. Bias shapes: q `(896,)`, k and v `(128,)`. `o_proj` (line 57) stays without one. |
| `model.py` 21, 24–27 | `tie_weights` | One `(vocab, hidden)` matrix both maps token IDs to vectors and vectors to logits. |
| `model.py` 31–32 | skip init on `meta` | Nothing to initialise. |
| `model.py` 38–39 | zero biases | Keeps random models dependent only on `seed`. Loading replaces them. |

Tying saves 151936 × 896 × 2 bytes ≈ 272 MB in BF16, and twice that in FP32.

## Memory

The file holds 988 MB of BF16 weights; the same weights in FP32 take about 1.98 GB. Converting
BF16 to FP32 is exact, but allocates new memory: the weights are then no longer file-backed.

## `scripts/download_qwen.py`

| Lines | What and why |
|---|---|
| 1–4 | Says it is the only code that downloads, and how to run it. |
| 6–9 | Standard library and the HF Hub client. |
| 11–15 | The repo, a **pinned revision** so results can be repeated, the seven files needed, and the free space required. |
| 18–23 | `local_snapshot` returns the folder only if **every** file is cached, and never uses the network. The slow test uses it to decide whether to skip. |
| 26–28 | When run as a script: if everything is cached, it prints the path and stops. |
| 29–34 | Otherwise it refuses to start without enough free space, then downloads only the listed files. |

## Running the real-weight comparison

`tests/test_qwen.py` is marked `slow` and left out of the default `pytest` run.

- It never holds our model and HF's together, and loads each once per run.
- `transformers` 5 accepts `low_cpu_mem_usage` but discards it; its normal loading is already the
  low-memory path.
- It calls `.to()` only when the dtype really changes: `.to(torch.bfloat16)` on a loaded HF model
  would round its FP32 `inv_freq` buffer.
- It skips a dtype without enough available memory, stops if memory falls below 1.5 GB between
  decoding steps, and logs to `results/raw/qwen_run.log`.
- The memory checks can't act during loading, conversion or a single forward call.
