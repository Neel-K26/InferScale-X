# 04: Decoder block

A walkthrough of `src/engine/decoder.py`. Line numbers match the file as written. Figure:
[`04_decoder.png`](../visuals/04_decoder.png), made by [`04_decoder.py`](../visuals/04_decoder.py).

**Idea.** A Llama block has two sub-layers, attention and a feed-forward network. Each reads a
normalised copy of the stream and **adds** its result back:

```
h   = x + attention(norm1(x))
out = h + mlp(norm2(h))
```

## Setup (lines 1–30)

| Line | Code | What and why |
|---|---|---|
| 1–4 | docstring | HF-compatible names let one `state_dict` load into both implementations. |
| 6 | `dataclass` | For a small, readable config. |
| 8–10 | imports | `nn.Module`/`nn.Linear` hold parameters; `F.silu` is the activation. No HF code. |
| 12–13 | our modules | Attention (which includes RoPE) and RMSNorm. |
| 15 | `KV` | A cached pair. |
| 18–20 | `ModelConfig` | `frozen=True` stops accidental changes after layers are built. |
| 22–30 | fields | Vocabulary, widths, depth, `H=4`, `K=2`, `d=16`, norm epsilon and RoPE base. The defaults are tiny on purpose. `num_heads × head_dim` need not equal `hidden_size`, although it does by default. The config isn't validated; wrong head counts fail in attention. |

## `RMSNorm` (lines 33–42)

| Line | Code | What and why |
|---|---|---|
| 33–37 | class, constructor | A thin wrapper, so the weight is registered as a parameter. |
| 38 | `self.weight = nn.Parameter(torch.ones(size))` | `(hidden,)`, named like HF's. Starting at one means plain normalisation. |
| 39 | `self.eps = eps` | Kept for each call. |
| 41–42 | `forward` | Calls our `rms_norm`; the arithmetic is only there. |

## `SelfAttention` (lines 45–70)

| Line | Code | What and why |
|---|---|---|
| 45–50 | constructor | Stores `d`. |
| 51 | `hidden, d = ...` | Short names for the next lines. |
| 52 | `q_proj` | `hidden → H·d`. All layers use `bias=False`, like the Llama configuration tested. |
| 53–54 | `k_proj`, `v_proj` | `hidden → K·d`. Fewer KV heads than query heads is GQA. |
| 55 | `o_proj` | `H·d → hidden`: mixes the heads. |
| 57–59 | `forward` signature | `cos`/`sin` are passed in so the model builds them once for all layers. |
| 60 | `B, T, _ = x.shape` | `x` is `(B, T, hidden)`. |
| 62–63 | `split_heads` | `(B, T, heads·d)` → `view (B, T, heads, d)` → `transpose (B, heads, T, d)`. `-1` gives `H` for q and `K` for k and v. Neither step copies data. |
| 65–67 | projections | q `(B, H, T, d)`; k and v `(B, K, T, d)`. |
| 68 | attention | Rotates q and k, appends to the past, masks and attends. `out (B, H, T, d)`; `present_kv` two `(B, K, P+T, d)`. |
| 69 | `merged = out.transpose(1, 2).reshape(B, T, -1)` | `(B, T, H, d)` → `(B, T, H·d)`. Transpose first, so each token's heads are adjacent. With `T > 1`, `reshape` must copy because the `H` and `d` axes aren't adjacent in memory; with `T = 1` (and in this layout) it can return a view. |
| 70 | `return self.o_proj(merged), present_kv` | `(B, T, hidden)`, plus the new cache pair. |

## `MLP` (lines 73–84)

| Line | Code | What and why |
|---|---|---|
| 73–77 | class, constructor | SwiGLU: a gated feed-forward network. |
| 78–79 | `gate_proj`, `up_proj` | Two projections `hidden → intermediate`. |
| 80 | `down_proj` | `intermediate → hidden`. |
| 82–83 | `gated = F.silu(gate) * up` | `(B, T, intermediate)`. `silu(z) = z·sigmoid(z)`. One branch scales the other element by element. |
| 84 | `return self.down_proj(gated)` | `(B, T, hidden)`. It works on each position separately: only attention mixes tokens. |

## `DecoderLayer` (lines 87–103)

| Line | Code | What and why |
|---|---|---|
| 87–93 | class, sub-layers | `self_attn` and `mlp`, named as in HF. |
| 94–95 | two norms | Each branch has its own weights. |
| 97–99 | `forward` signature | Returns the new stream and the new cache pair. |
| 100 | attention branch | Normalise **before** attention (pre-norm). The norm's output feeds q, k and v. |
| 101 | `h = x + attended` | The residual adds to the **un-normalised** `x`. Not in place, so the caller's `x` is unchanged. |
| 102 | `h = h + self.mlp(self.post_attention_layernorm(h))` | The second branch reads the updated stream. |
| 103 | return | `(B, T, hidden)` and `present_kv`. The cache holds attention's keys and values only. |

## Tested against

HF's `LlamaDecoderLayer` (eager) with identical weights, over cached chunks: BF16 exact, FP32
`atol = rtol = 1e-5`.
