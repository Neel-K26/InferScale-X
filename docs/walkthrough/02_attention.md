# 02: RoPE and causal grouped-query attention

A walkthrough of `src/engine/attention.py`. Line numbers match the file as written; update this
document when the file changes. Figure: [`02_attention.png`](../visuals/02_attention.png), made by
[`02_attention.py`](../visuals/02_attention.py).

## Symbols

| Symbol | Meaning | Example |
|---|---|---|
| `B` | batch size | 2 |
| `H` | query heads | 8 |
| `K` | key/value heads, divides `H` | 2 |
| `G` | `H // K`, query heads sharing one KV head | 4 |
| `T` | new tokens in this call | 3 |
| `P` | cached (past) tokens | 5 |
| `S` | `P + T`, all keys visible to this call | 8 |
| `d` | size of one head, even | 16 |

## Module header (lines 1–9)

| Line | Code | What and why |
|---|---|---|
| 1–5 | module docstring | States the two promises: HF's arithmetic order (so BF16 can match bit for bit) and default RoPE only. |
| 7 | `import torch` | The only dependency. Attention is written out by hand, so SDPA and HF stay independent test references. |
| 9 | `_SUPPORTED_DTYPES` | FP32 and BF16, the two dtypes in the design. One constant keeps the checks consistent. |

## `rope_tables` (lines 12–31)

RoPE splits a head vector into `d/2` pairs and turns each pair by an angle proportional to the
token's position. This function builds the cos and sin of those angles.

| Line | Code | What and why |
|---|---|---|
| 12–14 | signature | `head_dim` is `d`; `theta` sets how quickly rotation speed falls from pair to pair. `dtype` is the dtype of the tensors that will be rotated. |
| 15–19 | docstring | Output is `(T, d)` for positions `(T,)`, or `(B, T, d)` for positions `(B, T)`. |
| 20–21 | dtype check | Rejects anything other than FP32 or BF16 with `TypeError`. |
| 22–23 | even check | Pairs need an even `d`. |
| 24–25 | rank check | Only `(T,)` and `(B, T)` produce the two table shapes `apply_rope` accepts. |
| 27 | `even_index = torch.arange(0, head_dim, 2, ...)` | `0, 2, …, d−2`, shape `(d/2,)`. Built in FP32 on the positions' device, so the next lines need no transfer. |
| 28 | `inv_freq = 1.0 / (theta ** (even_index / head_dim))` | Radians per position for pair `i`: `theta^(−2i/d)`. Pair 0 turns 1 rad per position; later pairs turn more slowly. The expression is written as HF writes it, because a mathematically equal form can round differently. Shape `(d/2,)`. |
| 29 | `angles = position_ids[..., None].float() * inv_freq` | `[..., None]` adds a last axis: `(..., T, 1) × (d/2,)` → `(..., T, d/2)`. Integers are exact in FP32 up to 2²⁴; the product is rounded, and that error grows in absolute size with the position. |
| 30 | `angles = torch.cat((angles, angles), dim=-1)` | `(..., T, d)`. Elements `i` and `i + d/2` form a pair, so both need the same angle. This is HF's half-split layout, not the interleaved layout `(0,1), (2,3), …`. HF-format weights assume the half-split one. |
| 31 | `return angles.cos().to(dtype), angles.sin().to(dtype)` | cos and sin are taken in FP32 and rounded to `dtype` only at the end. |

## `apply_rope` (lines 34–57)

| Line | Code | What and why |
|---|---|---|
| 34 | signature | Rotates one tensor; attention calls it once for `q` and once for `k`. |
| 35–39 | docstring | Records the accepted table shapes and the pairing rule. |
| 40–41 | `x` dtype check | FP32 or BF16 only. |
| 42–43 | table dtype check | Without it, PyTorch type promotion could silently change the precision of the result. |
| 44–45 | `x` shape check | Requires `(B, H, T, d)` with even `d`. |
| 46 | `B, _, T, d = x.shape` | The head count isn't needed: all heads use the same tables. For `k`, the second axis is `K`. |
| 47–51 | table shape check | Only exactly `(T, d)` or `(B, T, d)`, with cos and sin alike. This stops a `(1, d)` table from broadcasting over all `T` positions. It also rejects `(1, T, d)` when `B > 1`: pass `cos[0]` for shared tables. |
| 53–54 | `cos, sin = cos[:, None], sin[:, None]` | `(B, T, d)` → `(B, 1, T, d)`, so the new axis broadcasts over heads. Without it, broadcasting would line `B` up with the head axis. `(T, d)` tables already broadcast correctly. |
| 55 | `first, second = x.chunk(2, dim=-1)` | Views of the two halves, each `(B, H, T, d/2)`. No copy. |
| 56 | `rotated_half = torch.cat((-second, first), dim=-1)` | `(B, H, T, d)`: `[−x₂, x₁]`, HF's `rotate_half`. |
| 57 | `return x * cos + rotated_half * sin` | A 2D rotation of every pair: `y[i] = x[i]·cos − x[i+d/2]·sin` and `y[i+d/2] = x[i+d/2]·cos + x[i]·sin`. The two products and the sum are separate operations in `x.dtype`, so BF16 rounds at each one, as HF does. A new tensor is returned. |

**Why rotate?** In exact arithmetic, if `q` is rotated for position `m` and `k` for position `n`,
their dot product depends on the positions only through `m − n`. Attention scores therefore see
relative position. Pairs turning at different speeds distinguish near and far offsets.

## `causal_gqa_attention` (lines 60–105)

| Line | Code | What and why |
|---|---|---|
| 60–67 | signature | Takes tensors that are already projected. It returns the output and the new cache. `past_kv` is optional from the start, so a cache can plug in. |
| 68–82 | docstring | The shape contract. Positions for the tables are the caller's job and aren't checked: wrong positions give wrong results without an error. |
| 83 | `_validate_qkv(...)` | All `q`/`k`/`v`/past checks happen before any computation. |
| 85 | `q = apply_rope(q, cos, sin)` | `(B, H, T, d)`. Also validates the tables. This rebinds the local name; the caller's tensor is unchanged. |
| 86 | `k = apply_rope(k, cos, sin)` | `(B, K, T, d)`. Keys are rotated at `K` heads, before repetition. `v` is never rotated: position affects which values are selected, not the values. |
| 87–88 | unpack the past | With no past, `k` and `v` already hold everything and `S = T`. |
| 89 | `k = torch.cat((past_k, k), dim=2)` | `(B, K, S, d)`. The past is already rotated, so rotating happens **before** this line and old keys are never rotated twice. |
| 90 | `v = torch.cat((past_v, v), dim=2)` | `(B, K, S, d)`. Same order along time as `k`. |
| 91 | `present_kv = (k, v)` | Saved **before** head repetition, so the cache holds `K` heads, not `H`. Each concatenation copies the whole history: a known cost of this first cache design. Without a past, the returned `v` is the caller's own `v` tensor. |
| 93 | `_, H, T, d = q.shape` | Sizes from the queries. |
| 94 | `_, K, S, _ = k.shape` | `S` now includes the past. |
| 95 | `group_size = H // K` | `G`. `K = H` gives `G = 1` (ordinary multi-head); `K = 1` gives `G = H`. |
| 96 | `k_heads = k.repeat_interleave(group_size, dim=1)` | `(B, H, S, d)`. Order is `0,0,0,0,1,1,1,1`, so query head `h` gets KV head `h // G`. Tiling (`0,1,0,1,…`) would pair heads wrongly. This allocates an expanded copy; HF's `repeat_kv` gives the same values. |
| 97 | `v_heads = ...` | `(B, H, S, d)`, same mapping. |
| 99 | `scores = (q @ k_heads.transpose(-2, -1)) * d**-0.5` | `(B, H, T, d) @ (B, H, d, S)` → `(B, H, T, S)`. Dividing by `√d` keeps score size from growing with head width, which would make softmax too peaked. Scaling comes after the product, as in HF. |
| 100 | `key_position = torch.arange(S, ...)` | `(S,)`: `0 … S−1`. |
| 101 | `query_position = (S - T) + torch.arange(T, ...)` | `(T,)`: `P … P+T−1`, because `S − T = P`. These are indices into the keys for the mask, separate from the RoPE positions. |
| 102 | `visible = key_position <= query_position[:, None]` | `(S,)` against `(T, 1)` → `(T, S)` boolean. Row `i` sees keys `0 … P+i`: all the past, itself and earlier new tokens. This is lower-right alignment. SDPA's `is_causal=True` aligns upper-left (compare the figure's bottom panels). With `T = 1`, ours shows all `S` keys; SDPA's would show only the first. |
| 103 | `scores = scores.masked_fill(~visible, float("-inf"))` | `(T, S)` broadcasts over `B` and `H`. `exp(−inf) = 0`, so hidden keys get zero weight. Every row sees at least its own key, so no row is entirely `−inf` (which would give NaN). This version of the call returns a new tensor. HF adds the dtype's most negative finite number instead. |
| 104 | `weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)` | Normalizes over keys, `(B, H, T, S)`. Computed in FP32, then rounded back, as HF eager does. After BF16 rounding, a row may not sum to exactly 1. |
| 105 | `return weights @ v_heads, present_kv` | `(B, H, T, S) @ (B, H, S, d)` → `(B, H, T, d)`. The caller then does `transpose(1, 2).reshape(B, T, H*d)` and applies the output projection. |

**Limit of the causal guarantee.** Hidden values are multiplied by a zero weight, not removed.
Changing a finite future value doesn't change earlier outputs. But under IEEE arithmetic
`0 × NaN` and `0 × Inf` are NaN, so a non-finite future value can reach earlier rows. HF eager
also multiplies by the full value matrix. The tests cover finite values only.

## `_validate_qkv` (lines 108–135)

| Line | Code | What and why |
|---|---|---|
| 108–109 | signature, docstring | Private helper that keeps the arithmetic above easy to read. |
| 110 | `past = () if past_kv is None else tuple(past_kv)` | Lets one dtype check cover calls with and without a past. |
| 111–112 | `q` dtype | FP32 or BF16. |
| 113–114 | matching dtypes | `k`, `v` and both past tensors must match `q`. Nothing is cast silently. (`cos`/`sin` are checked in `apply_rope`.) |
| 116–117 | rank of `q`, `k` | Checked first, so the unpacking below is safe. |
| 118 | `B, H, T, d = q.shape` | `q` defines the expected sizes. |
| 119 | `K = k.shape[1]` | `k` defines the number of KV heads. |
| 120–121 | `T == 0` | At least one new token is required. |
| 122–126 | `k`, `v` shapes | `k` must be `(B, K, T, d)` and `v` identical. This also checks `v`'s rank. |
| 127–128 | `K == 0 or H % K != 0` | `K == 0` is tested first, which avoids dividing by zero. An odd `d` is rejected later by `apply_rope`. |
| 129–130 | past present? | Unpacks it only when given. |
| 131–132 | past ranks and equality | Both must be 4D with equal shapes, so their lengths `P` agree. |
| 133 | `P = past_k.shape[2]` | Any length, including 0. |
| 134–135 | past shape | `B`, `K` and `d` must match this call. Without this, a size-1 or wrong-sized axis would fail later with a less clear error. |

## One decoding sequence

With `B=2, H=8, K=2, d=16`:

| Call | `P` | `T` | `k` after line 89 | `scores` | `out` |
|---|---|---|---|---|---|
| prefill | 0 | 5 | `(2, 2, 5, 16)` | `(2, 8, 5, 5)` | `(2, 8, 5, 16)` |
| step 1 | 5 | 1 | `(2, 2, 6, 16)` | `(2, 8, 1, 6)` | `(2, 8, 1, 16)` |
| chunk of 3 | 6 | 3 | `(2, 2, 9, 16)` | `(2, 8, 3, 9)` | `(2, 8, 3, 16)` |

Pass each call's `present_kv` into the next as `past_kv`, with RoPE positions `P … P+T−1`.

## Not covered

RoPE scaling (including `llama3`), padding masks, dropout, fused kernels, in-place or paged
caches, and GPU optimization. The module has been tested on CPU only.
