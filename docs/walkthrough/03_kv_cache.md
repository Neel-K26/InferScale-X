# 03: KV cache

A walkthrough of `src/engine/kv_cache.py`. Line numbers match the file as written. Figure:
[`03_kv_cache.png`](../visuals/03_kv_cache.png), made by [`03_kv_cache.py`](../visuals/03_kv_cache.py).

**Idea.** In causal attention, a token's key and value don't change when later tokens arrive. Save
them, and each decoding step only computes them for the new token. Each layer has its own pair,
`(B, K, S, d)`, where `S` is the number of tokens seen so far.

**Who concatenates?** `causal_gqa_attention` does: it takes `past_kv` and returns `present_kv`,
with the new tokens appended along axis 2. This class only keeps that result per layer, so there
is exactly one concatenation path.

| Line | Code | What and why |
|---|---|---|
| 1 | docstring | Says where concatenation happens. |
| 3 | `import torch` | Tensor types. |
| 5 | `KV` | Alias for a `(keys, values)` pair. |
| 8–12 | class and docstring | Keys arrive already rotated, so RoPE is never applied to them again. Storing `K` heads instead of `H` makes the cache `H/K` times smaller than storing repeated heads. |
| 14–16 | `__init__` | Remembers the layer count, then uses `reset()` so the empty state is defined in one place. |
| 18–20 | `reset` | A new list with one `None` per layer. Dropping the references lets PyTorch free tensors nothing else holds. Call it before a new sequence. |
| 22–25 | `get` | Checks the index, then returns the pair or `None`. `None` is exactly what attention expects for `P = 0`. |
| 27–34 | `update` | **Replaces** the layer's pair; it doesn't append. Pass attention's full `present_kv`, not only the new tokens. No copy is made. On a layer's first call, the values may be a view the caller created, so don't modify it in place. Shapes aren't checked here; attention checks the past when it is next used. |
| 36–39 | `seq_len` | Axis 2 of the keys is `S`; an empty layer has 0. The model uses layer 0's value as the position of the next token. |
| 41–46 | `memory_bytes` docstring | Defines exactly what is counted. |
| 47 | `layers = ...` | All layers, or the one requested. |
| 48 | `return sum(t.numel() * t.element_size() ...)` | Element count × bytes per element (4 for FP32, 2 for BF16), over keys and values. `or ()` makes an empty layer contribute 0. A bad index reaches `get`, which raises. |
| 50–53 | `_check` | Raises `IndexError` outside `0..num_layers−1`. Without it, `-1` would silently mean the last layer. |

## Memory

`bytes = layers × 2 × B × K × S × d × itemsize` (the 2 is keys plus values).

The figure's model (2 layers, `B=1`, `K=2`, `d=16`) at `S=12`: 6144 bytes in FP32 and 3072 in BF16.

This is **logical** size, not process memory. While `torch.cat` runs, the old and new tensors both
exist, and allocator overhead isn't counted. A test confirms that logical bytes equal backing
storage for tensors produced from contiguous q/k/v. A caller that stores a slice of a larger
tensor would keep more memory alive than reported.

## Decode steps

A prompt of `P₀` tokens followed by `n` generated tokens leaves `S = P₀ + n − 1` cached: the last
generated token has not been fed back into the model.

## Cost of concatenating

Every step allocates new tensors and copies the whole history, so total copying grows with the
square of the sequence length. Preallocated or paged storage would avoid it, and may require
changing the attention interface.
