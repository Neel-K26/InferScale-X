# 08: Paged KV cache

A walkthrough of `src/engine/paged_kv_cache.py`. Line numbers match the file as written. Figure:
[`08_paged_kv_cache.png`](../visuals/08_paged_kv_cache.png), made by
[`08_paged_kv_cache.py`](../visuals/08_paged_kv_cache.py).

**Idea.** Keep K and V in fixed-size blocks that can be anywhere in a preallocated pool. A block
table lists each sequence's blocks in logical order. To run attention, **gather** those blocks
back into one contiguous tensor.

## Limits (read first)

- **No fused kernel.** Attention never reads blocks directly; it gets an ordinary dense tensor.
- **Gather cost is not measured.** No speed or memory comparison has been made.
- **More copying than the dense cache.** Per layer and step, `get` copies the whole history out of
  the pool, then attention concatenates it with the new token, another full copy.
- **No memory saving is claimed.** The preallocated pools exist alongside those temporary tensors.
- All batch rows have the same length. One row can't be freed or grown alone through this
  interface.
- Older tokens passed to `update` are assumed unchanged and aren't checked.
- No block sharing, no pool shared between caches, no gradients, no thread safety. CPU tests only.

## Shapes

| Symbol | Meaning |
|---|---|
| `B`, `K`, `S`, `d` | batch rows, KV heads, cached tokens, head size |
| `bs`, `N` | `block_size`, `num_blocks` |

| Tensor | Shape |
|---|---|
| each layer's K pool, and its V pool | `(N, K, bs, d)` |
| what `update` receives and `get` returns | `(B, K, S, d)` |

Token `p` of row `r` is at `pool[table_r[p // bs], :, p % bs]`, shaped `(K, d)`.

Pool capacity needed: `B × ceil(S / bs)` blocks. One block ID selects the same place in every
layer's K and V pools, so one table per row serves them all.

## Setup (lines 1–33)

| Line | Code | What and why |
|---|---|---|
| 1–5 | docstring | States the scope up front. |
| 7–9 | imports | The allocator does all block bookkeeping; this class only moves tensors. |
| 11 | `KV` | A `(keys, values)` pair. |
| 14–20 | class docstring | Pool shape and capacity rule. |
| 22–26 | constructor | Same `num_layers` as the dense cache, plus pool sizes. `reset()` builds the allocator, which rejects non-positive sizes. |
| 28–30 | `reset`: new allocator | Every block becomes free. |
| 31 | `_pools` | One `(K pool, V pool)` per layer, created later because `K`, `d`, dtype and device aren't known yet. Dropping them lets the next sequence use new ones. |
| 32 | `_lengths` | Tokens written **per layer**. Within one forward pass, later layers lag behind the allocator until their own update. |
| 33 | `_batch_size` | 0 until the first update. |

## `get` (lines 35–41)

| Line | Code | What and why |
|---|---|---|
| 35–36 | signature | Same contract as the dense `get`, except that the tensors are new copies. |
| 37 | `length = self.seq_len(layer)` | Also checks the layer index. |
| 38–39 | empty | `None` means `P = 0` to attention. |
| 40–41 | gather both | Keys and values use the same tables. |

## `update` (lines 43–66)

| Line | Code | What and why |
|---|---|---|
| 43–49 | signature, docstring | The dense interface passes the **full history**, because attention does the concatenation. |
| 50–51 | checks | Index and shapes, before any change. |
| 52 | sizes | `new_length` is `S`. |
| 53 | `self._reserve(...)` | Gets blocks first. If it raises, nothing has been written. |
| 55–56 | create pools | Once per layer. |
| 57 | `positions` | `(n,)`: only positions this layer hasn't written. |
| 58 | `offsets` | `(n,)`: slot within each block. |
| 59–61 | `blocks = table[positions // bs]` | Each row has its own table. `blocks (n,)` is the physical block of each new token. A chunk can span several blocks. |
| 62–63 | `new_tokens` | `(K, n, d)`: the unwritten tail. `detach` keeps the pool out of any autograd graph. |
| 65 | `pool[blocks, :, offsets] = new_tokens.transpose(0, 1)` | A vectorised scatter. Because the two index tensors are separated by `:`, PyTorch puts the indexed dimension first, so the target is `(n, K, d)` and the source is transposed to match. `(block, offset)` pairs are unique, so no slot is written twice. |
| 66 | record length | After the writes. |

## `seq_len`, memory (lines 68–86)

| Line | Code | What and why |
|---|---|---|
| 68–71 | `seq_len` | The layer's written length. |
| 73–82 | `memory_bytes` | Same meaning as the dense cache: live tokens only, `2·B·K·S·d·itemsize` per layer. Using one meaning keeps the interfaces interchangeable. It **doesn't** describe how much memory the paged cache holds. |
| 84–86 | `pool_bytes` | The preallocated size: `2·N·K·bs·d·itemsize` for each layer that has a pool. It excludes temporary gather tensors and allocator overhead. |

## `_gather` (lines 88–98)

| Line | Code | What and why |
|---|---|---|
| 89 | `used_blocks` | `ceil(length / bs)`. |
| 90–91 | per row | Rows have different tables. |
| 92–93 | slice the table | A lagging layer must not read blocks, or slots, it hasn't written. |
| 94 | `index` | The table as a tensor. Building it every time is more overhead, also unmeasured. |
| 95 | `pool.index_select(0, index)` | `(n_blocks, K, bs, d)` in **table order**. This is the logical-to-physical mapping. It copies. |
| 96 | `permute(1, 0, 2, 3).flatten(1, 2)` | `(K, n_blocks, bs, d)` → `(K, n_blocks·bs, d)`: slots in token order. |
| 97 | `joined[:, :length]` | Drops tail slots, which are uninitialised or stale. |
| 98 | `torch.stack(rows)` | `(B, K, length, d)`, contiguous. Another copy. |

## `_reserve` (lines 100–117)

| Line | Code | What and why |
|---|---|---|
| 102–103 | current length | Every row has the same length, so row 0 speaks for all. |
| 104–105 | enough already | Layer 0 grows the rows; layers 1 onwards reuse the same blocks. |
| 106–107 | `per_row` | Extra blocks each row needs: blocks for the new length minus blocks held. |
| 108–112 | check for **all** rows | The allocator is atomic per sequence, not per batch. Without this check, row 0 could grow and row 1 fail, leaving unequal rows. In a model forward pass the failure happens at layer 0, so no layer has changed. |
| 113–116 | allocate and grow | Can't fail after the check. |
| 117 | remember `B` | Set only on success. |

## Helpers (lines 119–142)

| Line | Code | What and why |
|---|---|---|
| 119–124 | `_new_pool` | `(N, K, bs, d)` with `torch.empty`. Safe only because `_gather` never returns an unwritten slot. |
| 126–129 | pair check | 4-D, same shape and dtype. |
| 130–131 | batch size | Each row maps to a table, so `B` can't change mid-sequence. |
| 132–136 | pool compatibility | Index assignment could otherwise **broadcast** `K=1` across heads, or **convert** FP32 into a BF16 pool, without an error. |
| 137–138 | no shrinking | Rewinding isn't supported. A longer history with an edited prefix is **not** detected. |
| 140–142 | `_check_layer` | Rejects negative indices, as the dense cache does. |

## Using it

`greedy_decode(model, ids, n, cache=PagedKVCache(len(model.layers), num_blocks, block_size))`.
The model's `forward` is unchanged. If it raises `OutOfBlocks` during decoding, the tokens
generated so far aren't returned.

Size the pool for `B × ceil((prompt + n − 1) / block_size)` blocks: the last generated token is
never cached.

## Why results are identical

The cache does no arithmetic. For the same history, `get` returns the same values as the dense
cache, and attention's concatenation builds its input from them. The tests require equality with
**zero tolerance** for token IDs and last-position logits at every step, in FP32 and BF16, with
shuffled block tables. HF's greedy IDs are the independent check, since the dense cache is also
our own code. This was observed on CPU with the tiny model.
