# 07: Paged KV block allocator

A walkthrough of `src/engine/block_allocator.py`. Line numbers match the file as written. Figure:
[`07_block_allocator.png`](../visuals/07_block_allocator.png), made by
[`07_block_allocator.py`](../visuals/07_block_allocator.py).

**Idea.** The concatenating cache keeps each K and V tensor contiguous and copies it as it grows.
A paged cache instead cuts storage into fixed-size blocks. A sequence takes blocks as it grows,
from anywhere in the pool, and a **block table** records which ones, in order. This is the idea
behind virtual-memory paging.

This module only does the bookkeeping. **It holds no tensors, so there are no tensor shapes in
it.** A later tensor pool could be shaped `(num_blocks, K, block_size, d)`, one for keys and one
for values per layer, all indexed by the same block table. That layout is not implemented.

```
position p  ->  logical block  p // block_size,  offset  p % block_size
                physical block = table[logical block]
```

## Setup and statistics (lines 1–39)

| Line | Code | What and why |
|---|---|---|
| 1–6 | docstring | States the mapping and that the class isn't thread-safe. |
| 8–9 | imports | Sequence IDs can be any hashable value; `dataclass` for the snapshot. No PyTorch. |
| 12–13 | `OutOfBlocks` | Its own type, so a scheduler can handle a full pool without catching real bugs. It isn't Python's `MemoryError`: nothing failed to allocate in the process. |
| 16–23 | `AllocatorStats` | A frozen snapshot of four integers. Later allocator changes don't alter it. |
| 25–28 | `utilisation` | Live tokens ÷ all slots, `num_blocks × block_size`. |
| 30–33 | `wasted_slots` | Assigned slots minus live tokens. Only a sequence's last block can be partly empty, so this is at most `block_size − 1` per sequence. |
| 35–39 | `internal_fragmentation` | Wasted ÷ **assigned** slots (not the whole pool). The guard avoids dividing by zero. |

## State (lines 42–58)

| Line | Code | What and why |
|---|---|---|
| 42–45 | class, constructor | The pool size is fixed. |
| 46–47 | size check | Zero or negative sizes make no sense; `block_size` is also a divisor. |
| 48–49 | sizes | Kept for mapping and statistics. |
| 50–51 | `self._free` | A list used as a stack: `pop()` and `append` are O(1). It is built in reverse so a new pool gives out block 0, then 1, which makes behaviour deterministic. |
| 52 | `_tables` | `seq_id → [physical block IDs]`, in logical order. |
| 53 | `_lengths` | `seq_id → token count`. A table alone can't say how full its last block is. |
| 54 | `_live_tokens` | A running total, so `stats()` doesn't loop over sequences. |
| 56–58 | `free_blocks` | Read-only count. |

## Allocate, grow, free (lines 60–93)

| Line | Code | What and why |
|---|---|---|
| 60–61 | `allocate` | A new sequence, possibly empty. An empty one takes no block. |
| 62–63 | duplicate check | Overwriting a table would leak its blocks. |
| 64 | register | An empty table and length 0. |
| 65–66 | `return self.grow(...)` | One code path assigns blocks. |
| 67–69 | roll back | If growth is refused, remove the half-created sequence and re-raise. |
| 71–75 | `grow` | Returns only the **new** blocks, which is what a tensor cache would need to start writing into. |
| 76 | `table = self._tables[seq_id]` | An unknown ID raises `KeyError` before anything changes. |
| 77–78 | negative count | Shrinking isn't supported. |
| 79 | `new_length` | The target length. |
| 80 | `needed = ...` | Blocks required for the target minus blocks held. It is 0 when the growth fits in the last block's empty slots. |
| 81–82 | capacity check | Done **before** any change, so a refused request leaves no partial state. |
| 83 | `new_blocks = [self._free.pop() ...]` | Any free blocks will do; they need not be adjacent. |
| 84 | `table.extend(new_blocks)` | Appends in logical order. Earlier entries are untouched, so **existing tokens never move**. |
| 85–86 | bookkeeping | Length and running total. |
| 87 | return | Possibly empty. |
| 89–90 | `free` | Releases a whole sequence. |
| 91 | `pop` the table | Unknown or already freed raises `KeyError`, so a double free can't put a block on the stack twice. |
| 92 | live total | Subtracts and forgets the length. |
| 93 | `self._free.extend(reversed(table))` | Returns the blocks; reversed, so the next `pop` gives this sequence's first block. Contents aren't cleared. A tensor cache must never read slots it hasn't written for the current owner. |

## Queries (lines 95–114)

| Line | Code | What and why |
|---|---|---|
| 95–96 | `length` | Raises `KeyError` if unknown. |
| 98–100 | `block_table` | Returns a tuple copy, so a caller can't corrupt the table. |
| 102–103 | `locate` | The logical-to-physical mapping for one token. |
| 104–105 | bounds check | Rejects negative positions (Python indexing would accept them) and unwritten tail slots. |
| 106 | `divmod` | `(position // block_size, position % block_size)`. |
| 107 | return | `(physical_block, offset)`. A flat slot index would be `block × block_size + offset`. |
| 109–111 | `stats` | O(1). Used blocks = total − free. |
| 113–114 | `_blocks_for` | Integer ceiling of `num_tokens / block_size`. |

## Fragmentation

- **Internal:** empty slots inside assigned blocks. Larger blocks waste more.
- **External:** free memory unusable because it isn't contiguous. It can't happen here: every
  block is the same size and any free block serves any sequence. This covers only the pool's own
  blocks, not the process or device allocator.
- Small blocks waste less but need longer tables. Table memory and the cost of reading scattered
  blocks are **not measured**.

## Measurements

From `scripts/measure_fragmentation.py`, which describes the policy in full. **Synthetic
workload**: prompt and output lengths each uniform in 1–128, an endless queue, greedy admission,
and eviction with restart when growth fails. Pool of 4096 slots, 4000 steps with the first 500
discarded, means over seeds 0–4. Python 3.14.4 on Linux x86_64 (i5-1035G1). These are counts, so
they don't depend on CPU speed; they are **not** timings.

| Allocator | Utilisation | Internal fragmentation | Running | Completed | Evictions |
|---|---|---|---|---|---|
| paged, block 1 | 98.2% | 0.0% | 43.7 | 131 | 3305 |
| paged, block 4 | 96.9% | 1.5% | 40.8 | 511 | 2619 |
| paged, block 8 | 95.2% | 3.3% | 39.0 | 580 | 2383 |
| paged, block 16 | 91.9% | 6.7% | 37.9 | 619 | 2235 |
| paged, block 32 | 86.5% | 12.3% | 35.3 | 619 | 1983 |
| paged, block 64 | 78.4% | 20.7% | 31.9 | 574 | 1661 |
| paged, block 128 | 66.5% | 32.9% | 28.9 | 441 | 1185 |
| contiguous, 256 reserved | 42.5% | 57.5% | 16.0 | 868 | 0 |

**What this shows:** under this workload, paging keeps more sequences resident and fills more of
the pool, and internal fragmentation rises with block size.

**What it doesn't show:** that paging finishes more work. **Here every paged setting completed
fewer requests than the contiguous baseline.** Greedy admission fills the pool with prompts and
leaves no room for growth, so sequences are evicted and lose their progress. "Utilisation"
includes tokens that are later thrown away. A likely reason mid-sized blocks do better than tiny
ones is that their empty tail slots act as reserved room for growth, but this wasn't tested.
These numbers say as much about the admission policy as about the allocator, and must not be used
to choose a block size. Real schedulers also have other options, such as holding back free blocks
or keeping evicted data.

The baseline reserves the maximum length for every request. A smarter contiguous allocator would
waste less, so this isn't a comparison with all contiguous designs.

## Not covered

Block sharing and reference counts, copy-on-write, thread safety, tensor storage and connection
to attention.
