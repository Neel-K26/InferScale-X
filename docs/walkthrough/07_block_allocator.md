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

> **The workload is invented.** It isn't a trace of real requests, and nothing here predicts the
> behaviour of a real serving system.

From `scripts/measure_fragmentation.py`. Prompt and output lengths are each uniform in 1–128.
The queue never empties. At each step, requests are admitted in order, then every running
sequence grows by one token. A sequence whose growth fails is evicted, loses its progress and
returns to the front of the queue. Pool of 4096 slots, 4000 steps with the first 500 discarded,
means over seeds 0–4. Python 3.14.4 on Linux x86_64 (i5-1035G1). These are counts per step,
**not** timings.

### Admission headroom

The values **0, 5, 10 and 20%** were specified, and the rule below written down, before any
headroom run. No values were added or changed afterwards.

- **One rule for both allocators:** admit only if, after taking the request's initial memory,
  free slots ≥ headroom × 4096 (compared in integers).
- **Initial memory:** paged takes the prompt in whole blocks; the baseline reserves 256 slots.
- Running sequences may grow into the headroom.
- The same rule doesn't mean the same effect. The baseline needs no room to grow, so headroom
  only idles its capacity. Its 256-slot regions also round the reserve up: it runs at most 16,
  15, 14 and 12 requests, leaving 0, 6.25, 12.5 and 25% of the pool unreserved. Large paged
  blocks round up too.

**Metrics.** *Completed:* requests finishing in the measured steps. *Goodput:* their prompt plus
output tokens ÷ 3500 steps; work repeated after an eviction counts once. A request that started
during the discarded steps counts if it finishes later. *Internal fragmentation:* empty share of
assigned blocks (paged) or reserved regions (baseline). *Utilisation:* live tokens ÷ pool slots,
including tokens that may later be thrown away.

| Headroom | Allocator | Completed | Goodput (tokens/step) | Evictions | Internal fragmentation | Utilisation | Running |
|---|---|---|---|---|---|---|---|
| 0% | paged, block 1 | 131.4 | 4.66 | 3304.6 | 0.0% | 98.2% | 43.7 |
| 0% | paged, block 4 | 511.4 | 18.84 | 2618.8 | 1.5% | 96.9% | 40.8 |
| 0% | paged, block 8 | 579.8 | 21.34 | 2382.6 | 3.3% | 95.2% | 39.0 |
| 0% | paged, block 16 | 619.0 | 22.88 | 2235.2 | 6.7% | 91.9% | 37.9 |
| 0% | paged, block 32 | 619.0 | 22.85 | 1983.0 | 12.3% | 86.5% | 35.3 |
| 0% | paged, block 64 | 573.8 | 21.17 | 1661.2 | 20.7% | 78.4% | 31.9 |
| 0% | paged, block 128 | 441.2 | 16.37 | 1185.4 | 32.9% | 66.5% | 28.9 |
| 0% | contiguous, 256 reserved | 867.6 | 32.06 | 0.0 | 57.5% | 42.5% | 16.0 |
| 5% | paged, block 1 | 1917.4 | 70.98 | 92.0 | 0.0% | 96.2% | 36.5 |
| 5% | paged, block 4 | 1892.6 | 70.06 | 82.8 | 1.4% | 94.8% | 35.9 |
| 5% | paged, block 8 | 1854.4 | 68.69 | 85.4 | 3.1% | 93.1% | 35.3 |
| 5% | paged, block 16 | 1795.0 | 66.40 | 90.8 | 6.5% | 89.9% | 34.1 |
| 5% | paged, block 32 | 1673.4 | 61.96 | 80.0 | 12.5% | 83.8% | 31.8 |
| 5% | paged, block 64 | 1483.2 | 54.84 | 57.8 | 22.4% | 73.9% | 28.0 |
| 5% | paged, block 128 | 1208.2 | 44.69 | 65.2 | 36.4% | 60.8% | 22.9 |
| 5% | contiguous, 256 reserved | 813.0 | 30.05 | 0.0 | 57.6% | 39.8% | 15.0 |
| 10% | paged, block 1 | 1865.4 | 69.14 | 5.6 | 0.0% | 91.5% | 34.6 |
| 10% | paged, block 4 | 1837.2 | 68.02 | 6.6 | 1.4% | 90.2% | 34.1 |
| 10% | paged, block 8 | 1807.6 | 66.89 | 5.0 | 3.1% | 88.5% | 33.5 |
| 10% | paged, block 16 | 1746.6 | 64.59 | 4.2 | 6.5% | 85.5% | 32.3 |
| 10% | paged, block 32 | 1633.6 | 60.47 | 9.6 | 12.5% | 80.1% | 30.3 |
| 10% | paged, block 64 | 1435.8 | 53.13 | 8.2 | 22.4% | 70.5% | 26.6 |
| 10% | paged, block 128 | 1156.4 | 42.83 | 7.6 | 36.7% | 56.8% | 21.4 |
| 10% | contiguous, 256 reserved | 761.2 | 28.10 | 0.0 | 57.5% | 37.2% | 14.0 |
| 20% | paged, block 1 | 1664.6 | 61.64 | 0.0 | 0.0% | 81.4% | 30.8 |
| 20% | paged, block 4 | 1643.4 | 60.85 | 0.0 | 1.4% | 80.3% | 30.3 |
| 20% | paged, block 8 | 1608.8 | 59.52 | 0.0 | 3.1% | 78.7% | 29.7 |
| 20% | paged, block 16 | 1555.2 | 57.49 | 0.0 | 6.5% | 75.9% | 28.7 |
| 20% | paged, block 32 | 1457.4 | 53.94 | 0.0 | 12.5% | 71.1% | 26.8 |
| 20% | paged, block 64 | 1296.6 | 47.92 | 0.0 | 22.4% | 63.2% | 23.8 |
| 20% | paged, block 128 | 1040.2 | 38.50 | 0.0 | 36.8% | 50.8% | 19.2 |
| 20% | contiguous, 256 reserved | 651.6 | 23.99 | 0.0 | 57.7% | 31.7% | 12.0 |

The 0% rows match the results measured before headroom was added.

### Observations, for this invented workload only

- **At 0% headroom, the baseline completed the most:** 867.6 requests, against at most 619.0
  for paged.
- **At 5, 10 and 20%, every paged block size beat the baseline at every headroom** in both
  completed requests and goodput. The lowest of those paged results is block 128 at 20%:
  1040.2 completed, 38.50 tokens per step.
- **Best tested setting of each:** paged (block 1, 5%) completed 1917.4 at 70.98 tokens per
  step; the baseline (0%) completed 867.6 at 32.06. That is about 2.2 times on both.
- **The baseline only got worse with headroom,** as its rule implies.
- **Among the tested values, every paged block size did best at 5%** and declined at 10% and
  20%. At 20% no paged run evicted anything, yet completed less than at 5%: held-back capacity
  has a cost. Values between 0 and 5% weren't tested, so the best value isn't known.
- **Block size order depends on headroom.** At 0%, blocks 16 and 32 completed the most and
  block 1 the fewest. At 5% and above, completions fell as blocks grew. This is consistent with
  the earlier guess that large blocks' empty slots acted as room for growth at 0%, but it
  doesn't prove it.
- **Evictions aren't strictly ordered by block size** at 5% or 10%. This wasn't investigated.
- Internal fragmentation grows with block size. For blocks 64 and 128 it is also higher with
  headroom than at 0%; this wasn't investigated.

### Limits

One invented length distribution, one pool size, one admission and eviction policy, and five
seeds, with only means reported (no spread). Eviction discards all progress. Table memory and
the cost of reading scattered blocks aren't measured, which matters most for block size 1: don't
read these results as a case for one-slot blocks. The baseline reserves the maximum length for
every request; a smarter contiguous allocator would waste less.

## Not covered

Block sharing and reference counts, copy-on-write, thread safety, tensor storage and connection
to attention.
