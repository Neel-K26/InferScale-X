"""Paged KV block allocator: bookkeeping only. It holds no tensors.

The pool is ``num_blocks`` blocks of ``block_size`` token slots. Each sequence has a
block table, a list of physical block IDs, so its token ``p`` lives in block
``table[p // block_size]`` at offset ``p % block_size``. Not thread-safe.
"""

from collections.abc import Hashable
from dataclasses import dataclass


class OutOfBlocks(Exception):
    """The free blocks can't satisfy a request. Nothing was changed."""


@dataclass(frozen=True)
class AllocatorStats:
    """A snapshot of the pool, counted in blocks and token slots."""

    total_blocks: int
    used_blocks: int
    block_size: int
    live_tokens: int

    @property
    def utilisation(self) -> float:
        """Live tokens as a fraction of all slots in the pool."""
        return self.live_tokens / (self.total_blocks * self.block_size)

    @property
    def wasted_slots(self) -> int:
        """Empty slots inside assigned blocks. No other sequence can use them."""
        return self.used_blocks * self.block_size - self.live_tokens

    @property
    def internal_fragmentation(self) -> float:
        """Wasted slots as a fraction of assigned slots; 0 if nothing is assigned."""
        assigned = self.used_blocks * self.block_size
        return self.wasted_slots / assigned if assigned else 0.0


class BlockAllocator:
    """Assigns fixed-size blocks to sequences that grow and finish."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # A stack. Reversed so that a new pool hands out block 0 first.
        self._free = list(range(num_blocks - 1, -1, -1))
        self._tables: dict[Hashable, list[int]] = {}
        self._lengths: dict[Hashable, int] = {}
        self._live_tokens = 0

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def allocate(self, seq_id: Hashable, num_tokens: int = 0) -> list[int]:
        """Create a sequence of ``num_tokens``; return its new block IDs."""
        if seq_id in self._tables:
            raise ValueError(f"sequence {seq_id!r} already exists")
        self._tables[seq_id], self._lengths[seq_id] = [], 0
        try:
            return self.grow(seq_id, num_tokens)
        except (OutOfBlocks, ValueError):
            del self._tables[seq_id], self._lengths[seq_id]
            raise

    def grow(self, seq_id: Hashable, num_tokens: int) -> list[int]:
        """Append ``num_tokens`` slots; return only the newly assigned block IDs.

        The last block's empty slots are used first. Existing tokens never move.
        """
        table = self._tables[seq_id]  # KeyError for an unknown sequence
        if num_tokens < 0:
            raise ValueError(f"num_tokens must not be negative, got {num_tokens}")
        new_length = self._lengths[seq_id] + num_tokens
        needed = self._blocks_for(new_length) - len(table)
        if needed > len(self._free):  # check everything before changing anything
            raise OutOfBlocks(f"need {needed} blocks, only {len(self._free)} free")
        new_blocks = [self._free.pop() for _ in range(needed)]
        table.extend(new_blocks)
        self._lengths[seq_id] = new_length
        self._live_tokens += num_tokens
        return new_blocks

    def free(self, seq_id: Hashable) -> None:
        """Release all of a sequence's blocks and forget the sequence."""
        table = self._tables.pop(seq_id)  # KeyError if unknown or already freed
        self._live_tokens -= self._lengths.pop(seq_id)
        self._free.extend(reversed(table))

    def length(self, seq_id: Hashable) -> int:
        return self._lengths[seq_id]

    def block_table(self, seq_id: Hashable) -> tuple[int, ...]:
        """Logical block ``i`` is stored in physical block ``block_table(seq_id)[i]``."""
        return tuple(self._tables[seq_id])  # a copy: callers can't edit our state

    def locate(self, seq_id: Hashable, position: int) -> tuple[int, int]:
        """Map a token position to ``(physical_block, offset)``."""
        if not 0 <= position < self._lengths[seq_id]:
            raise IndexError(f"position {position} is outside sequence {seq_id!r}")
        logical_block, offset = divmod(position, self.block_size)
        return self._tables[seq_id][logical_block], offset

    def stats(self) -> AllocatorStats:
        return AllocatorStats(self.num_blocks, self.num_blocks - len(self._free),
                              self.block_size, self._live_tokens)

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size  # ceiling division
