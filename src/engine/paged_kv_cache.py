"""A paged KV cache with the dense KVCache interface, built on BlockAllocator.

Correctness reference only: K/V are gathered into contiguous tensors before attention.
There is no fused kernel. For inference only: no gradients flow through the cache.
"""

import torch

from src.engine.block_allocator import BlockAllocator, OutOfBlocks

KV = tuple[torch.Tensor, torch.Tensor]


class PagedKVCache:
    """Stores K/V in fixed-size blocks. Each batch row is one allocator sequence.

    A layer's K pool and V pool are ``(num_blocks, K, block_size, d)``. A row's block
    table is shared by every layer, for both K and V. The pool therefore needs
    ``B * ceil(S / block_size)`` blocks for ``B`` rows of length ``S``.
    """

    def __init__(self, num_layers: int, num_blocks: int, block_size: int) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.reset()

    def reset(self) -> None:
        """Forget all sequences and drop the pools, ready for any new shape or dtype."""
        self.allocator = BlockAllocator(self.num_blocks, self.block_size)
        self._pools: list[KV | None] = [None] * self.num_layers
        self._lengths = [0] * self.num_layers  # tokens written, per layer
        self._batch_size = 0  # set by the first update

    def get(self, layer: int) -> KV | None:
        """Gather the layer's history into new ``(B, K, S, d)`` tensors, or ``None``."""
        length = self.seq_len(layer)
        if length == 0:
            return None
        keys_pool, values_pool = self._pools[layer]
        return self._gather(keys_pool, length), self._gather(values_pool, length)

    def update(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Take attention's ``present_kv``: the full history, ``(B, K, S, d)``.

        Only positions this layer hasn't stored yet are written. Earlier positions are
        assumed unchanged and are NOT checked. Raises OutOfBlocks, changing nothing,
        if the pool can't hold every row.
        """
        old_length = self.seq_len(layer)  # also checks the layer index
        self._check_shapes(keys, values, old_length)
        batch_size, _, new_length, _ = keys.shape
        self._reserve(batch_size, new_length)

        if self._pools[layer] is None:
            self._pools[layer] = tuple(self._new_pool(t) for t in (keys, values))
        positions = torch.arange(old_length, new_length, device=keys.device)  # (n,)
        offsets = positions % self.block_size
        for row in range(batch_size):
            table = torch.tensor(self.allocator.block_table(row), device=keys.device)
            blocks = table[positions // self.block_size]  # (n,): physical block per token
            for pool, source in zip(self._pools[layer], (keys, values)):
                new_tokens = source[row, :, old_length:].detach()  # (K, n, d)
                # Indexing dims 0 and 2 puts n first: the target is (n, K, d).
                pool[blocks, :, offsets] = new_tokens.transpose(0, 1)
        self._lengths[layer] = new_length

    def seq_len(self, layer: int = 0) -> int:
        """Number of tokens stored for ``layer``."""
        self._check_layer(layer)
        return self._lengths[layer]

    def memory_bytes(self, layer: int | None = None) -> int:
        """Logical bytes of the live tokens, as for the dense cache (not the pools)."""
        layers = range(self.num_layers) if layer is None else [layer]
        total = 0
        for index in layers:
            length = self.seq_len(index)
            for pool in self._pools[index] or ():
                _, heads, _, dim = pool.shape
                total += self._batch_size * heads * length * dim * pool.element_size()
        return total

    def pool_bytes(self) -> int:
        """Bytes of the preallocated pools, for the layers that have stored anything."""
        return sum(p.numel() * p.element_size() for pair in self._pools for p in pair or ())

    def _gather(self, pool: torch.Tensor, length: int) -> torch.Tensor:
        used_blocks = -(-length // self.block_size)  # ceiling division
        rows = []
        for row in range(self._batch_size):
            # A layer that lags behind the others uses only the start of the table.
            table = self.allocator.block_table(row)[:used_blocks]
            index = torch.tensor(table, device=pool.device)
            blocks = pool.index_select(0, index)  # (n_blocks, K, block_size, d), a copy
            joined = blocks.permute(1, 0, 2, 3).flatten(1, 2)  # (K, n_blocks*block_size, d)
            rows.append(joined[:, :length])  # drop the unused tail slots
        return torch.stack(rows)  # (B, K, length, d), contiguous

    def _reserve(self, batch_size: int, new_length: int) -> None:
        """Make every row at least ``new_length`` long, for all rows or none."""
        first = self._batch_size == 0
        allocated = 0 if first else self.allocator.length(0)
        if new_length <= allocated:
            return  # an earlier layer already grew the rows
        size = self.block_size
        per_row = -(-new_length // size) - -(-allocated // size)
        if batch_size * per_row > self.allocator.free_blocks:  # check before growing any row
            raise OutOfBlocks(
                f"need {batch_size * per_row} blocks for {batch_size} rows, "
                f"only {self.allocator.free_blocks} free"
            )
        for row in range(batch_size):
            if first:
                self.allocator.allocate(row)
            self.allocator.grow(row, new_length - allocated)
        self._batch_size = batch_size

    def _new_pool(self, like: torch.Tensor) -> torch.Tensor:
        # Uninitialised: only slots already written are ever returned.
        _, heads, _, dim = like.shape
        return torch.empty(
            (self.num_blocks, heads, self.block_size, dim), dtype=like.dtype, device=like.device
        )

    def _check_shapes(self, keys: torch.Tensor, values: torch.Tensor, old_length: int) -> None:
        """Writing into a pool would otherwise broadcast or silently convert dtypes."""
        if keys.ndim != 4 or values.shape != keys.shape or values.dtype != keys.dtype:
            raise ValueError("keys and values must be 4-D with the same shape and dtype")
        if self._batch_size and keys.shape[0] != self._batch_size:
            raise ValueError(f"batch size changed from {self._batch_size} to {keys.shape[0]}")
        stored = next((pair for pair in self._pools if pair is not None), None)
        if stored is not None:
            _, heads, _, dim = stored[0].shape
            if (keys.shape[1], keys.shape[3], keys.dtype) != (heads, dim, stored[0].dtype):
                raise ValueError("K, d or dtype differ from what the cache already holds")
        if keys.shape[2] < old_length:
            raise ValueError(f"history shrank from {old_length} to {keys.shape[2]} tokens")

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} is outside 0..{self.num_layers - 1}")
