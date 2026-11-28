"""A simple per-layer KV cache. Concatenation happens in causal_gqa_attention."""

import torch

KV = tuple[torch.Tensor, torch.Tensor]


class KVCache:
    """Holds one ``(keys, values)`` pair per layer, each ``(B, K, S, d)``.

    Keys are stored already rotated, at the KV head count (not repeated).
    """

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.reset()

    def reset(self) -> None:
        """Drop all stored tensors, ready for a new sequence."""
        self._layers: list[KV | None] = [None] * self.num_layers

    def get(self, layer: int) -> KV | None:
        """The layer's ``past_kv``, or ``None`` if nothing is stored yet."""
        self._check(layer)
        return self._layers[layer]

    def update(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Replace the layer's tensors with attention's ``present_kv``.

        ``keys`` and ``values`` hold the whole history, not only new tokens.
        They are stored by reference, without a copy.
        """
        self._check(layer)
        self._layers[layer] = (keys, values)

    def seq_len(self, layer: int = 0) -> int:
        """Number of tokens stored for ``layer``."""
        stored = self.get(layer)
        return 0 if stored is None else stored[0].shape[2]

    def memory_bytes(self, layer: int | None = None) -> int:
        """Logical bytes of the stored tensors, for one layer or all of them.

        Excludes allocator overhead, any larger storage behind a view, and the
        temporary old-plus-new copies that exist while concatenating.
        """
        layers = range(self.num_layers) if layer is None else [layer]
        return sum(t.numel() * t.element_size() for i in layers for t in (self.get(i) or ()))

    def _check(self, layer: int) -> None:
        # Explicit, because a Python list would accept negative indices.
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} is outside 0..{self.num_layers - 1}")
