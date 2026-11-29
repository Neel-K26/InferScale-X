"""Figure for src/engine/paged_kv_cache.py: scattered physical blocks, gathered in order.

Run from the repo root:  .venv/bin/python docs/visuals/08_paged_kv_cache.py
Drawn from a real PagedKVCache after the tiny model decodes. Every drawn slot is first
checked against the dense KVCache. This shows the mapping; it measures no speed or cost.
"""

import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import ConnectionPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.decoder import ModelConfig
from src.engine.kv_cache import KVCache
from src.engine.model import LlamaModel, greedy_decode
from src.engine.paged_kv_cache import PagedKVCache

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
ROW_COLORS = ["#2a78d6", "#eb6834"]
BLOCKS, SIZE, ROWS, PROMPT, NEW = 8, 4, 2, 5, 6
GAP = 0.8  # horizontal space between blocks, in slots


def decode_both():
    """Run the same greedy decode with a scrambled paged cache and with the dense cache."""
    model = LlamaModel(ModelConfig())
    paged, dense = PagedKVCache(ModelConfig.num_layers, BLOCKS, SIZE), KVCache(2)
    # Shuffle the free list first, as earlier traffic would.
    for i in range(BLOCKS):
        paged.allocator.allocate(f"filler-{i}", SIZE)
    for i in random.Random(3).sample(range(BLOCKS), BLOCKS):
        paged.allocator.free(f"filler-{i}")
    ids = torch.arange(1, 1 + ROWS * PROMPT).reshape(ROWS, PROMPT)
    a = greedy_decode(model, ids, NEW, cache=paged)
    b = greedy_decode(model, ids, NEW, cache=dense)
    assert torch.equal(a, b), "paged and dense token IDs differ"
    for layer in range(2):
        assert all(torch.equal(x, y) for x, y in zip(paged.get(layer), dense.get(layer)))
    return paged, dense


def slot_contents(paged, dense, layer=0):
    """{(block, offset): (row, position)}, each verified in both pools."""
    slots = {}
    for row in range(ROWS):
        for position in range(paged.seq_len(layer)):
            block, offset = paged.allocator.locate(row, position)
            for pool, kept in zip(paged._pools[layer], dense.get(layer)):
                assert torch.equal(pool[block, :, offset], kept[row, :, position])
            slots[block, offset] = (row, position)
    return slots


def draw_block(ax, left, y, entries):
    """entries: four items, each (row, position) or None for a slot with no live token."""
    for offset, entry in enumerate(entries):
        if entry is None:
            ax.add_patch(Rectangle((left + offset, y), 0.92, 1, fc=SURFACE, ec=GRID,
                                   hatch="////", lw=0.8))
        else:
            row, position = entry
            ax.add_patch(Rectangle((left + offset, y), 0.92, 1, fc=ROW_COLORS[row], ec="none"))
            ax.text(left + offset + 0.46, y + 0.5, f"p{position}", ha="center", va="center",
                    fontsize=8, color=SURFACE, fontweight="bold")


def main():
    paged, dense = decode_both()
    slots, length = slot_contents(paged, dense), paged.seq_len(0)
    tables = [paged.allocator.block_table(row) for row in range(ROWS)]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(15, 6.5), facecolor=SURFACE,
                                      height_ratios=[1, 2], layout="constrained")
    width = BLOCKS * (SIZE + GAP)
    for block in range(BLOCKS):
        left = block * (SIZE + GAP)
        draw_block(top, left, 0, [slots.get((block, o)) for o in range(SIZE)])
        top.text(left + SIZE / 2, 1.2, f"physical block {block}", ha="center", fontsize=9)
    top.set(xlim=(-0.2, width), ylim=(-0.2, 1.6))
    top.set_title("Layer 0 key pool (8 blocks of 4 token slots). The value pool and layer 1 "
                  "use the same block tables.", fontsize=10.5, loc="left")

    for row, table in enumerate(tables):
        start = row * width / ROWS + 0.6  # rows side by side, so arrows cross no block
        for logical, block in enumerate(table):
            left = start + logical * (SIZE + GAP / 2)
            draw_block(bottom, left, 0, [slots.get((block, o)) for o in range(SIZE)])
            bottom.text(left + SIZE / 2, -0.35, f"from block {block}", ha="center",
                        fontsize=9, color=MUTED)
            fig.add_artist(ConnectionPatch(
                (block * (SIZE + GAP) + SIZE / 2, -0.05), (left + SIZE / 2, 1.05),
                "data", "data", axesA=top, axesB=bottom, color=ROW_COLORS[row], lw=1.2,
                alpha=0.6, arrowstyle="-|>"))
        bottom.text(start, -0.8, f"row {row}: block table {list(table)}", fontsize=10.5)
    bottom.text(0, -1.45, f"get() joins each row's blocks in table order and keeps the first "
                f"{length} slots (hatched tails are dropped). Stacked rows give (B, K, S, d) = "
                f"{tuple(paged.get(0)[0].shape)}.", fontsize=10.5)
    bottom.set(xlim=(-0.2, width), ylim=(-1.7, 1.15))
    for ax in (top, bottom):
        ax.axis("off")
    fig.suptitle(f"Paged KV cache after greedy decoding ({ROWS} rows, prompt {PROMPT}, {NEW} new "
                 f"tokens, {length} cached). Token IDs and gathered K/V equal the dense cache.\n"
                 "The mapping only: no fused kernel, and gather cost is not measured.",
                 fontsize=12, color=INK)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=130, facecolor=SURFACE)
    print(f"saved {target}; tables {tables}")


if __name__ == "__main__":
    main()
