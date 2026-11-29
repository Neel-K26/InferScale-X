"""Figure for src/engine/block_allocator.py: block tables, then measurements by headroom.

Run from the repo root:  .venv/bin/python docs/visuals/07_block_allocator.py
The top panels read a real BlockAllocator. The bottom panels come from
scripts/measure_fragmentation.py: an INVENTED workload; counts per step, not speed.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.measure_fragmentation import HEADROOMS, POOL_SLOTS, SEEDS, environment, measure
from src.engine.block_allocator import BlockAllocator

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
OWNERS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#6a4ce2"}
# One blue ramp, light to dark, because headroom is an ordered quantity.
HEADROOM_BLUES = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]
NUM_BLOCKS, SIZE = 8, 4


def draw_pool(ax, allocator, names, title):
    """One row of physical blocks. Each slot shows its owner and logical token position."""
    slots = {}  # (block, offset) -> (owner, position)
    for name in names:
        for position in range(allocator.length(name)):
            slots[allocator.locate(name, position)] = (name, position)
    owners = {block: name for name in names for block in allocator.block_table(name)}
    for block in range(NUM_BLOCKS):
        left = block * (SIZE + 0.5)
        for offset in range(SIZE):
            if (block, offset) in slots:
                name, position = slots[block, offset]
                ax.add_patch(Rectangle((left + offset, 0), 0.94, 1, fc=OWNERS[name], ec="none"))
                ax.text(left + offset + 0.47, 0.5, f"{name}{position}", ha="center",
                        va="center", fontsize=7.5, color=SURFACE, fontweight="bold")
            else:  # hatched: assigned but empty (wasted). Plain: the block is free.
                wasted = block in owners
                ax.add_patch(Rectangle((left + offset, 0), 0.94, 1, fc=SURFACE,
                                       ec=OWNERS[owners[block]] if wasted else GRID,
                                       hatch="////" if wasted else None, lw=0.8))
        ax.text(left + SIZE / 2, -0.35, f"block {block}", ha="center", fontsize=8, color=MUTED)
    stats = allocator.stats()
    tables = "    ".join(f"{n}: {list(allocator.block_table(n))}" for n in names)
    ax.set_title(f"{title}\nblock tables  {tables}    |    utilisation {stats.utilisation:.0%}, "
                 f"internal fragmentation {stats.internal_fragmentation:.0%}",
                 fontsize=9.5, color=INK, loc="left")
    ax.set(xlim=(-0.1, NUM_BLOCKS * (SIZE + 0.5)), ylim=(-0.55, 1.05))
    ax.axis("off")


def draw_metric(ax, rows, metric, title, scale=1.0):
    """Grouped bars: one group per allocator setting, one bar per headroom value."""
    labels = [label for headroom, label, _ in rows if headroom == HEADROOMS[0]]
    for index, (headroom, color) in enumerate(zip(HEADROOMS, HEADROOM_BLUES)):
        values = [scale * m[metric] for h, _, m in rows if h == headroom]
        offsets = [x + (index - 1.5) * 0.2 for x in range(len(labels))]
        ax.bar(offsets, values, width=0.18, color=color, label=f"{headroom}% headroom")
    ticks = [label.split()[-1] for label in labels[:-1]] + ["contig."]
    ax.set(xticks=range(len(labels)), xticklabels=ticks)
    ax.axvline(len(labels) - 1.5, color=MUTED, lw=0.8, ls=":")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("paged block size (slots), then the contiguous baseline", fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    rows = measure()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED, "hatch.linewidth": 0.8})
    fig = plt.figure(figsize=(13, 13), facecolor=SURFACE, layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 2.7, 2.7])

    allocator = BlockAllocator(NUM_BLOCKS, SIZE)
    for name, tokens in (("A", 6), ("B", 5), ("C", 3)):
        allocator.allocate(name, tokens)
    draw_pool(fig.add_subplot(grid[0, :]), allocator, ["A", "B", "C"],
              "1. allocate A (6 tokens), B (5), C (3); hatched = wasted tail slots")
    allocator.free("B")
    allocator.grow("A", 4)
    draw_pool(fig.add_subplot(grid[1, :]), allocator, ["A", "C"],
              "2. free B, then grow A by 4: it fills its tail and reuses B's first block")
    allocator.allocate("D", 7)
    draw_pool(fig.add_subplot(grid[2, :]), allocator, ["A", "C", "D"],
              "3. allocate D (7): its blocks are not adjacent, and need not be")

    panels = [("completed", "Requests completed", 1.0),
              ("goodput", "Goodput: tokens of completed requests per step", 1.0),
              ("evictions", "Evictions (a missing bar is zero or too small to see)", 1.0),
              ("internal_fragmentation",
               "Empty share of assigned or reserved slots (%)", 100.0)]
    for index, (metric, title, scale) in enumerate(panels):
        ax = fig.add_subplot(grid[3 + index // 2, index % 2])
        draw_metric(ax, rows, metric, title, scale)
        if index == 0:
            handles, names = ax.get_legend_handles_labels()
            ax.set_ylim(top=ax.get_ylim()[1] * 1.18)
            ax.legend(handles, names, frameon=False, fontsize=8.5, ncols=4, loc="upper center")

    fig.suptitle("Paged KV block allocator: mapping (top); measurements on an INVENTED workload "
                 f"(bottom)\npool {POOL_SLOTS} slots, means over seeds {list(SEEDS)}, "
                 f"{environment()}; counts per step, not timings.\nHeadroom: admit only if that "
                 "share of the pool stays free afterwards, same rule for both allocators",
                 fontsize=11.5)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=140, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
