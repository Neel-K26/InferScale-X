"""Figure for src/engine/block_allocator.py: block tables, and fragmentation by block size.

Run from the repo root:  .venv/bin/python docs/visuals/07_block_allocator.py
The top panels read a real BlockAllocator. The bottom panels come from
scripts/measure_fragmentation.py (a SYNTHETIC workload; slot counts, not speed).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.measure_fragmentation import POOL_SLOTS, SEEDS, environment, measure
from src.engine.block_allocator import BlockAllocator

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
OWNERS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#6a4ce2"}
BLUE, ORANGE = "#2a78d6", "#eb6834"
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


def main():
    rows = measure()
    paged, baseline = rows[:-1], rows[-1][1]
    sizes = [label.split()[-1] for label, _ in paged]
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED, "hatch.linewidth": 0.8})
    fig = plt.figure(figsize=(13, 10), facecolor=SURFACE, layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 3.6])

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

    x = range(len(sizes))
    left = fig.add_subplot(grid[3, 0])
    for metric, name, color in (("utilisation", "utilisation", BLUE),
                                ("internal_fragmentation", "internal fragmentation", ORANGE)):
        values = [100 * m[metric] for _, m in paged]
        left.plot(x, values, color=color, lw=2, marker="o", ms=7, label=f"paged: {name}")
        left.axhline(100 * baseline[metric], color=color, lw=1.5, ls="--",
                     label=f"contiguous: {name}")
        for i in (0, len(sizes) - 1):
            left.annotate(f"{values[i]:.0f}%", (i, values[i]), textcoords="offset points",
                          xytext=(0, 8), ha="center", fontsize=9, color=INK)
    left.set(xticks=list(x), xticklabels=sizes, ylim=(-4, 118), xlabel="block size (token slots)",
             ylabel="percent (mean over steps)")
    left.legend(frameon=False, fontsize=8.5, ncols=2, loc="upper center")
    left.set_title("Pool occupancy and waste", fontsize=10.5)

    right = fig.add_subplot(grid[3, 1])
    completed = [m["completed"] for _, m in paged] + [baseline["completed"]]
    ticks = [f"{size}\n{m['evictions']:.0f}" for size, (_, m) in zip(sizes, paged)]
    bars = right.bar(ticks + ["contig.\n0"], completed, color=[BLUE] * len(sizes) + [MUTED])
    right.bar_label(bars, labels=[f"{c:.0f}" for c in completed], fontsize=9, color=INK)
    right.set(ylim=(0, max(completed) * 1.12), xlabel="block size (top line) and evictions (second line)",
              ylabel="requests completed")
    right.set_title("Work actually finished: evicted requests start over", fontsize=10.5)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Paged KV block allocator: mapping (top) and a SYNTHETIC churn workload (bottom)\n"
                 f"pool {POOL_SLOTS} slots, seeds {list(SEEDS)}, {environment()}; counts, not timings. "
                 "Greedy admission with eviction on failed growth.", fontsize=11.5)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=140, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
