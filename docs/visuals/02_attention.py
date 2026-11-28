"""Figure for src/engine/attention.py: RoPE rotation and the causal mask with a cache.

Run from the repo root:  .venv/bin/python docs/visuals/02_attention.py
Writes docs/visuals/02_attention.png. Plotted values come from calling the code.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.attention import apply_rope, causal_gqa_attention, rope_tables

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
POSITION_BLUES = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]  # positions 0..3, light to dark
WEIGHT_MAP = LinearSegmentedColormap.from_list("weight", [SURFACE, "#84b9f3", "#2370cd", "#0e3d7e"])
D, THETA = 8, 1e4  # RoPE panels
P, T = 5, 4  # mask panels: 5 cached tokens, 4 new ones


def rotated_vectors():
    """apply_rope on a vector whose pairs all start at (1, 0), for positions 0..3."""
    positions = torch.arange(4)
    cos, sin = rope_tables(positions, D, THETA, torch.float32)
    x = torch.zeros(1, 1, len(positions), D)
    x[..., : D // 2] = 1.0
    return apply_rope(x, cos, sin)[0, 0]  # (4, D)


def plot_rotation(ax, out, pair):
    step = THETA ** (-2 * pair / D)  # radians per position, from the formula
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRID, lw=1))
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    # Slow pairs overlap, so their labels are spread out with leader lines.
    spread = step < 0.5
    for p, color in enumerate(POSITION_BLUES):
        a, b = out[p, pair].item(), out[p, pair + D // 2].item()
        ax.annotate("", xy=(a, b), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, shrinkA=0, shrinkB=0))
        label_at = (1.27, -0.12 + 0.19 * p) if spread else (1.2 * a, 1.2 * b)
        ax.annotate(f"p={p}", xy=(a, b), xytext=label_at, color=INK, fontsize=9,
                    ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6) if spread else None)
    ax.set(xlim=(-1.45, 1.55), ylim=(-1.4, 1.4), aspect="equal",
           xlabel=f"x[{pair}]", ylabel=f"x[{pair + D // 2}]")
    ax.set_title(f"Pair {pair}: (x[{pair}], x[{pair + D // 2}]) turns {step:g} rad per position",
                 fontsize=10, color=INK)


def attention_weights():
    """Weights from causal_gqa_attention itself, read through one-hot values.

    q = k = 0 gives equal scores, and v[j] = one-hot(j) makes out[i, j] equal
    to the weight query i puts on key j.
    """
    S = P + T
    d = S + S % 2  # RoPE needs an even head dimension
    zeros = torch.zeros(1, 1, T, d)
    one_hot = torch.eye(S, d)[None, None]
    cos, sin = rope_tables(torch.arange(P, S), d, THETA, torch.float32)
    past = (torch.zeros(1, 1, P, d), one_hot[:, :, :P])
    out, _ = causal_gqa_attention(zeros, zeros, one_hot[:, :, P:], cos, sin, past_kv=past)
    ours = out[0, 0, :, :S]
    sdpa = F.scaled_dot_product_attention(zeros, torch.zeros(1, 1, S, d), one_hot, is_causal=True)
    return ours, sdpa[0, 0, :, :S]


def plot_weights(ax, weights, title):
    S = P + T
    ax.imshow(weights.numpy(), cmap=WEIGHT_MAP, vmin=0, vmax=1)
    for i in range(T):
        for j in range(S):
            w = weights[i, j].item()
            ax.text(j, i, f"{w:.2f}" if w else "×", ha="center", va="center",
                    fontsize=8, color=SURFACE if w > 0.45 else (INK if w else MUTED))
    ax.set_xticks(range(S), [str(j) for j in range(S)])
    ax.set_yticks(range(T), [f"{P + i}" for i in range(T)])
    ax.set_xticks([j - 0.5 for j in range(1, S)], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, T)], minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    ax.axvline(P - 0.5, color=INK, lw=1.5, ls="--")
    ax.text((P - 1) / 2, -0.75, f"cached keys (P={P})", ha="center", fontsize=9, color=MUTED)
    ax.text(P + (T - 1) / 2, -0.75, f"new keys (T={T})", ha="center", fontsize=9, color=MUTED)
    ax.set_xlabel("key position j")
    ax.set_ylabel("query position")
    ax.set_title(title, fontsize=10, color=INK, pad=22)


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(12, 9), facecolor=SURFACE, layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])

    out = rotated_vectors()
    plot_rotation(fig.add_subplot(grid[0, 0]), out, pair=0)
    plot_rotation(fig.add_subplot(grid[0, 1]), out, pair=1)

    ours, sdpa = attention_weights()
    plot_weights(fig.add_subplot(grid[1, 0]), ours,
                 "causal_gqa_attention: query at P+i sees keys 0..P+i")
    plot_weights(fig.add_subplot(grid[1, 1]), sdpa,
                 "SDPA is_causal=True: upper-left aligned, wrong with a cache")

    fig.suptitle(f"RoPE rotation (d={D}, theta={THETA:g}) and attention weights with a KV cache\n"
                 "Bottom: all scores equal, so each visible key gets equal weight; × = zero weight",
                 fontsize=12, color=INK)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
