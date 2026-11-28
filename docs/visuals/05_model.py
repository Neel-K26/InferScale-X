"""Figure for src/engine/model.py: what cached and uncached greedy decoding feed the model.

Run from the repo root:  .venv/bin/python docs/visuals/05_model.py
Input lengths are captured from real greedy_decode calls. This counts tokens, not time.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.decoder import ModelConfig
from src.engine.model import LlamaModel, greedy_decode

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
MODES = {"cached": (True, "#2a78d6"), "uncached": (False, "#eb6834")}
PROMPT, NEW_TOKENS = 5, 8


def run(use_cache):
    model, fed = LlamaModel(ModelConfig()), []
    model.register_forward_pre_hook(lambda module, args: fed.append(args[0].shape[1]))
    ids = torch.arange(1, PROMPT + 1)[None]
    return fed, greedy_decode(model, ids, NEW_TOKENS, use_cache=use_cache)[0].tolist()


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    results = {name: run(flag) for name, (flag, _) in MODES.items()}
    ids = results["cached"][1]
    assert ids == results["uncached"][1], "cached and uncached token IDs differ"

    fig, ax = plt.subplots(figsize=(11, 5), facecolor=SURFACE, layout="constrained")
    for offset, (name, (_, color)) in zip((-0.2, 0.2), MODES.items()):
        fed = results[name][0]
        bars = ax.bar([c + offset for c in range(1, len(fed) + 1)], fed, width=0.38, color=color,
                      label=f"{name}: {sum(fed)} tokens fed in total")
        ax.bar_label(bars, fontsize=9, color=INK, padding=2)
    ax.set(xticks=range(1, NEW_TOKENS + 1), xlabel="forward call (1 = prompt)",
           ylabel="tokens in model input")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Greedy decoding: prompt of {PROMPT}, {NEW_TOKENS} new tokens (token counts, not timings)\n"
                 f"Both modes generated the same IDs: {ids[PROMPT:]}", fontsize=11)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
