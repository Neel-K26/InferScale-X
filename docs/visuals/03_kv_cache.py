"""Figure for src/engine/kv_cache.py: how the KV cache grows over greedy decode steps.

Run from the repo root:  .venv/bin/python docs/visuals/03_kv_cache.py
Lengths and bytes are read from a real KVCache while our tiny model decodes.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.decoder import ModelConfig
from src.engine.kv_cache import KVCache
from src.engine.model import LlamaModel

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
OLD, NEW = "#84b9f3", "#0e3d7e"  # already cached / appended in this call
SERIES = {"FP32": (torch.float32, "#2a78d6"), "BF16": (torch.bfloat16, "#eb6834")}
PROMPT, NEW_TOKENS, B = 5, 8, 1


def decode_trace(dtype):
    """(stored length, total bytes) after each forward call of a cached greedy decode."""
    config = ModelConfig()
    model, cache = LlamaModel(config).to(dtype), KVCache(config.num_layers)
    step_input = torch.arange(1, PROMPT + 1).repeat(B, 1)
    trace = []
    with torch.no_grad():
        for _ in range(NEW_TOKENS):
            step_input = model(step_input, cache)[:, -1].argmax(-1, keepdim=True)
            trace.append((cache.seq_len(), cache.memory_bytes()))
    return config, trace


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE, layout="constrained")
    traces = {name: decode_trace(dtype) for name, (dtype, _) in SERIES.items()}
    config, trace = traces["FP32"]
    calls = range(1, len(trace) + 1)

    previous = 0
    for call, (length, _) in zip(calls, trace):
        for start, width, color in ((0, previous, OLD), (previous, length - previous, NEW)):
            for token in range(start, start + width):
                left.barh(call, 0.9, left=token + 0.05, height=0.75, color=color)
        left.text(length + 0.3, call, f"S={length}", va="center", fontsize=9)
        previous = length
    left.set(xlim=(0, previous + 2.5), yticks=list(calls), xlabel="token slots stored per layer",
             ylabel="forward call (1 = prompt)")
    left.invert_yaxis()
    left.legend(handles=[Patch(color=OLD, label="already cached"), Patch(color=NEW, label="appended")],
                frameon=False, fontsize=9, loc="upper right")
    left.set_title("Each call appends its input tokens", fontsize=11)

    for name, (_, color) in SERIES.items():
        values = [bytes_ / 1024 for _, bytes_ in traces[name][1]]
        right.plot(list(calls), values, color=color, lw=2, marker="o", ms=6, label=name)
        right.text(len(trace) + 0.2, values[-1], f"{name}\n{values[-1]:g} KiB", va="center", fontsize=9)
    right.set(xlim=(0.6, len(trace) + 1.4), ylim=(0, None), xticks=list(calls),
              xlabel="forward call (1 = prompt)", ylabel="cache.memory_bytes() (KiB, all layers)")
    right.grid(axis="y", color=GRID)
    right.legend(frameon=False, loc="upper left")
    right.set_title("Logical bytes = layers × 2 × B × K × S × d × itemsize", fontsize=11)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"KV cache growth: prompt of {PROMPT}, {NEW_TOKENS} new tokens "
                 f"(B={B}, layers={config.num_layers}, K={config.num_kv_heads}, d={config.head_dim})\n"
                 "The last generated token is never fed back, so it is not cached", fontsize=12)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
