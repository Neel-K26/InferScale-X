"""Figure for src/engine/loader.py: where the checkpoint's bytes go, and what tying saves.

Run from the repo root:  .venv/bin/python docs/visuals/06_loader.py
Reads only the header of the downloaded model.safetensors, never the weights.
"""

import json
import struct
import sys
from math import prod
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.download_qwen import local_snapshot

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
STORED, SAVED = "#2a78d6", "#eb6834"
GROUPS = [  # (label, test on the tensor name), first match wins
    ("token embedding", lambda n: n.endswith("embed_tokens.weight")),
    ("MLP, all layers", lambda n: ".mlp." in n),
    ("q/k/v/o weights", lambda n: ".self_attn." in n and n.endswith(".weight")),
    ("q/k/v biases (new)", lambda n: n.endswith(".bias")),
    ("RMSNorm weights", lambda n: "norm" in n),
]


def read_header(path):
    """safetensors layout: 8-byte little-endian header length, then a JSON header."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    return header


def main():
    snapshot = local_snapshot()
    if snapshot is None:
        raise SystemExit("weights not downloaded: run python -m scripts.download_qwen")
    header = read_header(snapshot / "model.safetensors")
    totals = {label: [0, 0] for label, _ in GROUPS}  # [bytes, tensors]
    parameters = 0
    for name, info in header.items():
        label = next(label for label, test in GROUPS if test(name))
        begin, end = info["data_offsets"]
        totals[label][0] += end - begin
        totals[label][1] += 1
        parameters += prod(info["shape"])
    embedding = totals["token embedding"][0]
    assert "lm_head.weight" not in header

    labels = [f"{label}\n{count} tensor{'s' if count > 1 else ''}"
              for label, (_, count) in totals.items()] + ["lm_head\n0 stored: tied"]
    sizes = [size / 1e6 for size, _ in totals.values()] + [embedding / 1e6]
    colors = [STORED] * len(totals) + [SURFACE]

    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(11, 5), facecolor=SURFACE, layout="constrained")
    bars = ax.barh(labels, sizes, color=colors, height=0.65)
    bars[-1].set(edgecolor=SAVED, linewidth=2, linestyle="--")
    texts = [f"{s:,.1f} MB" if s >= 0.1 else f"{s * 1000:,.0f} KB" for s in sizes[:-1]]
    ax.bar_label(bars, labels=texts + [f"{sizes[-1]:,.1f} MB not stored: it reuses the embedding"],
                 padding=4, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, max(sizes) * 1.25), xlabel="BF16 bytes in model.safetensors (MB = 10⁶ bytes)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    stored_mb = sum(sizes[:-1])
    ax.set_title(f"Qwen2.5-0.5B checkpoint: {len(header)} tensors, {parameters:,} parameters, "
                 f"{stored_mb:,.1f} MB\nLoader: strip 'model.', point lm_head.weight at "
                 "embed_tokens.weight, assign without copying", fontsize=11)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150, facecolor=SURFACE)
    print(f"saved {target}")


if __name__ == "__main__":
    main()
