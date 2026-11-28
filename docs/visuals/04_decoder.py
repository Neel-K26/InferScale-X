"""Figure for src/engine/decoder.py: the pre-norm block's data flow and tensor shapes.

Run from the repo root:  .venv/bin/python docs/visuals/04_decoder.py
The shapes in the boxes are captured with forward hooks from a real cached step.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Circle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.engine.attention import rope_tables
from src.engine.decoder import DecoderLayer, ModelConfig

INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
NORM_FILL, WORK_FILL, EDGE = "#e8f1fd", "#b6d5f8", "#2370cd"
B, T, P = 2, 1, 5  # one new token on top of 5 cached ones


def captured_shapes():
    config = ModelConfig()
    layer, shapes = DecoderLayer(config), {}
    names = ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
    for name in names:
        def hook(module, inputs, output, name=name):
            shapes[name] = tuple((output[0] if isinstance(output, tuple) else output).shape)
        getattr(layer, name).register_forward_hook(hook)
    tables = lambda start, n: rope_tables(torch.arange(start, start + n), config.head_dim,
                                          config.rope_theta, torch.float32)
    with torch.no_grad():
        _, past = layer(torch.randn(B, P, config.hidden_size), *tables(0, P))
        out, present = layer(torch.randn(B, T, config.hidden_size), *tables(P, T), past)
    shapes["out"] = tuple(out.shape)
    return config, shapes, tuple(past[0].shape), tuple(present[0].shape)


def main():
    config, shapes, past_shape, present_shape = captured_shapes()
    fig, ax = plt.subplots(figsize=(12, 4.0), facecolor=SURFACE)
    ax.set(xlim=(0, 24), ylim=(1, 8.4))
    ax.axis("off")
    stream, branch = 2.6, 6.0

    def box(x, title, shape, fill):
        ax.add_patch(FancyBboxPatch((x - 1.55, branch - 0.9), 3.1, 1.8, fc=fill, ec=EDGE,
                                    boxstyle="round,pad=0.05,rounding_size=0.2"))
        ax.text(x, branch + 0.3, title, ha="center", va="center", fontsize=10, color=INK)
        ax.text(x, branch - 0.4, f"→ {shape}", ha="center", va="center", fontsize=9, color=MUTED)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))

    ax.plot([0.8, 22.6], [stream, stream], color=INK, lw=2.2, zorder=0)
    arrow((22.0, stream), (22.8, stream))
    for split, norm_x, work_x, join, norm, work, label in (
        (1.8, 3.8, 8.0, 10.4, "input_layernorm", "self_attn", "GQA with RoPE"),
        (12.8, 14.8, 19.0, 21.2, "post_attention_layernorm", "mlp", "SwiGLU MLP"),
    ):
        ax.plot([split, split], [stream, branch], color=INK, lw=1.4)
        arrow((split, branch), (norm_x - 1.6, branch))
        box(norm_x, "RMSNorm", shapes[norm], NORM_FILL)
        arrow((norm_x + 1.6, branch), (work_x - 1.6, branch))
        box(work_x, label, shapes[work], WORK_FILL)
        ax.plot([work_x + 1.6, join], [branch, branch], color=INK, lw=1.4)
        arrow((join, branch), (join, stream + 0.45))
        ax.add_patch(Circle((join, stream), 0.4, fc=SURFACE, ec=INK, lw=1.4))
        ax.text(join, stream, "+", ha="center", va="center", fontsize=14, color=INK)

    ax.text(0.8, stream - 0.8, f"x  {(B, T, config.hidden_size)}", fontsize=10, color=INK)
    ax.text(22.8, stream - 0.8, f"out  {shapes['out']}", fontsize=10, ha="right", color=INK)
    ax.text(12.0, stream - 0.8, "residual stream", fontsize=9, ha="center", color=MUTED)
    ax.text(8.0, 7.9, f"past K, V {past_shape}  →  present {present_shape}",
            ha="center", fontsize=9.5, color=INK)
    arrow((8.0, 7.6), (8.0, 7.0))
    ax.set_title(f"Decoder block, one cached step (B={B}, T={T}, P={P}): "
                 "each branch normalises first, then adds back", fontsize=12, color=INK)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    print(f"saved {target}")


if __name__ == "__main__":
    main()
