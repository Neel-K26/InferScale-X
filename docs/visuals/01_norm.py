"""Figure for src/engine/norm.py: what RMSNorm does to one vector, and what the second rounding costs.

Run from the repo root:  .venv/bin/python -m scripts.guide.build   (data)
                         .venv/bin/python docs/visuals/01_norm.py   (figure)
Every value comes from running the engine on the lesson's example (BF16, chosen for illustration).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.guide.build import rmsnorm_data

INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def main():
    data = rmsnorm_data()
    rows = {row["key"]: row["exact"] for row in data["rows"]}
    features = range(data["columns"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), facecolor=SURFACE, layout="constrained")

    for offset, key, label, colour in ((-0.27, "x", "input x", BLUE), (0.0, "normalized", "normalized", ORANGE),
                                       (0.27, "y", "output y = weight × normalized", GREEN)):
        top.bar([f + offset for f in features], rows[key], width=0.25, color=colour, label=label)
    top.set_title("RMSNorm on one vector: divide by the root mean square, then multiply by a learned weight", color=INK)
    top.axhline(0, color=MUTED, lw=0.8)

    for offset, key, label, colour in ((-0.18, "y", "rounded twice (our order, and Hugging Face's)", BLUE),
                                       (0.18, "once", "rounded once (changed copy of the code)", ORANGE)):
        errors = [abs(a - b) for a, b in zip(rows[key], rows["float64"])]
        bottom.bar([f + offset for f in features], errors, width=0.34, color=colour, label=label)
    bottom.set_title("Distance of each BF16 output from the float64 reference", color=INK)

    for axis in (top, bottom):
        axis.set_xticks(list(features))
        axis.set_xlabel("feature", color=MUTED)
        axis.tick_params(colors=MUTED)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    fig.supxlabel("Example values chosen for illustration. " + data["computed_with"] + ".", fontsize=8, color=MUTED)
    target = Path(__file__).with_suffix(".png")
    fig.savefig(target, dpi=150)
    print("saved", target)


if __name__ == "__main__":
    main()
