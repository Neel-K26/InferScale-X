"""Builds the study guide:  python -m scripts.guide.build

Runs the real engine on each lesson's example, records the tensors it produces and the source line of each,
and writes docs/guide/<lesson>.md plus the data files of the step-through page in docs/guide/site/data/.
"""

import platform

import torch
import transformers
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from scripts.guide import core
from scripts.guide.builders import gqa, rope
from scripts.guide.core import GUIDE, ROOT, code_lines, find_line, grid_row, markdown, script, show, tensor_info
from scripts.guide.lessons import rmsnorm
from src.engine import norm

# Every module of the guide, in reading order. Only those with a builder are written.
MODULES = [("rmsnorm", "RMSNorm"), ("rope", "RoPE"), ("gqa", "GQA attention"), ("kv-cache", "Dense KV cache"),
           ("decoder", "Decoder and model"), ("verification", "Verification method"),
           ("allocator", "Block allocator and fragmentation"), ("paged-cache", "Paged cache"),
           ("measurement", "Measurement method"), ("results", "Reading the results")]

# The operations rms_norm performs, in order. The build stops if the engine ever does something else.
OPERATIONS = ("to", "pow", "mean", "add", "rsqrt", "mul", "to", "mul")


def trace(x, weight, eps):
    with core.Recorder(norm.rms_norm, OPERATIONS) as recorder:
        output = norm.rms_norm(x, weight, eps)
    core.check_operations(recorder, OPERATIONS, norm.rms_norm)
    if not torch.equal(recorder.steps[-1][2], output):
        raise SystemExit("the recorded result is not what rms_norm returned")
    return recorder.steps


def changed_copy(old, new):
    """rms_norm with the lesson's "break it" edit applied, compiled from the real source."""
    return core.changed_namespace("src/engine/norm.py", old, new)["rms_norm"]


def rmsnorm_data():
    lesson, example = rmsnorm.LESSON, rmsnorm.EXAMPLE
    x = torch.tensor(example["x"], dtype=torch.bfloat16)
    weight = torch.tensor(example["weight"], dtype=torch.bfloat16)
    eps = example["eps"]
    steps = trace(x, weight, eps)
    (_, l_fp32, x_fp32), (_, l_sq, square), (_, l_mean, mean_square), _, (_, l_inv, inv_rms), \
        (_, l_scaled, scaled), (_, l_round, normalized), (_, l_y, y) = steps

    hf_layer = LlamaRMSNorm(len(x), eps=eps)
    hf_layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    with torch.no_grad():
        hf = hf_layer(x.clone())
    x64, w64 = x.to(torch.float64), weight.to(torch.float64)
    exact = w64 * x64 / torch.sqrt(x64.pow(2).mean() + eps)
    once = changed_copy(lesson["break_it"]["old"], lesson["break_it"]["new"])(x, weight, eps)

    row = grid_row

    def_line = find_line(code_lines("src/engine/norm.py", [lesson["function"]]), "def rms_norm(")
    rows = [row("x", "x", x, def_line), row("weight", "weight", weight, def_line),
            row("square", "x squared", square, l_sq), row("mean_square", "mean_square", mean_square, l_mean),
            row("inv_rms", "inv_rms", inv_rms, l_inv), row("scaled", "x × inv_rms", scaled, l_scaled),
            row("normalized", "normalized", normalized, l_round, differs_from=scaled),
            row("y", "y (returned)", y, l_y),
            row("hf", "Hugging Face", hf, None, differs_from=y), row("float64", "float64 reference", exact, None),
            row("once", "rounded once", once, None, differs_from=y)]
    variables = [  # (appears at step, name as in the code, tensor, line)
        (1, tensor_info("x", x, def_line)), (1, tensor_info("weight", weight, def_line)),
        (1, {"name": "eps", "shape": "()", "dtype": "float", "values": [show(eps)], "exact": [eps], "line": def_line, "note": ""}),
        (2, tensor_info("x_fp32", x_fp32, l_fp32)),
        (3, tensor_info("mean_square", mean_square, l_mean)), (4, tensor_info("inv_rms", inv_rms, l_inv)),
        (5, tensor_info("normalized", normalized, l_round)), (6, tensor_info("(return value)", y, l_y))]

    numbers = {"D": len(x), "eps": show(eps), "mean_square": show(mean_square.item()), "inv_rms": show(inv_rms.item()),
               "n_first_rounding": int((normalized.double() != scaled.double()).sum()),
               "n_once_differs": int((once != y).sum()),
               "n_once_closer": int(((once != y) & ((once.double() - exact).abs() < (y.double() - exact).abs())).sum())}
    if not torch.equal(hf, y):
        raise SystemExit("the lesson says Hugging Face matches bit for bit, and it does not")

    lines = code_lines("src/engine/norm.py", [lesson["function"]])
    return {
        **{k: lesson[k] for k in ("id", "title", "module", "walkthrough", "figure", "formula", "problem", "concept",
                                  "break_it", "questions", "elsewhere", "figure_alt", "legend")},
        # Release numbers only (no Python patch version, build suffix or CPU architecture), so the generated
        # files are the same on every machine that has the pinned requirements.
        "computed_with": f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
                         f"Python {'.'.join(platform.python_version_tuple()[:2])}, CPU",
        "columns": len(x), "rows": rows, "variables": [{**v, "step": s} for s, v in variables], "code": lines,
        "numbers": numbers,
        "steps": [{"title": s["title"], "rows": s["rows"], "text": s["text"].format(**numbers),
                   "notice": s.get("notice", "").format(**numbers),
                   "lines": [find_line(lines, a) for a in s["highlight"]]} for s in lesson["steps"]],
    }


BUILDERS = {"rmsnorm": rmsnorm_data, "rope": rope.data, "gqa": gqa.data}  # lesson id -> function that runs the engine and returns the lesson


def lesson_data():
    return {lesson_id: builder() for lesson_id, builder in BUILDERS.items()}


def outputs():
    """{path: content} of every generated file."""
    lessons = lesson_data()
    modules = [{"id": i, "title": t, "written": i in lessons} for i, t in MODULES]
    files = {GUIDE / "site" / "data" / "modules.js": script("window.GUIDE_MODULES = {};", modules)}
    for lesson_id, data in lessons.items():
        files[GUIDE / f"{lesson_id}.md"] = markdown(data)
        files[GUIDE / "site" / "data" / f"{lesson_id}.js"] = script(
            'window.GUIDE_LESSONS = window.GUIDE_LESSONS || {{}};\nwindow.GUIDE_LESSONS["' + lesson_id + '"] = {};', data)
    return files


if __name__ == "__main__":
    for path, content in outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        print("wrote", path.relative_to(ROOT))
