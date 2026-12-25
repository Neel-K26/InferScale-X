"""Builds the study guide:  python -m scripts.guide.build

Runs the real engine on each lesson's example, records the tensors it produces and the source line of each,
and writes docs/guide/<lesson>.md plus the data files of the step-through page in docs/guide/site/data/.
"""

import ast
import inspect
import json
import platform
from pathlib import Path

import torch
import transformers
from torch.overrides import TorchFunctionMode
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from scripts.guide.lessons import rmsnorm
from src.engine import norm

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "guide"

# Every module of the guide, in reading order. Only those with a builder are written.
MODULES = [("rmsnorm", "RMSNorm"), ("rope", "RoPE"), ("gqa", "GQA attention"), ("kv-cache", "Dense KV cache"),
           ("decoder", "Decoder and model"), ("verification", "Verification method"),
           ("allocator", "Block allocator and fragmentation"), ("paged-cache", "Paged cache"),
           ("measurement", "Measurement method"), ("results", "Reading the results")]

# The operations rms_norm performs, in order. The build stops if the engine ever does something else.
OPERATIONS = ("to", "pow", "mean", "add", "rsqrt", "mul", "to", "mul")


class Recorder(TorchFunctionMode):
    """Keeps each tensor produced by `function`, with the line of its source file that produced it."""

    def __init__(self, function):
        super().__init__()
        self.code, self.steps = function.__code__, []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "").strip("_")
        if name in OPERATIONS:
            frame = inspect.currentframe().f_back
            if frame is not None and frame.f_code is self.code:
                self.steps.append((name, frame.f_lineno, result.clone()))
        return result


def trace(x, weight, eps):
    with Recorder(norm.rms_norm) as recorder:
        output = norm.rms_norm(x, weight, eps)
    if tuple(name for name, _, _ in recorder.steps) != OPERATIONS:
        raise SystemExit(f"rms_norm performed {[n for n, _, _ in recorder.steps]}, expected {list(OPERATIONS)}")
    if not torch.equal(recorder.steps[-1][2], output):
        raise SystemExit("the recorded result is not what rms_norm returned")
    return recorder.steps


def changed_copy(old, new):
    """rms_norm with the lesson's "break it" edit applied, compiled from the real source."""
    source = (ROOT / "src" / "engine" / "norm.py").read_text()
    before = "\n".join(old)
    if source.count(before) != 1:
        raise SystemExit("the break-it lines are no longer in norm.py exactly once")
    namespace = {"__name__": "norm_changed"}
    exec(compile(source.replace(before, "\n".join(new)), "norm_changed.py", "exec"), namespace)
    return namespace["rms_norm"]


def show(value):
    return f"{value:.6g}"


def tensor_info(name, tensor, line, note=""):
    values = tensor.to(torch.float64).reshape(-1).tolist()
    return {"name": name, "shape": str(tuple(tensor.shape)), "dtype": str(tensor.dtype).replace("torch.", ""),
            "values": [show(v) for v in values], "exact": values, "line": line, "note": note}


def code_lines(function_name):
    """The function's real source lines, without its docstring."""
    source = (ROOT / "src" / "engine" / "norm.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    doc = node.body[0]
    lines = source.splitlines()
    skipped = range(doc.lineno, doc.end_lineno + 1)
    return [{"n": n, "text": lines[n - 1]} for n in range(node.lineno, node.end_lineno + 1) if n not in skipped]


def find_line(lines, anchor):
    found = [line["n"] for line in lines if anchor in line["text"]]
    if len(found) != 1:
        raise SystemExit(f"anchor {anchor!r} matches lines {found}; it must match exactly one")
    return found[0]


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

    def row(key, label, tensor, line, differs_from=None):
        info = tensor_info(key, tensor, line)
        marks = [] if differs_from is None else (tensor.double() != differs_from.double()).nonzero().flatten().tolist()
        return {"key": key, "label": label, "dtype": info["dtype"], "values": info["values"], "exact": info["exact"],
                "line": line, "marked": marks}

    def_line = find_line(code_lines(lesson["function"]), "def rms_norm(")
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

    lines = code_lines(lesson["function"])
    return {
        **{k: lesson[k] for k in ("id", "title", "module", "walkthrough", "figure", "formula", "problem", "concept",
                                  "break_it", "questions", "elsewhere")},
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


def markdown(data):
    out = [f"# {data['title']}", "",
           f"<!-- Generated by scripts/guide/build.py from scripts/guide/lessons/{data['id']}.py. Do not edit by hand. -->", "",
           f"Tags: **computed** = our code, run by the build ({data['computed_with']}). **measured** = from a committed "
           "result file. **background** = general knowledge, not something we measured.", "",
           "[Step-through page](site/index.html#/" + data["id"] + "/1) (open the file from a clone of the repository)", "",
           "## 1. The problem", ""]
    out += [f"- *({tag})* {text}" for tag, text in data["problem"]]
    out += ["", "## 2. Concept and math", "", f"    {data['formula']}", ""]
    out += [f"- *({tag})* {text}" for tag, text in data["concept"]]
    out += ["", "## 3. Steps *(computed)*", ""]
    shown = []
    for number, step in enumerate(data["steps"], 1):
        shown += step["rows"]
        out += [f"### Step {number}: {step['title']}", "", step["text"], ""]
        if step["notice"]:
            out += [f"> **Notice.** {step['notice']}", ""]
        out += ["| | " + " | ".join(str(i) for i in range(data["columns"])) + " |", "|---" * (data["columns"] + 1) + "|"]
        for row in (r for r in data["rows"] if r["key"] in shown):
            cells = [v + (" ≠" if i in row["marked"] else "") for i, v in enumerate(row["values"])]
            cells += [""] * (data["columns"] - len(cells))  # a single value for the whole vector
            new = "▸ " if row["key"] in step["rows"] else ""
            out.append(f"| {new}{row['label']} ({row['dtype']}) | " + " | ".join(cells) + " |")
        out += ["", f"Code: `{data['module']}` line(s) {', '.join(map(str, step['lines']))}.", ""]
    out += ["▸ marks what the step adds; ≠ marks a value that rounding changed or that differs from `y`.", "",
            "## 4. Walkthrough and figure", "", f"- [Line-by-line walkthrough](../{data['walkthrough']})", "",
            f"![x, the normalized values and the output; and the error of rounding twice or once](../{data['figure']})", ""]
    b = data["break_it"]
    out += ["## 5. Break it", "", b["intro"], "", f"In `{data['module']}`, replace", "", "```python", *b["old"], "```", "",
            "with", "", "```python", *b["new"], "```", "", "then run", "", "```bash", b["command"], "```", "",
            "<details><summary>What you should see</summary>", "", b["expect"], "", "</details>", "", b["undo"], "",
            "## 6. Explain it back", ""]
    for question, answer in data["questions"]:
        out += [f"**{question}**", "", "<details><summary>Model answer</summary>", "", answer, "", "</details>", ""]
    out += ["## 7. In vLLM and on AMD hardware", ""]
    for tag, text, links in data["elsewhere"]:
        refs = ", ".join(f"[{label}]({url if url.startswith('http') else '../' + url})" for label, url in links)
        out.append(f"- *({tag})* {text} ({refs})")
    return "\n".join(out) + "\n"


def script(statement, value):
    # A .js file, not .json: a page opened from a folder may load scripts but may not fetch files.
    return ("// Generated by scripts/guide/build.py. Do not edit.\n"
            + statement.format(json.dumps(value, indent=1, ensure_ascii=False)) + "\n")


def outputs():
    """{path: content} of every generated file."""
    data = rmsnorm_data()
    written = {data["id"]}
    modules = [{"id": i, "title": t, "written": i in written} for i, t in MODULES]
    return {
        GUIDE / "rmsnorm.md": markdown(data),
        GUIDE / "site" / "data" / "rmsnorm.js": script(
            'window.GUIDE_LESSONS = window.GUIDE_LESSONS || {{}};\nwindow.GUIDE_LESSONS["rmsnorm"] = {};', data),
        GUIDE / "site" / "data" / "modules.js": script("window.GUIDE_MODULES = {};", modules),
    }


if __name__ == "__main__":
    for path, content in outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        print("wrote", path.relative_to(ROOT))
