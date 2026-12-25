"""Runs the engine's rope_tables and apply_rope on the RoPE lesson's example and returns the lesson's data."""

import platform

import torch
import transformers
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from scripts.guide import core
from scripts.guide.core import code_lines, find_line, grid_row, show, tensor_info
from scripts.guide.lessons import rope as lesson_source
from src.engine import attention
from tests import test_rope

TABLE_OPERATIONS = ("arange", "div", "getitem", "float", "mul", "cat", "cos", "to", "sin", "to")
APPLY_OPERATIONS = ("chunk", "neg", "cat", "mul", "mul", "add")  # shared (T, d) tables


def tables(position, d, theta, rope_tables=attention.rope_tables):
    return rope_tables(torch.tensor([position]), d, theta, torch.float32)


def score(rope_tables, q, k, query_position, key_position, d, theta):
    """Dot product of the rotated query and key, summed in float64 so that no further FP32 rounding enters."""
    rotated = [attention.apply_rope(v.reshape(1, 1, 1, d), *tables(p, d, theta, rope_tables))
               for v, p in ((q, query_position), (k, key_position))]
    return torch.dot(rotated[0].flatten().double(), rotated[1].flatten().double()).item()


def data():
    lesson, example = lesson_source.LESSON, lesson_source.EXAMPLE
    d, theta, position = example["head_dim"], example["theta"], example["position"]
    x = torch.tensor(example["x"], dtype=torch.float32)
    k = torch.tensor(example["k"], dtype=torch.float32)
    x4 = x.reshape(1, 1, 1, d)

    with core.Recorder(attention.rope_tables, TABLE_OPERATIONS) as table_run:
        cos, sin = tables(position, d, theta)
    core.check_operations(table_run, TABLE_OPERATIONS, attention.rope_tables)
    with core.Recorder(attention.apply_rope, APPLY_OPERATIONS) as apply_run:
        y4 = attention.apply_rope(x4, cos, sin)
    core.check_operations(apply_run, APPLY_OPERATIONS, attention.apply_rope)
    t, a = table_run.steps, apply_run.steps
    inv_freq = table_run.arguments[4][1]              # the speeds that rope_tables multiplied by the position
    (_, l_angles, angles), (_, l_cos, cos_table), (_, l_sin, sin_table) = t[5], t[7], t[9]
    (_, l_rot, rotated_half), (_, l_xcos, x_cos), (_, l_rsin, rot_sin), (_, l_y, y) = a[2], a[3], a[4], a[5]
    y = y.reshape(d)
    if not (torch.equal(cos_table.reshape(d), cos.reshape(d)) and torch.equal(sin_table.reshape(d), sin.reshape(d))
            and torch.equal(y, y4.reshape(d))):
        raise SystemExit("the recorded tensors are not what rope_tables and apply_rope returned")
    cos, sin, angles, rotated_half, x_cos, rot_sin = (v.reshape(-1) for v in (cos, sin, angles, rotated_half, x_cos, rot_sin))

    # References. Hugging Face's own tables and function, and a float64 version written out separately.
    hf_cos, hf_sin = test_rope.hf_tables(torch.tensor([[position]]), d, theta, torch.float32)
    hf = apply_rotary_pos_emb(x4, x4, hf_cos, hf_sin)[0].reshape(d)
    atol, rtol = test_rope.APPLY_TOL[torch.float32]
    if not ((y.double() - hf.double()).abs() <= atol + rtol * hf.double().abs()).all():
        raise SystemExit("apply_rope is outside the test tolerance of Hugging Face's result")
    speed = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    angle64 = torch.cat((position * speed, position * speed))
    x64 = x.double()
    exact = x64 * angle64.cos() + torch.cat((-x64[d // 2:], x64[:d // 2])) * angle64.sin()

    # The break-it edit, applied to the real source: each angle written twice in a row.
    b = lesson["break_it"]
    broken_tables = core.changed_namespace(lesson["module"], b["old"], b["new"])[b["target"]]
    bc, bs = tables(position, d, theta, broken_tables)
    broken = attention.apply_rope(x4, bc, bs).reshape(d)

    (qa, ka), (qb, kb), (qc, kc) = example["pairs"]
    scores = {name: score(attention.rope_tables, x, k, q, n, d, theta) for name, (q, n) in
              (("a", (qa, ka)), ("b", (qb, kb)), ("c", (qc, kc)))}
    scores_broken = {name: score(broken_tables, x, k, q, n, d, theta) for name, (q, n) in (("a", (qa, ka)), ("b", (qb, kb)))}
    plain = torch.dot(x.double(), k.double()).item()
    if qa - ka != qb - kb or qa - ka == qc - kc:
        raise SystemExit("the lesson needs two pairs with the same gap and one with a different gap")
    if abs(scores["a"] - scores["b"]) > 1e-5 or abs(scores["a"] - scores["c"]) < 1e-3:
        raise SystemExit("the relative-position property does not show in this example")
    if abs(scores_broken["a"] - scores_broken["b"]) < 1e-3:
        raise SystemExit("the broken tables still give gap-only scores; the lesson says they do not")
    norm_x, norm_y = x.double().norm().item(), y.double().norm().item()
    if show(norm_x) != show(norm_y):
        raise SystemExit("rotation changed the length of the vector at the precision the lesson shows")

    lines = code_lines(lesson["module"], lesson["functions"])
    def_line = find_line(lines, "def apply_rope(")

    def number(value):  # a single number shown as a one-value row
        return torch.tensor(value, dtype=torch.float64)

    rows = [grid_row("x", "x (query)", x, def_line), grid_row("inv_freq", "inv_freq", inv_freq, find_line(lines, "inv_freq = 1.0 / (theta")),
            grid_row("angles", "angles", angles, l_angles), grid_row("cos", "cos", cos, l_cos), grid_row("sin", "sin", sin, l_sin),
            grid_row("rotated_half", "rotated_half", rotated_half, l_rot), grid_row("x_cos", "x × cos", x_cos, l_xcos),
            grid_row("rot_sin", "rotated_half × sin", rot_sin, l_rsin), grid_row("y", "y (returned)", y, l_y),
            grid_row("score_a", f"score, positions {qa} and {ka}", number(scores["a"]), None),
            grid_row("score_b", f"score, positions {qb} and {kb}", number(scores["b"]), None),
            grid_row("score_c", f"score, positions {qc} and {kc}", number(scores["c"]), None),
            grid_row("score_plain", "score, no rotation", number(plain), None),
            grid_row("hf", "Hugging Face", hf, None, differs_from=y), grid_row("float64", "float64 reference", exact, None),
            grid_row("broken", "angles interleaved", broken, None, differs_from=y),
            grid_row("score_a_broken", f"interleaved, {qa} and {ka}", number(scores_broken["a"]), None),
            grid_row("score_b_broken", f"interleaved, {qb} and {kb}", number(scores_broken["b"]), None)]
    for r in rows:  # a score row stands for the whole vector, so it carries one value
        assert len(r["exact"]) in (1, d // 2, d)
    variables = [
        (1, tensor_info("x", x, def_line)), (1, tensor_info("position_ids", torch.tensor([position]), def_line)),
        (1, {"name": "theta", "shape": "()", "dtype": "float", "values": [show(theta)], "exact": [theta], "line": def_line, "note": ""}),
        (2, tensor_info("inv_freq", inv_freq, find_line(lines, "inv_freq = 1.0 / (theta"))),
        (3, tensor_info("angles", angles, l_angles)), (4, tensor_info("cos", cos, l_cos)), (4, tensor_info("sin", sin, l_sin)),
        (5, tensor_info("rotated_half", rotated_half, l_rot)), (6, tensor_info("(return value)", y, l_y))]

    numbers = {
        "d": d, "pairs": d // 2, "theta": show(theta), "position": position,
        "inv_first": show(inv_freq[0].item()), "inv_last": show(inv_freq[-1].item()),
        "angle_first": show(angles[0].item()), "angle_last": show(angles[d // 2 - 1].item()),
        "norm_x": show(norm_x), "norm_y": show(norm_y),
        "qa": qa, "ka": ka, "qb": qb, "kb": kb, "qc": qc, "kc": kc, "gap_ab": qa - ka, "gap_c": qc - kc,
        "score_a": show(scores["a"]), "score_b": show(scores["b"]), "score_c": show(scores["c"]),
        "score_plain": show(plain), "gap_diff": show(abs(scores["a"] - scores["b"])),
        "hf_matches": int((y == hf).sum()), "hf_max": show((y.double() - hf.double()).abs().max().item()),
        "tol": f"atol = rtol = {atol:g}", "n_broken": int((broken != y).sum()),
        "score_a_broken": show(scores_broken["a"]), "score_b_broken": show(scores_broken["b"])}

    return {
        **{k_: lesson[k_] for k_ in ("id", "title", "module", "walkthrough", "figure", "figure_alt", "legend", "formula", "problem",
                                     "concept", "break_it", "questions", "elsewhere")},
        "computed_with": f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
                         f"Python {'.'.join(platform.python_version_tuple()[:2])}, CPU",
        "columns": d, "rows": rows, "variables": [{**v, "step": s} for s, v in variables], "code": lines, "numbers": numbers,
        "steps": [{"title": s["title"], "rows": s["rows"], "text": s["text"].format(**numbers),
                   "notice": s.get("notice", "").format(**numbers),
                   "lines": [find_line(lines, anchor) for anchor in s["highlight"]]} for s in lesson["steps"]],
    }
