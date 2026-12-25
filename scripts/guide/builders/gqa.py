"""Runs the engine's causal_gqa_attention on the GQA lesson's example and returns the lesson's data."""

import platform

import torch
import transformers

from scripts.guide import core
from scripts.guide.core import code_lines, find_line, grid_row, show, tensor_info
from scripts.guide.lessons import gqa as lesson_source
from src.engine import attention
from src.engine.kv_cache import KVCache
from src.engine.loader import config_from_hf
from tests import test_attention
from tests.test_loader import QWEN

OPERATIONS = ("cat", "cat", "repeat_interleave", "repeat_interleave", "transpose", "matmul", "mul", "arange", "arange", "add",
              "getitem", "le", "invert", "masked_fill", "softmax", "to", "matmul")
CACHE_BYTES = 24 * 2 * 8 * 2 * 1024 * 64 * 2  # layers x (K and V) x batch x KV heads x tokens x head size x 2 bytes


def pattern(shape, a_b, shift=0):
    """((index * a + b) mod 9 - 4) / 4 over the flattened tensor: no random numbers, the same on every machine."""
    a, b = a_b
    index = torch.arange(shift, shift + torch.Size(shape).numel())
    return (((index * a + b) % 9 - 4) / 4).reshape(shape).to(torch.float32)


def cache_bytes(config, batch, tokens, heads):
    """KVCache.memory_bytes of a BF16 cache, built from meta tensors so that no memory is allocated."""
    cache = KVCache(config.num_layers)
    for layer in range(config.num_layers):
        empty = torch.empty(batch, heads, tokens, config.head_dim, dtype=torch.bfloat16, device="meta")
        cache.update(layer, empty, empty)
    return cache.memory_bytes()


def data():
    lesson, example = lesson_source.LESSON, lesson_source.EXAMPLE
    H, K, d, P, T = (example[k] for k in ("heads", "kv_heads", "head_dim", "past", "new"))
    theta, patt, shown = example["theta"], example["pattern"], example["shown"]
    a, b, t0, t1 = shown["head_a"], shown["head_b"], shown["token_first"], shown["token_second"]
    G, S = H // K, P + T
    q = pattern((1, H, T, d), patt["q"])
    k, v = pattern((1, K, T, d), patt["k"]), pattern((1, K, T, d), patt["v"])
    past = (pattern((1, K, P, d), patt["k"], 50), pattern((1, K, P, d), patt["v"], 50))  # the same patterns, further along
    positions = (P + torch.arange(T))[None]
    cos, sin = attention.rope_tables(positions[0], d, theta, torch.float32)

    with core.Recorder(attention.causal_gqa_attention, OPERATIONS) as run:
        out, present = attention.causal_gqa_attention(q, k, v, cos, sin, past_kv=past)
    core.check_operations(run, OPERATIONS, attention.causal_gqa_attention)
    s = run.steps
    (_, l_rep, k_heads), (_, l_scores, scores), (_, l_vis, visible) = s[2], s[6], s[11]
    (_, l_fill, masked), (_, l_soft, weights), (_, l_out, out_rec) = s[13], s[15], s[16]
    k_cat = s[0][2]  # the rotated keys, past first
    if not (torch.equal(out_rec, out) and torch.equal(k_cat, present[0]) and torch.equal(weights, s[14][2])):
        raise SystemExit("the recorded tensors are not what causal_gqa_attention returned")

    # Which key-value head each query head read, found by comparing the repeated keys with the cached ones.
    reads = [next(j for j in range(K) if torch.equal(k_heads[0, h], k_cat[0, j])) for h in range(H)]
    if reads != [h // G for h in range(H)] or reads[a] != reads[b]:
        raise SystemExit("query heads do not read key-value head h // G, or heads a and b do not share one")
    first_keys = k_heads[0, :, 0, 0]
    if first_keys[0] == first_keys[G]:
        raise SystemExit("the example's key-value heads are not distinguishable at the first feature")
    if torch.equal(scores[0, a], scores[0, b]):
        raise SystemExit("heads a and b score identically; the lesson says their queries differ")
    visible_first, visible_second = visible[t0], visible[t1]
    see_first, see_second = int(visible_first.sum()), int(visible_second.sum())
    if (see_first, see_second) != (P + 1, P + 2) or (masked[0, a, t0] == float("-inf")).sum() != S - see_first:
        raise SystemExit("the mask does not hide the keys the lesson says it hides")
    if weights[0, a, t0, S - 1] != 0 or weights[0, a, t0, 0] == 0:
        raise SystemExit("a masked key should have weight zero and a visible one should not")

    # References: Hugging Face's eager attention helper and a float64 scaled-dot-product computation, both from the tests.
    hf, _ = test_attention.hf_reference(q, k, v, positions, past)
    f64 = test_attention.sdpa_reference(q, k, v, positions, past)
    hf_tol, f64_tol = test_attention.HF_TOL[torch.float32], test_attention.SDPA_TOL[torch.float32]
    inside = lambda x, ref, tol: bool(((x.double() - ref.double()).abs() <= tol[0] + tol[1] * ref.double().abs()).all())  # noqa: E731
    if not inside(out, hf, hf_tol) or not inside(out, f64, f64_tol):
        raise SystemExit("the engine's output is outside the test tolerance of a reference")

    # The break-it edit, applied to the real source: tile the heads with `repeat` instead of `repeat_interleave`.
    brk = lesson["break_it"]
    broken_fn = core.changed_namespace(brk["file"], brk["old"], brk["new"])[brk["target"]]
    broken, _ = broken_fn(q, k, v, cos, sin, past_kv=past)
    differ = [h for h in range(H) if not torch.equal(broken[0, h], out[0, h])]
    if differ != [h for h in range(H) if h % K != h // G]:
        raise SystemExit("the changed copy should differ exactly for the query heads whose group changes")

    # The cache size, with the model of tests/test_loader.py and the batch and length of the study guide.
    model = config_from_hf(QWEN)
    batch, tokens = example["cache"]["batch"], example["cache"]["tokens"]
    shared = cache_bytes(model, batch, tokens, model.num_kv_heads)
    repeated = cache_bytes(model, batch, tokens, model.num_heads)
    if (model.num_layers, model.num_kv_heads, model.head_dim) != (24, 2, 64) or shared != CACHE_BYTES or shared % 2**20:
        raise SystemExit("the cache arithmetic does not give the figure the study guide uses")
    G_model = model.num_heads // model.num_kv_heads
    if repeated != G_model * shared:
        raise SystemExit("storing every query head should cost G times as much")

    lines = code_lines(lesson["module"], [lesson["function"]])
    def_line = find_line(lines, "def causal_gqa_attention(")
    present_line = find_line(lines, "present_kv = (k, v)")

    rows = [grid_row("kv_head", "key-value head read", torch.tensor(reads), l_rep),
            grid_row("cache_shared", f"cache bytes, {model.num_kv_heads} KV heads", torch.tensor(shared), present_line, integers=True),
            grid_row("cache_repeated", f"cache bytes, {model.num_heads} heads", torch.tensor(repeated), present_line, integers=True),
            grid_row("k_repeated", "first key, per head", first_keys, l_rep),
            grid_row("s_a_first", f"scores, head {a}, token {t0}", scores[0, a, t0], l_scores),
            grid_row("s_a_second", f"scores, head {a}, token {t1}", scores[0, a, t1], l_scores),
            grid_row("s_b_second", f"scores, head {b}, token {t1}", scores[0, b, t1], l_scores),
            grid_row("mask_first", f"visible, token {t0}", visible_first, l_vis),
            grid_row("mask_second", f"visible, token {t1}", visible_second, l_vis),
            grid_row("masked_a_first", f"masked, head {a}, token {t0}", masked[0, a, t0], l_fill),
            grid_row("w_a_first", f"weights, head {a}, token {t0}", weights[0, a, t0], l_soft),
            grid_row("w_a_second", f"weights, head {a}, token {t1}", weights[0, a, t1], l_soft),
            grid_row("w_b_second", f"weights, head {b}, token {t1}", weights[0, b, t1], l_soft),
            grid_row("out_b_second", f"output, head {b}, token {t1}", out[0, b, t1], l_out),
            grid_row("hf", "Hugging Face", hf[0, b, t1], None, differs_from=out[0, b, t1]),
            grid_row("float64", "float64 reference", f64[0, b, t1], None),
            grid_row("repeat_copy", "tiled with repeat", broken[0, b, t1], None, differs_from=out[0, b, t1])]
    variables = [
        (1, tensor_info("q (after RoPE)", attention.apply_rope(q, cos, sin), def_line)), (1, tensor_info("k (cached, rotated)", k_cat, def_line)),
        (3, tensor_info("k_heads", k_heads, l_rep)), (4, tensor_info("scores", scores, l_scores)),
        (5, tensor_info("visible", visible, l_vis)), (6, tensor_info("weights", weights, l_soft)),
        (7, tensor_info("(return value)", out, l_out))]

    numbers = {
        "H": H, "K": K, "G": G, "d": d, "P": P, "T": T, "S": S, "a": a, "b": b, "t0": t0, "t1": t1,
        "scale": show(d ** -0.5), "see_first": see_first, "see_second": see_second,
        "weight_sum": show(weights[0, a, t0].double().sum().item()), "masked_weight": show(weights[0, a, t0, S - 1].item()),
        "out_shape": str(tuple(out.shape)),
        "model": "Qwen2.5-0.5B", "layers": model.num_layers, "H_model": model.num_heads, "K_model": model.num_kv_heads,
        "d_model": model.head_dim, "B_model": batch, "S_model": f"{tokens:,}", "G_model": G_model,
        "cache_shared": f"{shared:,}", "cache_shared_mib": shared // 2**20, "cache_repeated": f"{repeated:,}", "ratio": repeated // shared,
        "hf_max": show((out.double() - hf.double()).abs().max().item()), "hf_tol": f"atol {hf_tol[0]:g}, rtol {hf_tol[1]:g}",
        "f64_max": show((out.double() - f64.double()).abs().max().item()), "f64_tol": f"atol {f64_tol[0]:g}, rtol {f64_tol[1]:g}",
        "n_heads_differ": len(differ)}

    return {
        **{k_: lesson[k_] for k_ in ("id", "title", "module", "walkthrough", "figure", "figure_alt", "legend", "formula", "problem",
                                     "concept", "break_it", "questions", "elsewhere", "column_label")},
        "computed_with": f"torch {torch.__version__.split('+')[0]}, transformers {transformers.__version__}, "
                         f"Python {'.'.join(platform.python_version_tuple()[:2])}, CPU",
        "columns": S, "rows": rows, "variables": [{**v_, "step": s_} for s_, v_ in variables], "code": lines, "numbers": numbers,
        "steps": [{"title": st["title"], "rows": st["rows"], "text": st["text"].format(**numbers),
                   "notice": st.get("notice", "").format(**numbers),
                   "lines": [find_line(lines, anchor) for anchor in st["highlight"]]} for st in lesson["steps"]],
    }
