"""Study-guide lesson 3 (GQA attention): its numbers against an independent float64 computation and the stated cache size,
and the break-it exercise run for real."""

import os
import re
import subprocess
import sys

import numpy as np

from scripts.guide import build
from scripts.guide.builders.gqa import pattern
from scripts.guide.lessons import gqa

DATA = build.lesson_data()["gqa"]
ROWS = {row["key"]: row for row in DATA["rows"]}
EXAMPLE, NUMBERS = gqa.EXAMPLE, DATA["numbers"]
H, K, D, P, T = (EXAMPLE[k] for k in ("heads", "kv_heads", "head_dim", "past", "new"))
G, S = H // K, P + T


def rotate(x, positions):
    """float64 RoPE written out separately from the engine (rotate-half layout, one angle per pair)."""
    angle = positions[:, None] / EXAMPLE["theta"] ** (np.arange(0, D, 2) / D)
    angle = np.tile(angle, 2)
    return x * np.cos(angle) + np.concatenate((-x[..., D // 2:], x[..., :D // 2]), axis=-1) * np.sin(angle)


def attention(repeat):
    """float64 attention, with `repeat` choosing how key-value heads are assigned to query heads."""
    p = EXAMPLE["pattern"]
    q, k, v = (pattern(s, p[n]).double().numpy()[0] for s, n in (((1, H, T, D), "q"), ((1, K, T, D), "k"), ((1, K, T, D), "v")))
    pk, pv = (pattern((1, K, P, D), p[n], 50).double().numpy()[0] for n in ("k", "v"))
    new = P + np.arange(T)
    q, k = rotate(q, new), np.concatenate((pk, rotate(k, new)), axis=1)
    v = np.concatenate((pv, v), axis=1)
    k, v = repeat(k), repeat(v)  # (H, S, D)
    scores = q @ k.transpose(0, 2, 1) / D ** 0.5
    masked = np.where(np.arange(S) <= (P + np.arange(T))[:, None], scores, -np.inf)
    weights = np.exp(masked - masked.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    return scores, masked, weights, weights @ v


def test_values_agree_with_an_independent_float64_computation():
    a, b, t0, t1 = (EXAMPLE["shown"][k] for k in ("head_a", "head_b", "token_first", "token_second"))
    scores, masked, weights, out = attention(lambda x: np.repeat(x, G, axis=0))
    for key, array in (("s_a_first", scores[a, t0]), ("s_a_second", scores[a, t1]), ("s_b_second", scores[b, t1]),
                       ("masked_a_first", masked[a, t0]),
                       ("w_a_first", weights[a, t0]), ("w_a_second", weights[a, t1]), ("w_b_second", weights[b, t1]),
                       ("out_b_second", out[b, t1]), ("float64", out[b, t1]), ("hf", out[b, t1])):
        np.testing.assert_allclose(ROWS[key]["exact"], array, rtol=1e-5, atol=1e-6, err_msg=key)
    # The tests' float64 reference takes Hugging Face's RoPE tables, built from FP32 speeds: agreement to about 1e-8.
    np.testing.assert_allclose(ROWS["float64"]["exact"], out[b, t1], rtol=1e-6)
    assert ROWS["masked_a_first"]["exact"][-1] == -np.inf and ROWS["w_a_first"]["exact"][-1] == 0
    tiled = attention(lambda x: np.tile(x, (G, 1, 1)))[3]  # the break-it assignment: heads 0, 1, 0, 1
    np.testing.assert_allclose(ROWS["repeat_copy"]["exact"], tiled[b, t1], rtol=1e-5, atol=1e-6)
    assert not np.allclose(tiled[b], out[b]) and np.allclose(tiled[a], out[a])  # only the head whose group changed
    assert NUMBERS["n_heads_differ"] == sum(not np.allclose(tiled[h], out[h]) for h in range(H))
    for row in DATA["rows"]:
        assert row["values"] == [f"{int(v):,}" if row["key"].startswith("cache") else f"{v:.6g}" for v in row["exact"]]


def test_assignment_of_query_heads_and_the_cache_size_of_the_study_guide():
    assert ROWS["kv_head"]["exact"] == [h // G for h in range(H)] and ROWS["k_repeated"]["exact"][0] == ROWS["k_repeated"]["exact"][1]
    assert 24 * 2 * 8 * 2 * 1024 * 64 * 2 == 100_663_296 == ROWS["cache_shared"]["exact"][0]  # 24 layers, K and V, B 8, 2 KV heads, 1,024 tokens, d 64, 2 bytes
    assert (NUMBERS["cache_shared"], NUMBERS["cache_shared_mib"]) == ("100,663,296", 96)
    assert (NUMBERS["H_model"], NUMBERS["K_model"], NUMBERS["G_model"], NUMBERS["ratio"]) == (14, 2, 7, 7)
    assert ROWS["cache_repeated"]["exact"][0] == 7 * 100_663_296 == 704_643_072


def test_steps_and_highlighted_lines_match_the_source():
    source = (build.ROOT / DATA["module"]).read_text().splitlines()
    assert all(line["text"] == source[line["n"] - 1] for line in DATA["code"])
    assert sorted(key for step in DATA["steps"] for key in step["rows"]) == sorted(ROWS)  # every row appears once
    for step in DATA["steps"]:
        for key in step["rows"]:
            line = ROWS[key]["line"]  # recorded while the engine ran; None for the references
            assert line is None or line in step["lines"], (step["title"], key, line)


def pytest_run(*args):
    env = {**os.environ, "INFERSCALE_BREAK": "gqa", "PYTHONPATH": str(build.ROOT), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
    return subprocess.run([sys.executable, "-m", "pytest", "tests/test_attention.py", "-q", "-p", "no:cacheprovider", *args],
                          cwd=build.ROOT, env=env, capture_output=True, text=True, timeout=120).stdout


def test_break_it_exercise_makes_exactly_the_stated_tests_fail():
    """Runs tests/test_attention.py with the lesson's edit applied, then checks which tests fail and which pass."""
    b = DATA["break_it"]
    out = pytest_run("-p", "scripts.guide.breakit", "-rf", "--tb=no")
    failed = re.findall(r"^FAILED tests/test_attention.py::(\w+)\[([^\]]*)\]", out, re.M)
    assert re.search(r"\d+ failed, \d+ passed", out), out[-500:]
    assert {name for name, _ in failed} == set(b["fails"])  # and no other test of the file fails
    assert all(f"-{b['fails_for']}" in ids or ids.endswith(b["fails_for"]) for _, ids in failed)  # only the grouped case
    collected = [m for m in re.findall(r"^tests/test_attention.py::(\w+)\[([^\]]*)\]", pytest_run("--collect-only"), re.M)]
    expected = {(n, i) for n, i in collected if n in b["fails"] and b["fails_for"] in i.split("-")}
    assert set(failed) == expected  # every grouped case of those tests fails, and none of the mha or k1 cases
    assert all(any(w in i.split("-") for w in b["still_pass_for"]) for n, i in collected if n in b["fails"] and (n, i) not in expected)
