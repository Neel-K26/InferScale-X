"""Study-guide lesson 2 (RoPE): its numbers against Hugging Face and an independent float64 computation, and the
break-it exercise run for real."""

import collections
import os
import re
import subprocess
import sys

import numpy as np
import torch

from scripts.guide import build
from scripts.guide.lessons import rope
from tests import test_rope

DATA = build.lesson_data()["rope"]
ROWS = {row["key"]: row for row in DATA["rows"]}
EXAMPLE = rope.EXAMPLE
D, THETA, POSITION = EXAMPLE["head_dim"], EXAMPLE["theta"], EXAMPLE["position"]
X, K = np.array(EXAMPLE["x"]), np.array(EXAMPLE["k"])


def rotate(v, position, interleaved=False):
    """float64 RoPE written out separately from the engine: the angles, then the rotation of each pair."""
    angle = position / THETA ** (np.arange(0, D, 2) / D)
    angle = np.repeat(angle, 2) if interleaved else np.tile(angle, 2)
    return v * np.cos(angle) + np.concatenate((-v[D // 2:], v[:D // 2])) * np.sin(angle), angle


def test_values_agree_with_float64_and_hugging_face():
    y, angle = rotate(X, POSITION)
    np.testing.assert_allclose(ROWS["inv_freq"]["exact"], 1 / THETA ** (np.arange(0, D, 2) / D), rtol=1e-6)
    np.testing.assert_allclose(ROWS["angles"]["exact"], angle, rtol=1e-6)
    np.testing.assert_allclose(ROWS["cos"]["exact"], np.cos(angle), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ROWS["sin"]["exact"], np.sin(angle), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ROWS["float64"]["exact"], y, rtol=1e-12)
    atol, rtol = test_rope.APPLY_TOL[torch.float32]  # the engine's own test tolerance against Hugging Face
    np.testing.assert_allclose(ROWS["y"]["exact"], y, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ROWS["y"]["exact"], ROWS["hf"]["exact"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(ROWS["x_cos"]["exact"], X * np.cos(angle), rtol=1e-6)
    for row in DATA["rows"]:
        assert row["values"] == [f"{v:.6g}" for v in row["exact"]]


def test_scores_depend_on_the_gap_in_float64_and_not_in_the_broken_copy():
    (qa, ka), (qb, kb), (qc, kc) = EXAMPLE["pairs"]
    score = lambda q, k, interleaved=False: float(rotate(X, q, interleaved)[0] @ rotate(K, k, interleaved)[0])  # noqa: E731
    exact = {key: score(*pair) for key, pair in (("a", (qa, ka)), ("b", (qb, kb)), ("c", (qc, kc)))}
    assert abs(exact["a"] - exact["b"]) < 1e-12 and abs(exact["a"] - exact["c"]) > 1e-3  # same gap, same score
    for key, value in exact.items():
        np.testing.assert_allclose(ROWS[f"score_{key}"]["exact"], [value], rtol=1e-5)
    np.testing.assert_allclose(ROWS["score_plain"]["exact"], [X @ K], rtol=1e-12)
    broken = (score(qa, ka, True), score(qb, kb, True))  # angle layout as in the break-it edit
    np.testing.assert_allclose([ROWS["score_a_broken"]["exact"][0], ROWS["score_b_broken"]["exact"][0]], broken, rtol=1e-5)
    assert abs(broken[0] - broken[1]) > 1e-3
    np.testing.assert_allclose(ROWS["broken"]["exact"], rotate(X, POSITION, True)[0], rtol=1e-5, atol=1e-6)


def test_steps_and_highlighted_lines_match_the_source():
    source = (build.ROOT / DATA["module"]).read_text().splitlines()
    assert all(line["text"] == source[line["n"] - 1] for line in DATA["code"])
    assert 5 <= len(DATA["steps"]) <= 9
    assert sorted(key for step in DATA["steps"] for key in step["rows"]) == sorted(ROWS)  # every row appears once
    for step in DATA["steps"]:
        for key in step["rows"]:
            line = ROWS[key]["line"]  # recorded while the engine ran; None for the references and scores
            assert line is None or line in step["lines"], (step["title"], key, line)


def test_break_it_exercise_makes_exactly_the_stated_tests_fail():
    """Runs tests/test_rope.py with the lesson's edit applied to rope_tables, in a separate pytest."""
    env = {**os.environ, "INFERSCALE_BREAK": "rope", "PYTHONPATH": str(build.ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "2"}
    out = subprocess.run([sys.executable, "-m", "pytest", "tests/test_rope.py", "-p", "scripts.guide.breakit", "-q", "-rf",
                          "--tb=no", "-p", "no:cacheprovider"], cwd=build.ROOT, env=env, capture_output=True, text=True,
                         timeout=120).stdout
    failed = re.findall(r"^FAILED tests/test_rope.py::(\w+)\[([^\]]*)\]", out, re.M)
    assert re.search(r"\d+ failed, \d+ passed", out), out[-500:]
    assert {name for name, _ in failed} == set(DATA["break_it"]["fails"])  # and no other test of the file fails
    per_head_size = collections.Counter(int(ident.split("-")[1]) for _, ident in failed)
    assert set(per_head_size) == {8, 64, 128}  # "every head size above 2", and not head size 2
    assert len(set(per_head_size.values())) == 1  # all cases of each such size fail
