"""The study guide: every number comes from the engine or a committed file, and the page works offline."""

import itertools
import json
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from scripts.guide import build
from scripts.guide.lessons import gqa, rmsnorm, rope
from src.engine.norm import rms_norm
from tests import test_norm

SITE = build.GUIDE / "site"
ALL = build.lesson_data()  # every written lesson, by id
DATA = ALL["rmsnorm"]
SOURCES = {"rmsnorm": rmsnorm.LESSON, "rope": rope.LESSON, "gqa": gqa.LESSON}
ROWS = {row["key"]: row for row in DATA["rows"]}


def test_committed_guide_files_are_what_the_build_produces():
    for path, content in build.outputs().items():
        assert path.read_text() == content, f"{path.name} is stale: run python -m scripts.guide.build"


def test_values_agree_with_the_engine_hugging_face_and_float64():
    x = torch.tensor(rmsnorm.EXAMPLE["x"], dtype=torch.bfloat16)
    w = torch.tensor(rmsnorm.EXAMPLE["weight"], dtype=torch.bfloat16)
    eps = rmsnorm.EXAMPLE["eps"]
    y = rms_norm(x, w, eps).double().tolist()
    hf = LlamaRMSNorm(len(x), eps=eps)
    hf.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    with torch.no_grad():
        assert ROWS["hf"]["exact"] == ROWS["y"]["exact"] == y == hf(x).double().tolist()  # bf16: bit for bit
    x64, w64 = x.double().numpy(), w.double().numpy()
    mean_square = np.mean(x64 * x64)
    for key, reference, rtol in (("square", x64 * x64, 1e-6), ("mean_square", [mean_square], 1e-6),
                                 ("inv_rms", [1 / np.sqrt(mean_square + eps)], 1e-6),
                                 ("float64", w64 * x64 / np.sqrt(mean_square + eps), 1e-12),
                                 ("y", w64 * x64 / np.sqrt(mean_square + eps), test_norm.F64_RTOL[torch.bfloat16])):
        np.testing.assert_allclose(ROWS[key]["exact"], reference, rtol=rtol, atol=0, err_msg=key)
    for row in DATA["rows"]:
        assert row["values"] == [f"{v:.6g}" for v in row["exact"]]
    assert DATA["steps"][-1]["rows"] == ["hf", "float64", "once"] and ROWS["once"]["marked"]  # there is a difference to see


def test_steps_and_highlighted_lines_match_the_source():
    source = (build.ROOT / "src" / "engine" / "norm.py").read_text().splitlines()
    assert all(line["text"] == source[line["n"] - 1] for line in DATA["code"])
    assert 5 <= len(DATA["steps"]) <= 9
    assert sorted(key for step in DATA["steps"] for key in step["rows"]) == sorted(ROWS)  # every row appears once
    for step in DATA["steps"]:
        for key in step["rows"]:
            line = ROWS[key]["line"]  # recorded while the engine ran; None for the references
            assert line is None or line in step["lines"], (step["title"], key, line)


@pytest.mark.parametrize("lesson_id", SOURCES)
def test_lesson_source_types_no_computed_numbers(lesson_id):
    for step in SOURCES[lesson_id]["steps"]:
        prose = re.sub(r"\{\w+\}|BF16|FP32|float64", "", step["title"] + step["text"] + step.get("notice", ""))
        assert not re.search(r"\d", prose), (step["title"], prose)


def test_break_it_exercise_does_what_it_says(monkeypatch):
    """With the lesson's edit applied, the real tests: HF comparison fails, float64 comparison still passes."""
    b = rmsnorm.LESSON["break_it"]
    monkeypatch.setattr(test_norm, "rms_norm", build.changed_copy(b["old"], b["new"]))
    failed = {"hf": 0, "float64": 0}
    for dim, leading, scale, eps in itertools.product(test_norm.DIMS, test_norm.LEADING_SHAPES, test_norm.SCALES,
                                                      test_norm.EPSILONS):
        for name, test in (("hf", test_norm.test_matches_hf), ("float64", test_norm.test_matches_float64)):
            try:
                test(torch.bfloat16, dim, leading, scale, eps)
            except pytest.fail.Exception:
                failed[name] += 1
    assert failed["hf"] > 0 and failed["float64"] == 0, failed


@pytest.mark.parametrize("lesson_id", ALL)
def test_every_local_link_exists(lesson_id):
    markdown = (build.GUIDE / f"{lesson_id}.md").read_text()
    targets = [t.split("#")[0] for t in re.findall(r"\]\(([^)]+)\)", markdown) if not t.startswith("http")]
    assert targets and all((build.GUIDE / t).is_file() for t in targets), targets
    data = ALL[lesson_id]
    in_data = [url for _, _, links in data["elsewhere"] for _, url in links] + [data["walkthrough"], data["figure"]]
    assert all((build.ROOT / "docs" / url).is_file() for url in in_data if not url.startswith("http"))
    assert all(url.startswith("https://github.com/vllm-project/vllm/blob/v0.27.1/") for url in in_data if url.startswith("http"))
    html = (SITE / "index.html").read_text()
    assert all((SITE / t).is_file() for t in re.findall(r'(?:src|href)="([^"#]+)"', html))


def test_page_loads_nothing_from_the_network():
    html, js, css = ((SITE / name).read_text() for name in ("index.html", "app.js", "style.css"))
    assert "connect-src 'none'" in html and not re.search(r'(src|href)="(https?:)?//', html)
    assert not re.search(r"url\(|@import", css)
    assert not re.search(r"\b(fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts)\b|\bimport\(|innerHTML", js)
    assert re.findall(r"https?://[^\"' ]+", js) == ["http://www.w3.org/2000/svg"]  # a namespace name, not a request
    assert all(js[:m.start()].rstrip().endswith("try {") for m in re.finditer(r"(\w+ = )?JSON\.parse\(window\.localStorage", js))
    assert js.count("window.localStorage") == 2 and js.count("try {") == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_hash_routes_and_arrow_keys():
    program = """
    const {parseRoute, keyStep} = require(process.argv[1]);
    const lessons = {rmsnorm: {steps: new Array(7)}};
    const routes = ["#/rmsnorm/1", "#/rmsnorm/5", "#/rmsnorm", "#/rmsnorm/99", "#/rmsnorm/0", "#/rope/1", "#/", "", "#/toString/1"];
    const keys = [["ArrowRight", 1], ["ArrowRight", 7], ["ArrowLeft", 1], ["ArrowLeft", 4], ["a", 3]];
    console.log(JSON.stringify([routes.map(r => parseRoute(r, lessons)), keys.map(([k, s]) => keyStep(k, s, 7))]));
    """
    out = subprocess.run(["node", "-e", program, str(SITE / "app.js")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    routes, keys = json.loads(out.stdout)
    assert [(r["id"], r["step"]) for r in routes] == [("rmsnorm", 1), ("rmsnorm", 5), ("rmsnorm", 1), ("rmsnorm", 7),
                                                      ("rmsnorm", 1), (None, 0), (None, 0), (None, 0), (None, 0)]
    assert keys == [2, None, None, 3, None]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("lesson_id", ALL)
def test_every_step_renders_its_text_and_hides_what_is_not_computed(lesson_id):
    """Runs app.js against a minimal stand-in for the DOM, one step at a time."""
    program = """
    const path = require("path"), site = process.argv[1], id = process.argv[2], out = [];
    const make = (tag) => ({tag, attrs: {}, children: [], dataset: {},
      setAttribute(k, v) { this.attrs[k] = String(v); }, append(...c) { this.children.push(...c); },
      replaceChildren(...c) { this.children = c; }, addEventListener() {}, querySelectorAll: () => []});
    const byId = {main: make("main"), modules: make("nav"), theme: make("button")};
    global.document = {createElement: make, createElementNS: (_, t) => make(t), getElementById: (i) => byId[i] || make("x"),
      addEventListener() {}, activeElement: null};
    global.window = {location: {hash: ""}, addEventListener(_, f) { this.render = f; }};
    for (const f of require("fs").readdirSync(path.join(site, "data"))) require(path.join(site, "data", f));  // every lesson
    require(path.join(site, "app.js"));
    const walk = (n, f) => { if (typeof n === "string") return f(null, n); f(n); n.children.forEach((c) => walk(c, f)); };
    for (let step = 1; step <= window.GUIDE_LESSONS[id].steps.length; step++) {
      window.location.hash = "#/" + id + "/" + step; window.render();
      let text = "", bad = 0, early = 0;
      walk(byId.main, (n, s) => {
        if (n === null) text += s;
        else if (n.children.some((c) => typeof c !== "string" && !(c && c.tag))) bad++;
        else if (n.tag === "g" && n.attrs.class.includes("hidden")) walk(n, (m) => { if (m && /marked/.test(m.attrs.class)) early++; });
      });
      out.push({text, bad, early});
    }
    console.log(JSON.stringify(out));
    """
    out = subprocess.run(["node", "-e", program, str(SITE), lesson_id], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    plain = lambda s: s.replace("`", "")
    for number, page in enumerate(json.loads(out.stdout), 1):
        assert page["bad"] == 0 and page["early"] == 0 and "[object" not in page["text"], number
        step = ALL[lesson_id]["steps"][number - 1]
        assert plain(step["text"]) in page["text"] and step["title"] in page["text"]
        assert all(plain(q) in page["text"] and plain(a) in page["text"] for q, a in ALL[lesson_id]["questions"])
