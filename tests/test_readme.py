"""README.md: every relative link and figure resolves, and its numbers come from committed result files."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = ROOT / "docs" / "results"


def part(title):
    return README.split(f"\n## {title}\n")[1].split("\n## ")[0]


def numbers(text):
    """Numbers in prose and tables, not those inside names (Qwen2.5, MI300X, BF16) or link targets."""
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"(?<![A-Za-z0-9_.\-])\d[\d,]*(?:\.\d+)?(?:e-\d+)?", text)}


def source(*names):
    return numbers("\n".join((ROOT / name).read_text() for name in names))


def test_relative_links_and_figures_resolve():
    targets = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)\)", README)
    local = [t for t in targets if not t.startswith(("http://", "https://", "#"))]
    assert len(local) > 20 and sum(t.endswith(".png") for t in local) == 4
    assert [t for t in local if not (ROOT / t).is_file()] == []


def test_section_numbers_come_from_committed_files():
    checks = {
        "Allocator study": ("docs/results/allocator_study.md",),
        "Verified results": ("docs/results/engine_vs_hf.md", "docs/results/mi300x_session1/c1_engine_check.md"),
        "MI300X measurements": ("docs/mi300x_results.md",),
    }
    for title, files in checks.items():
        text = "\n\n".join(p for p in part(title).split("\n\n") if not p.startswith("Test suite:"))  # checked below
        missing = numbers(text) - source(*files)
        assert not missing, f"{title}: numbers not found in {files}: {sorted(missing)}"


def test_allocator_comparisons_hold_in_the_data():
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in (RESULTS / "allocator_study.md").read_text().splitlines()
            if re.match(r"\| \d+% \|", line)]
    done = {(headroom, label): float(completed) for headroom, label, completed, *_ in rows}
    base = {h: v for (h, label), v in done.items() if label.startswith("contiguous")}
    paged = {k: v for k, v in done.items() if k[1].startswith("paged")}
    assert base["0%"] > max(v for (h, _), v in paged.items() if h == "0%")
    assert min(v for (h, _), v in paged.items() if h != "0%") > max(base.values())
    assert max(paged, key=paged.get) == ("5%", "paged, block 1") and max(base, key=base.get) == "0%"


def test_verification_table_matches_the_extracts():
    cloud = (RESULTS / "engine_vs_hf.md").read_text()
    for run in ("CPU, dense cache", "CPU, paged cache"):
        assert len(re.findall(rf"\| {run} \|[^|]*\| (?:bf16|fp32) \| PASS \| PASS \| PASS \|", cloud)) == 2
    assert re.search(r"NVIDIA L4, dense cache \|[^|]*\| fp32 \| FAIL \| FAIL \| FAIL", cloud)
    for text in (cloud.split("## NVIDIA L4, per case")[1], (RESULTS / "mi300x_session1" / "c1_engine_check.md").read_text()):
        rows = [l for l in text.splitlines() if re.match(r"\| (bf16|fp32) \|", l)]
        assert len(rows) == 12 and all(l.rstrip(" |").endswith("True") for l in rows)
        assert all(("PASS" in l) == l.startswith("| bf16") for l in rows)


def test_study_guide_section_states_how_much_is_written():
    section = part("Study guide")
    data = (ROOT / "docs" / "guide" / "site" / "data" / "modules.js").read_text()
    modules = json.loads(data.split("window.GUIDE_MODULES = ")[1].rstrip().rstrip(";"))
    written = [m["title"] for m in modules if m["written"]]
    assert f"{len(written)} of {len(modules)} lessons written ({', '.join(written)}, as a pilot)" in section
    assert "(docs/guide/rmsnorm.md)" in section and "(docs/guide/site/index.html)" in section
    assert re.findall(r"https?://[^\s)\]]+", section) == ["https://inferscale-x-site.vercel.app"] and "after deployment" not in section


def test_test_count_is_the_collected_count():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120).stdout
    selected, total = map(int, re.search(r"(\d+)/(\d+) tests collected", out).groups())
    assert f"Test suite: {selected} tests pass on CPU" in README
    assert f"A further {total - selected} are marked `slow`" in README


def test_aiter_section_matches_the_log_extract_and_results():
    section = part("AITER on and off")
    extract = (RESULTS / "mi300x_session1" / "aiter_rmsnorm_log_lines.md").read_text()
    results = (ROOT / "docs" / "mi300x_results.md").read_text()
    on = [l for l in extract.splitlines() if l.startswith("| aiter_on ")][0]
    assert "rms_norm=['aiter', 'native']" in on and "module_rmsnorm_quant" in on and "module_aiter_core" in on
    assert [l for l in extract.splitlines() if l.startswith("| baseline ")][0].count("native") == 2
    backends = results.split("Backend selected in each launch:")[1].split("## C4")[0]
    assert len(re.findall(r"\| ROCM_ATTN \|", backends)) == 5 and "all five launches" in section
    assert "PR #74310" in section and "2026-12-25" in section  # status was checked on that date


def test_limitations_and_disclosure_are_stated():
    limits = part("Known limitations")
    for phrase in ("never been run on a GPU", "has not been benchmarked", "Greedy decoding only", "Dense (concatenating) and gather-based paged"):
        assert phrase in limits
    assert "Claude Code" in part("How it was built") and "vLLM 0.27.1 serving Qwen2.5-7B" in part("MI300X measurements")
