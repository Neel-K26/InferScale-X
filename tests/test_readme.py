"""README.md: every relative link and figure resolves, and its numbers come from committed result files."""

import json
import re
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
        "Verification against Hugging Face": ("docs/results/engine_vs_hf.md", "docs/results/mi300x_session1/c1_engine_check.md"),
        "MI300X results": ("docs/mi300x_results.md",),
    }
    for title, files in checks.items():
        missing = numbers(part(title)) - source(*files)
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
    assert "after deployment" in section and not re.search(r"https?://", section)
