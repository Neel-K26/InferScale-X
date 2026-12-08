"""Publishable results for the repo.

  python scripts/results/make_results.py collect   raw files under results/raw/ (git-ignored, laptop only)
                                                    -> small, sanitised files under docs/results/
  python scripts/results/make_results.py allocator  run the allocator simulation -> docs/results/allocator_study.md
  python scripts/results/make_results.py doc       docs/results/ -> docs/mi300x_results.md

`doc` reads only committed files, copies their tables verbatim and fails if a statement it makes is not
borne out by them. Standard library only.
"""

import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "results"
DOC = ROOT / "docs" / "mi300x_results.md"
INVENTORY_SECTIONS = ("date", "os-release", "uname", "cpu / memory", "amd-smi version", "rocm-smi", "rocminfo (agents)",
                      "docker version", "docker images", "host python", "container: python/torch/vllm/ROCm")


def clean(text):
    """Remove host names, non-loopback IP addresses and UUID-like identifiers."""
    text = "".join(l for l in text.splitlines(True) if not re.match(r"(# host:|host=)", l))
    text = re.sub(r"\b(?!127\.|0\.0\.0\.0)(\d{1,3}\.){3}\d{1,3}\b", "[ip removed]", text)
    return re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "[id removed]", text)


def write(name, text):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n")


def inventory(text):
    """Keep only the listed sections; drop serials, bus and driver instance numbers; blank the host name."""
    kept, keep = [], True
    for line in text.splitlines():
        if line.startswith("## "):
            keep = line[3:] in INVENTORY_SECTIONS
        if not keep or re.search(r"GUID|Node ID|BDF|UUID|SERIAL|KFD_ID", line, re.I):
            continue
        kept.append(re.sub(r"^Linux \S+ (\d)", r"Linux [host] \1", line))
    return clean("\n".join(kept))


def cases(log):
    """{(dtype, prompt): 'PASS'|'FAIL'} from a `pytest -v -s` log."""
    result, current = {}, None
    for line in log.splitlines():
        found = re.search(r"::\w+\[(bf16|fp32)-(\w+)\]", line)
        if found and not line.startswith(("FAILED ", "ERROR ")):
            current = found.groups()
        if current and re.search(r"(^|\s)(PASSED|FAILED)\s*$", line):
            result[current] = "PASS" if "PASSED" in line else "FAIL"
    return result


def per_case_rows(log):
    """[((dtype, prompt), (mode, first differing, first outside tolerance, max diff, IDs match))] from a GPU test log."""
    current, rows = None, []
    for line in log.splitlines():
        found = re.search(r"::\w+\[(bf16|fp32)-(\w+)\]", line)
        if found:
            current = found.groups()
        summary = re.match(r"  (cached|uncached): first step differing at all: (\S+); first step outside tolerance: (\S+); "
                           r"max \|logit diff\| (\S+); token IDs match: (\w+)", line)
        if summary:
            rows.append((current, summary.groups()))
    return rows


PER_CASE_HEAD = ["| dtype | prompt | mode | result of case | first step differing at all | first step outside tolerance | "
                 "max abs logit diff | token IDs match |", "|---|---|---|---|---|---|---|---|"]


def per_case_table(log):
    verdict = cases(log)
    return PER_CASE_HEAD + [f"| {d} | {p} | {mode} | {verdict[d, p]} | {a} | {b} | {diff} | {ids} |"
                            for (d, p), (mode, a, b, diff, ids) in per_case_rows(log)]


def allocator():
    """Re-run the allocator simulation (pure Python bookkeeping on an INVENTED workload) and save its table."""
    sys.path.insert(0, str(ROOT))
    from scripts import measure_fragmentation as m

    rows = ["# Allocator study: output of scripts/measure_fragmentation.py", "",
            "**The workload is invented** (prompt and output lengths each uniform in 1-128). A simulation of block",
            "bookkeeping only: no tensors, no model, no timings.", "",
            f"{m.environment()}; pool {m.POOL_SLOTS} slots; maximum length {m.MAX_LENGTH}; {m.STEPS} steps, first {m.WARMUP} discarded; "
            f"means over seeds {list(m.SEEDS)}; admission headroom {', '.join(f'{h}%' for h in m.HEADROOMS)}.", "",
            "| Headroom | Allocator | Completed | Goodput (tokens/step) | Evictions | Internal fragmentation | Utilisation | Running |",
            "|---|---|---|---|---|---|---|---|"]
    rows += [f"| {h}% | {label} | {v['completed']:.1f} | {v['goodput']:.2f} | {v['evictions']:.1f} | "
             f"{v['internal_fragmentation']:.1%} | {v['utilisation']:.1%} | {v['running']:.1f} |" for h, label, v in m.measure()]
    write("allocator_study.md", "\n".join(rows))
    print("wrote docs/results/allocator_study.md")


def aiter_lines(session):
    """What each server log says about RMSNorm kernel choice and which AITER modules it imported."""
    rows = ["# RMSNorm and AITER in the session 1 server logs (extracted from server_<launch>.log)", "",
            "The priority list is the order of preference vLLM printed after applying platform defaults. These lines do not",
            "show which kernel ran on any particular call.", "",
            "| launch | IR op priority printed by vLLM | AITER modules whose import was logged |", "|---|---|---|"]
    for path in sorted(session.glob("server_*.log")):
        log = path.read_text()
        priority = set(re.findall(r"Final IR op priority after setting platform defaults: IrOpPriorityConfig\(([^)]*)\)", log))
        if len(priority) != 1:
            raise SystemExit(f"{path.name}: expected one distinct priority line, found {priority}")
        modules = sorted(set(re.findall(r"\[aiter\] import \[(\w+)\]", log)))
        rows.append(f"| {path.stem.removeprefix('server_')} | `{priority.pop()}` | {', '.join(modules) or 'none'} |")
    write("mi300x_session1/aiter_rmsnorm_log_lines.md", "\n".join(rows))


def collect():
    session = Path(sorted(glob.glob(str(ROOT / "results/raw/mi300x_session1/results/raw/mi300x/*/")))[-1])
    c6 = Path(sorted(glob.glob(str(ROOT / "results/raw/mi300x_c6_copy/mi300x_c6/*/")))[-1])
    raw = ROOT / "results" / "raw"
    for source, target, names in ((session, "mi300x_session1", ("summary_final.md", "power_idle_summary.txt")),
                                  (c6, "mi300x_c6", ("c6_report.md",))):
        for name in names:
            write(f"{target}/{name}", clean((source / name).read_text()))
        header = (source / "header.kv").read_text().splitlines(True)  # per-launch keys hold only the last launch
        write(f"{target}/header.txt", clean("".join(l for l in header if not re.match(r"(server_label|serve_cmd|serve_env)=", l))))
    for source, target, name in ((session, "mi300x_session1", "prediction.json"), (session, "mi300x_session1", "microbench_bw.json"),
                                 (c6, "mi300x_c6", "prediction_c6.json")):
        data = json.loads((source / name).read_text())
        data.get("header", {}).pop("host", None)
        write(f"{target}/{name}", clean(json.dumps(data, indent=1)))
    aiter_lines(session)
    write("mi300x_session1/inventory.txt", inventory((session / "inventory.txt").read_text()))

    # Power: how many 1 Hz samples fell inside each measured run.
    rows = ["# Power samples inside each measured run (derived from power_<launch>.csv and the run files)", "",
            "| launch | concurrency | samples in repeat 1, 2, 3 |", "|---|---|---|"]
    runs = [json.loads(Path(p).read_text()) for p in glob.glob(str(session / "*/run_c*_r*.json"))]
    for label in sorted({r["label"] for r in runs}):
        lines = (session / f"power_{label}.csv").read_text().splitlines()
        times = [float(r[0]) for r in csv.reader(l for l in lines if not l.startswith("#")) if r and r[0] != "epoch_s" and r[1]]
        for c in sorted({r["concurrency"] for r in runs if r["label"] == label}):
            counts = [sum(r["epoch_start"] <= t <= r["epoch_end"] for t in times)
                      for r in sorted((r for r in runs if r["label"] == label and r["concurrency"] == c), key=lambda r: r["repeat"])]
            rows.append(f"| {label} | {c} | {', '.join(map(str, counts))} |")
    write("mi300x_session1/power_samples.md", "\n".join(rows))

    # C1: per-case results of the GPU test, and what the environment really was.
    log = (session / "engine_cuda_test.txt").read_text()
    header = dict(l.split(": ", 1) for l in log.splitlines() if l.startswith("# ") and ": " in l)
    installed = re.search(r"Successfully installed .*?\btransformers-([\d.]+)", (session / "engine_pip.log").read_text()).group(1)
    default = [l for l in (session / "engine_default_tests.txt").read_text().splitlines() if " passed" in l][-1]
    table = ["# C1: engine vs Hugging Face on the MI300X (Qwen2.5-0.5B), extracted from the test output", "",
             f"- torch in the test environment: {header['# torch_version']}",
             f"- transformers recorded in the file header: {header['# transformers_version']} (the container's system Python: WRONG for these tests)",
             f"- transformers installed by pip into the test environment: {installed}",
             f"- default tests in the same environment: {default.strip('= ')}", ""]
    table += per_case_table(log)
    write("mi300x_session1/c1_engine_check.md", "\n".join(table))

    # The earlier cloud runs of the same comparison (CPU and NVIDIA L4).
    new_tokens = re.search(r"^NEW_TOKENS = (\d+)", (ROOT / "tests" / "test_qwen.py").read_text(), re.M).group(1)
    table = ["# Engine vs Hugging Face on Qwen2.5-0.5B: earlier cloud runs, extracted from their logs", "",
             f"3 prompts, {new_tokens} greedy new tokens each (NEW_TOKENS in tests/test_qwen.py, which the other two files reuse).",
             "Criteria (from the test files): BF16 logits exact; FP32 atol = rtol = 1e-5; greedy token IDs identical.", "",
             "| run | test file | dtype | english | code | chinese | whole run (all 6 cases) |", "|---|---|---|---|---|---|---|"]
    for run, test, name in (("CPU, dense cache", "tests/test_qwen.py", "qwen_run.txt"),
                            ("CPU, paged cache", "tests/test_qwen_paged.py", "qwen_paged_run.txt"),
                            ("NVIDIA L4, dense cache", "tests/test_qwen_cuda.py", "qwen_cuda_run.txt")):
        log = (raw / name).read_text()
        verdict = cases(log)
        summary = [l for l in log.splitlines() if re.search(r"=+ .*(passed|failed).* in ", l)][-1].strip("= ")
        table += [f"| {run} | {test} | {d} | " + " | ".join(verdict[d, p] for p in ("english", "code", "chinese")) + f" | {summary} |"
                  for d in ("bf16", "fp32")]
    paged = re.search(r"^(\d\.\d+\.\d+) (\S+) (\S+)$", (raw / "qwen_paged_run.txt").read_text(), re.M)
    gpu = dict(re.split(r"\s{2,}", l, maxsplit=1) for l in (raw / "gpu_env.txt").read_text().splitlines() if re.search(r"\s{2,}", l))
    table += ["", "Environments as recorded:",
              f"- CPU, paged: Python {paged.group(1)}, torch {paged.group(2)}, transformers {paged.group(3)}",
              "- CPU, dense: Python 3.12.3 (pytest's platform line); torch and transformers versions are not recorded in that log",
              f"- NVIDIA L4: torch {gpu['torch'].strip()}, transformers {gpu['transformers'].strip()}, Python {gpu['python'].strip()}, GPU and driver {gpu['GPU, driver'].strip()}"]
    table += ["", "## NVIDIA L4, per case and mode (from the run's output)", ""]
    table += per_case_table((raw / "qwen_cuda_run.txt").read_text())
    if "Python 3.12.3" not in (raw / "qwen_run.txt").read_text():
        raise SystemExit("the CPU dense log does not show Python 3.12.3")
    write("engine_vs_hf.md", clean("\n".join(table)))
    print("wrote", sorted(str(p.relative_to(ROOT)) for p in OUT.rglob("*") if p.is_file()))


def section(path, heading):
    """The lines under the first heading starting with `heading`, up to the next '## '."""
    lines = (OUT / path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(heading))
    body = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()


def table_rows(text):
    return [l for l in text.splitlines() if l.startswith("|")]


def build_doc():
    s1, c6 = "mi300x_session1", "mi300x_c6"
    head = dict(l.split("=", 1) for l in (OUT / s1 / "header.txt").read_text().splitlines())
    head6 = dict(l.split("=", 1) for l in (OUT / c6 / "header.txt").read_text().splitlines())
    summary = (OUT / s1 / "summary_final.md").read_text()
    report = (OUT / c6 / "c6_report.md").read_text()
    c1 = (OUT / s1 / "c1_engine_check.md").read_text()

    # Statements below are checked against the files.
    commands = re.findall(r"`(env [^`]*vllm serve[^`]*)`", summary + report)
    assert commands and all("--no-enable-prefix-caching" in c for c in commands), "prefix caching was not off everywhere"
    backends = table_rows(section(f"{s1}/summary_final.md", "## Attention backend"))[2:]
    assert backends and all("| ROCM_ATTN |" in r for r in backends), "attention was not ROCM_ATTN in every launch"
    assert all(r.rstrip(" |").endswith("ROCM_ATTN") for r in table_rows(section(f"{c6}/c6_report.md", "## Checks from each"))[2:])
    speed = section(f"{c6}/c6_report.md", "## Speed")
    predicted = re.search(r"Predicted speedup \(written before any server\): ([\d.]+x)", speed).group(1)
    measured = re.search(r"\| decode tok/s per request \| 1 \|.*\| ([\d.]+x) \|", speed).group(1)
    headline = table_rows(section(f"{s1}/summary_final.md", "## C2/C3"))  # that section only
    columns, baseline = headline[:2], [r for r in headline if r.startswith("| baseline |")]
    wrong = re.search(r"transformers recorded in the file header: ([\d.]+)", c1).group(1)
    right = re.search(r"transformers installed by pip into the test environment: ([\d.]+)", c1).group(1)

    def block(*lines):
        return "\n".join(lines)

    text = block(
        "# MI300X results", "",
        "<!-- Generated by scripts/results/make_results.py doc from docs/results/. Do not edit by hand. -->", "",
        "Pre-registered in [`mi300x_session1_plan.md`](mi300x_session1_plan.md) (C1-C5) and "
        "[`mi300x_c6_fp8_plan.md`](mi300x_c6_fp8_plan.md) (C6). Every number below is copied from a file in "
        "[`results/`](results/).", "",
        "## Read this first", "",
        f"- **Platform:** a single **virtualised** MI300X (VF), reported as `{head['gpu_name']}`. Not a bare-metal card.",
        "- **Workload:** invented: 64 short prompts, 128 requests of 128 output tokens per run. Not real traffic.",
        "- **Prefix caching was off** in every server launch.",
        "- **Attention ran on `ROCM_ATTN` in every launch**, including with AITER on. The only AITER use the server logs show is "
        "RMSNorm (including the fused add + RMSNorm). They do not establish that no other operation used AITER. "
        "So C3 does not compare attention kernels.",
        f"- **C6 numbers are not comparable with session 1's** (C2 to C5): both C6 arms used the token-ID option.",
        "- **Agreement with BF16 (C6) is descriptive only. It says nothing about answer quality**, which was not evaluated.",
        f"- **The C6 prediction ({predicted}) was not met ({measured}).** No claim is made about the cause.",
        f"- **Session 1's engine-check header recorded the wrong transformers version** ({wrong}); the tests ran with {right}.", "",
        "## Software", "",
        "| item | value |", "|---|---|",
        f"| image | `{head['image_tag']}` |",
        f"| vLLM / torch / HIP / ROCm in the container | {head['vllm_version']} / {head['torch_version']} / {head['torch_hip']} / {head['rocm_container']} |",
        f"| host tools | {head['amd_smi']} |",
        f"| repo commit, session 1 / C6 | `{head['commit']}` / `{head6['commit']}` |",
        "| files | [`inventory.txt`](results/mi300x_session1/inventory.txt), [`header.txt`](results/mi300x_session1/header.txt) |", "",
        "## C1: our engine vs Hugging Face on the GPU (Qwen2.5-0.5B)", "",
        "Source: [`c1_engine_check.md`](results/mi300x_session1/c1_engine_check.md). BF16 must match exactly; FP32 `atol = rtol = 1e-5`. "
        "Tolerances were not changed.", "",
        block(*table_rows(c1)), "",
        "## C2: vLLM baseline (Qwen2.5-7B)", "",
        "Source: [`summary_final.md`](results/mi300x_session1/summary_final.md). Median (min-max) of 3 repeats. The last column is exploratory.", "",
        block(*columns, *baseline), "",
        "## C3: AITER on vs off", "",
        "Source: same file. A difference counts only if the ratio is beyond 1.05 and the min-max ranges do not overlap.", "",
        section(f"{s1}/summary_final.md", "## C3 AITER"), "",
        "Order check, reversed launch order:", "",
        block(*table_rows(section(f"{s1}/summary_final.md", "## Order check"))), "",
        "Backend selected in each launch:", "",
        block(*["|".join(r.split("|")[:3]) + "|" for r in table_rows(section(f"{s1}/summary_final.md", "## Attention backend"))]), "",
        "## C4: power", "",
        "Gross GPU power (idle not subtracted) and joules per output token are in the `mean W` and `J/output token` columns:", "",
        block(*headline), "",
        f"Idle capture: {(OUT / s1 / 'power_idle_summary.txt').read_text().splitlines()[-1].removeprefix('idle ')}", "",
        "**Weak at high concurrency:** power was sampled about once a second, and the runs at concurrency 64 are so short that "
        "each holds only a sample or two. Counts ([`power_samples.md`](results/mi300x_session1/power_samples.md)):", "",
        block(*table_rows((OUT / s1 / "power_samples.md").read_text())), "",
        "## C5: predicted vs measured batch-1 decode speed", "",
        "Sources: [`summary_final.md`](results/mi300x_session1/summary_final.md), [`prediction.json`](results/mi300x_session1/prediction.json), "
        "[`microbench_bw.json`](results/mi300x_session1/microbench_bw.json). No claim is made about the cause of the gap.", "",
        section(f"{s1}/summary_final.md", "## C5"), "",
        "## C6: FP8 vs BF16 (Qwen2.5-7B, vLLM online FP8)", "",
        "Sources: [`c6_report.md`](results/mi300x_c6/c6_report.md), [`prediction_c6.json`](results/mi300x_c6/prediction_c6.json). "
        "**Not comparable with the tables above** (token-ID option in both arms).", "",
        speed, "",
        "### Agreement with BF16 launch 1 (descriptive only; says nothing about answer quality)", "",
        block(*table_rows(section(f"{c6}/c6_report.md", "## Agreement"))), "",
        "The first differing position for each prompt is listed in the report file.", "",
        "### Checks of the prediction's assumptions", "",
        block(*table_rows(section(f"{c6}/c6_report.md", "## Checks from each"))), "",
        [l for l in report.splitlines() if l.startswith("Expected loaded weights")][0], "",
        "## Not established by these results", "",
        "- Anything about bare-metal MI300X, more than one GPU, other models or real traffic.",
        "- The performance of our own engine: it was checked for agreement, never benchmarked.",
        "- The cause of any gap or difference. No profiling was done.",
        "- Statistical significance: 3 repeats give a median and a range.",
    )
    return text + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    elif sys.argv[1:] == ["allocator"]:
        allocator()
    elif sys.argv[1:] == ["doc"]:
        DOC.write_text(build_doc())
        print("wrote", DOC.relative_to(ROOT))
    else:
        raise SystemExit(__doc__)
