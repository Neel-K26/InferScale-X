"""Summarise MI300X session-1 runs into a markdown file with provenance. Standard library only.

Reads <dir>/<label>/run_c*_r*.json (kind == run), optional power_<label>.csv, prediction.json, startup_*.json.
Only VALID runs count. Median and min-max are over the valid repeats. Pre-registered tables: C2 baseline,
C3 AITER on/off (with the order-check replicate), C4 power, C5 predicted vs measured. p99 is exploratory.
STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
from collections import defaultdict

from common import comment_lines, read_header

RATIO_THRESHOLD = 1.05  # pre-registered decision rule for C3


def stats(values):
    values = [v for v in values if v is not None]
    return (statistics.median(values), min(values), max(values)) if values else (None, None, None)


def fmt(triple, digits=1):
    if triple[0] is None:
        return "n/a"
    return f"{triple[0]:.{digits}f} ({triple[1]:.{digits}f}-{triple[2]:.{digits}f})"


def load_power(path):
    samples = []
    if os.path.exists(path):
        for row in csv.reader(line for line in open(path) if not line.startswith("#")):
            if len(row) >= 2 and row[0] != "epoch_s" and row[1] != "":
                samples.append((float(row[0]), float(row[1])))
    return samples


def mean_power(samples, start, end):
    inside = [w for t, w in samples if start <= t <= end]
    return statistics.mean(inside) if inside else None


def collect(directory, only_labels):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(directory, "*", "run_c*_r*.json"))):
        run = json.load(open(path))
        if run["kind"] == "run" and (not only_labels or run["label"] in only_labels):
            groups[run["label"], run["concurrency"]].append(run)
    return groups


def row_stats(runs, power):
    good = [r for r in runs if r["valid"]]
    energy = []
    for r in good:
        watts = mean_power(power, r["epoch_start"], r["epoch_end"])
        energy.append(None if watts is None else (watts, watts * r["wall_s"] / r["total_output_tokens"]))
    return {
        "n": f"{len(good)}/{len(runs)}", "tput": stats([r["throughput_tok_s"] for r in good]),
        "ttft": stats([r["ttft_median_s"] for r in good]), "decode": stats([r["decode_tps_median"] for r in good]),
        "p99": stats([r["ttft_p99_s"] for r in good]),
        "watts": stats([e[0] for e in energy if e]), "jpt": stats([e[1] for e in energy if e]),
    }


def decision(on, off, higher_is_better):
    """C3 rule: a difference is reported only if ratio > 1.05 AND the min-max ranges do not overlap."""
    if None in (on[0], off[0]) or off[0] == 0:
        return "n/a"
    ratio = on[0] / off[0]
    if higher_is_better:
        better, worse = ratio > RATIO_THRESHOLD and on[1] > off[2], ratio < 1 / RATIO_THRESHOLD and on[2] < off[1]
    else:
        better, worse = ratio < 1 / RATIO_THRESHOLD and on[2] < off[1], ratio > RATIO_THRESHOLD and on[1] > off[2]
    return f"{ratio:.3f}: " + ("ON better" if better else "ON worse" if worse else "no clear difference")


# How vLLM announces the attention backend it picked (the first form was seen in 0.27.1 on ROCm).
BACKEND_PATTERNS = [r"Overriding with ([A-Z][A-Z0-9_]+) out of potential backends",
                    r"Using ([A-Z][A-Z0-9_]*(?:ATTN|ATTENTION)[A-Z0-9_]*)",
                    r"[Aa]ttention backend[:= ]+['\"]?([A-Z][A-Z0-9_]+)"]


def attention_backend(log_path):
    """(backend name, the log line it came from), or (None, reason)."""
    if not os.path.exists(log_path):
        return None, "no server log"
    for line in open(log_path, errors="replace"):
        for pattern in BACKEND_PATTERNS:
            match = re.search(pattern, line)
            if match:
                return match.group(1), line.strip()[-220:]
    return None, "no line matched: read the server log"


def backend_section(directory, labels):
    found = {label: attention_backend(os.path.join(directory, f"server_{label}.log")) for label in labels}
    lines = ["", "## Attention backend selected in each launch (from its server log)", "",
             "| label | backend | log line |", "|---|---|---|"]
    lines += [f"| {label} | {name or 'unknown'} | `{evidence.replace('|', '/')}` |" for label, (name, evidence) in found.items()]
    for on, off in (("aiter_on", "aiter_off"), ("aiter_rev_on", "aiter_rev_off")):
        if on in found and off in found:
            a, b = found[on][0], found[off][0]
            if a is None or b is None:
                lines += ["", f"**{on} vs {off}: the backend could not be determined for both, so it is unknown whether they differ.**"]
            elif a == b:
                lines += ["", f"**{on} and {off} selected the SAME attention backend ({a}): this on/off comparison does not compare attention backends.**"]
            else:
                lines += ["", f"{on} selected {a}; {off} selected {b}."]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--labels", nargs="*", default=[])
    args = parser.parse_args()
    groups = collect(args.dir, args.labels)
    labels = sorted({label for label, _ in groups})
    power = {label: load_power(os.path.join(args.dir, f"power_{label}.csv")) for label in labels}
    table = {key: row_stats(runs, power[key[0]]) for key, runs in groups.items()}

    base = read_header(os.path.join(args.dir, "header.kv"))
    lines = ["<!--"] + comment_lines(base, drop=("serve_cmd", "serve_env", "server_label")) + [
        "# serve_cmd: see the per-label provenance table below (one server launch per label)", "-->", "",
        "# Session-1 summary", "",
        "Synthetic fixed workload. Median (min-max) over valid repeats. Start-up time is NOT in any throughput figure.", ""]

    lines += ["## Provenance per label (from each run's own header)", "", "| label | commit | dirty files | image id | serve command |", "|---|---|---|---|---|"]
    seen = {}
    for (label, _), runs in sorted(groups.items()):
        if label in seen:  # one row per launch, not one per concurrency
            continue
        h = runs[0]["header"]
        seen[label] = (h.get("commit"), h.get("image_id"))
        lines.append(f"| {label} | {h.get('commit')} | {h.get('dirty_files')} | {h.get('image_id')} | `{h.get('serve_cmd')}` |")
    if len(set(seen.values())) > 1:
        lines += ["", "**WARNING: labels differ in commit or image id; do not compare them.**"]
    if any(r["header"].get("dirty_files") not in ("0", None) for rs in groups.values() for r in rs):
        lines += ["", "**WARNING: the repository had uncommitted changes when these runs were made.**"]

    lines += backend_section(args.dir, labels)

    lines += ["", "## C2/C3 per label and concurrency", "",
              "| label | c | valid | output tok/s | median TTFT s | decode tok/s per request | mean W | J/output token | p99 TTFT s (exploratory) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for (label, c), s in sorted(table.items()):
        lines.append(f"| {label} | {c} | {s['n']} | {fmt(s['tput'])} | {fmt(s['ttft'], 3)} | {fmt(s['decode'])} | "
                     f"{fmt(s['watts'], 0)} | {fmt(s['jpt'], 3)} | {fmt(s['p99'], 3)} |")

    for on, off, title in (("aiter_on", "aiter_off", "C3 AITER on vs off"),
                           ("aiter_rev_on", "aiter_rev_off", "Order check (reversed launch order, concurrency 1 and 16 only)")):
        concs = sorted({c for (label, c) in table if label in (on, off)})
        if concs and all((on, c) in table and (off, c) in table for c in concs):
            lines += ["", f"## {title}", "", "Ratio = ON / OFF of the medians. Rule: a difference only if the ratio is beyond 1.05 and the ranges do not overlap.", "",
                      "| c | throughput ON/OFF | median TTFT ON/OFF |", "|---|---|---|"]
            lines += [f"| {c} | {decision(table[on, c]['tput'], table[off, c]['tput'], True)} | "
                      f"{decision(table[on, c]['ttft'], table[off, c]['ttft'], False)} |" for c in concs]

    prediction_path = os.path.join(args.dir, "prediction.json")
    if os.path.exists(prediction_path) and ("baseline", 1) in table:
        prediction = json.load(open(prediction_path))
        measured = table["baseline", 1]["decode"]
        lines += ["", "## C5 predicted vs measured batch-1 decode tokens/s (no claim about the cause)", "",
                  f"Formula: {prediction['formula']}; W = {prediction['W_bytes']:,} B; K = {prediction['K_bytes_per_context_token']:,} B per context token; ctx = {prediction['ctx']}.",
                  f"Measured = (output tokens - 1) / (last token time - first token time) per request at concurrency 1, median {fmt(measured)}.", "",
                  "| bandwidth figure | GB/s | predicted tok/s | measured tok/s | measured / predicted | gap tok/s |", "|---|---|---|---|---|---|"]
        for name, p in prediction["predictions"].items():
            if measured[0] is not None:
                lines.append(f"| {name} | {p['bytes_per_s'] / 1e9:.0f} | {p['tokens_per_s']:.1f} | {measured[0]:.1f} | "
                             f"{measured[0] / p['tokens_per_s']:.3f} | {measured[0] - p['tokens_per_s']:+.1f} |")
        lines += ["", "The published-peak figure is not verified. Copy bandwidth counts reads and writes."]

    startups = sorted(glob.glob(os.path.join(args.dir, "startup_*.json")))
    if startups:
        lines += ["", "## Server start-up (logged separately, excluded from all throughput figures)", "", "| label | cold start | seconds to ready |", "|---|---|---|"]
        for path in startups:
            s = json.load(open(path))
            lines.append(f"| {s['label']} | {s['cold_start']} | {s['seconds_to_ready']:.0f} |")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
