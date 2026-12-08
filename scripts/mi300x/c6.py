"""C6, pre-registered in docs/mi300x_c6_fp8_plan.md: FP8 vs BF16 serving.

  c6.py predict --model-dir DIR --header-kv KV --out FILE   (before any server; reads only shard headers)
  c6.py report  --dir OUT --out FILE                         (speedup, agreement with BF16, log checks)

Agreement is DESCRIPTIVE: equal token IDs are not a measure of answer quality. No claim about causes.
Standard library only.
"""

import argparse
import glob
import json
import os
import re

from common import comment_lines, read_header
from predict import safetensors_header
from summarize import attention_backend, fmt, stats

LAUNCHES = (1, 2, 3)
PROMPTS = 64
BINS = ((1, 1), (2, 8), (9, 32), (33, 64), (65, 128))


def predict(model_dir, ctx=100):
    """Bytes read per decoded token in BF16 and under the two FP8 assumptions."""
    config = json.load(open(os.path.join(model_dir, "config.json")))
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    tensors = {}
    for shard in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        tensors.update(safetensors_header(shard))
    sizes = {"linear": 0, "lm_head": 0, "other": 0, "embedding": 0}
    for name, info in tensors.items():
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        if name.endswith("embed_tokens.weight"):
            sizes["embedding"] += nbytes
        elif name == "lm_head.weight":
            sizes["lm_head"] += nbytes
        elif (".self_attn." in name or ".mlp." in name) and name.endswith(".weight"):
            sizes["linear"] += nbytes  # BF16 bytes; FP8 would be half
        else:
            sizes["other"] += nbytes  # biases and norm weights
    kv = config["num_hidden_layers"] * 2 * config["num_key_value_heads"] * head_dim * 2
    always = sizes["other"] + config["hidden_size"] * 2 + kv * ctx  # incl. one embedding row
    bf16 = sizes["linear"] + sizes["lm_head"] + always
    primary = sizes["linear"] // 2 + sizes["lm_head"] + always
    alternative = sizes["linear"] // 2 + sizes["lm_head"] // 2 + always
    total = sum(sizes.values())
    return {
        "ctx": ctx, "bytes_per_token": {"bf16": bf16, "fp8_primary": primary, "fp8_lm_head_too": alternative},
        "predicted_speedup": {"primary": bf16 / primary, "lm_head_too": bf16 / alternative},
        "expected_loaded_weights_GiB": {"bf16": total / 2**30, "fp8_primary": (total - sizes["linear"] // 2) / 2**30,
                                        "fp8_lm_head_too": (total - sizes["linear"] // 2 - sizes["lm_head"] // 2) / 2**30},
        "assumptions_to_verify_from_the_vllm_log": ["quantization=fp8", "linear weights in the layers are FP8",
                                                    "LM head stays BF16 (primary)", "KV cache stays BF16"],
    }


def load_run(directory, arm, launch, concurrency):
    path = os.path.join(directory, f"c6_{arm}_{launch}", f"run_c{concurrency}_r1.json")
    return json.load(open(path)) if os.path.exists(path) else None


def output_ids(run):
    """Token IDs of requests 0..63 (each prompt once), or None if they are not all there."""
    detail = (run or {}).get("requests_detail", [])[:PROMPTS]
    ids = [r.get("token_ids") for r in detail if r]
    return ids if len(ids) == PROMPTS and all(ids) else None


def first_divergence(reference, other):
    """1-based position of the first differing token, or None if the sequences are equal."""
    for position, (a, b) in enumerate(zip(reference, other), 1):
        if a != b:
            return position
    return None if len(reference) == len(other) else min(len(reference), len(other)) + 1


def speed_section(directory, prediction):
    lines = ["## Speed (median and min-max over launches; speedup = FP8 / BF16 of the medians)", "",
             "| metric | concurrency | BF16 | FP8 | valid launches (BF16, FP8) | speedup |", "|---|---|---|---|---|---|"]
    for metric, concurrency, title in (("decode_tps_median", 1, "decode tok/s per request"),
                                       ("throughput_tok_s", 1, "output tok/s"), ("throughput_tok_s", 16, "output tok/s")):
        values = {}
        for arm in ("bf16", "fp8"):
            runs = [load_run(directory, arm, k, concurrency) for k in LAUNCHES]
            values[arm] = [r[metric] for r in runs if r and r.get("valid") and r.get(metric) is not None]
        bf16, fp8 = stats(values["bf16"]), stats(values["fp8"])
        ratio = f"{fp8[0] / bf16[0]:.3f}x" if bf16[0] and fp8[0] else "n/a"
        lines.append(f"| {title} | {concurrency} | {fmt(bf16)} | {fmt(fp8)} | {len(values['bf16'])}, {len(values['fp8'])} | {ratio} |")
    if prediction:
        p = prediction["predicted_speedup"]
        lines += ["", f"**Predicted speedup (written before any server): {p['primary']:.3f}x (primary)**; {p['lm_head_too']:.3f}x if the "
                  "LM head were FP8 too. Compare with the decode tok/s row. No claim about the cause of any gap."]
    return lines


def agreement_section(directory):
    lines = ["", "## Agreement of greedy token IDs with BF16 launch 1 (descriptive only, NOT a quality measure)", ""]
    reference = output_ids(load_run(directory, "bf16", 1, 1))
    if reference is None:
        return lines + ["Reference run missing or without token IDs: not computed."]
    lines += ["| compared run | prompts identical for all 128 tokens | first divergence in bins " +
              ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in BINS) + " |", "|---|---|---|"]
    details = []
    for arm, launch, name in [("fp8", k, f"FP8 launch {k}") for k in LAUNCHES] + [("bf16", k, f"BF16 launch {k} (control)") for k in (2, 3)]:
        ids = output_ids(load_run(directory, arm, launch, 1))
        if ids is None:
            lines.append(f"| {name} | n/a | n/a |")
            continue
        positions = [first_divergence(a, b) for a, b in zip(reference, ids)]
        same = sum(p is None for p in positions)
        bins = [sum(p is not None and low <= p <= high for p in positions) for low, high in BINS]
        lines.append(f"| {name} | {same}/{PROMPTS} ({100 * same / PROMPTS:.1f}%) | {', '.join(map(str, bins))} |")
        details.append(f"- {name}: " + (", ".join(f"p{i}@{p}" for i, p in enumerate(positions) if p is not None) or "none"))
    return lines + ["", "First differing position per prompt (p<prompt index>@<token position>):", ""] + details


def log_section(directory):
    lines = ["", "## Checks from each server log", "",
             "| launch | quantization | KV cache dtype | model loading GiB | attention backend |", "|---|---|---|---|---|"]
    for launch in LAUNCHES:
        for arm in ("bf16", "fp8"):
            label = f"c6_{arm}_{launch}"
            path = os.path.join(directory, f"server_{label}.log")
            text = open(path, errors="replace").read() if os.path.exists(path) else ""
            found = lambda pattern: (m.group(1) if (m := re.search(pattern, text)) else "not found")
            lines.append(f"| {label} | {found(r'quantization=([A-Za-z0-9_]+)')} | {found(r'kv_cache_dtype=([A-Za-z0-9_.]+)')} | "
                         f"{found(r'Model loading took ([0-9.]+) GiB')} | {attention_backend(path)[0] or 'unknown'} |")
    return lines


def report(directory):
    path = os.path.join(directory, "prediction_c6.json")
    prediction = json.load(open(path)) if os.path.exists(path) else None
    header = os.path.join(directory, "header.kv")
    lines = ["<!--"] + comment_lines(read_header(header), drop=("serve_cmd", "serve_env", "server_label")) + ["-->", ""]
    lines += ["# C6: FP8 vs BF16 (Qwen2.5-7B, invented workload)", "",
              "**Both arms use loadgen's token-ID option, so these absolute numbers are NOT comparable with session 1's tables.**", ""]
    lines += speed_section(directory, prediction) + agreement_section(directory) + log_section(directory)
    if prediction:
        loaded = prediction["expected_loaded_weights_GiB"]
        lines += ["", f"Expected loaded weights: BF16 {loaded['bf16']:.2f} GiB; FP8 {loaded['fp8_primary']:.2f} GiB (primary) "
                  f"or {loaded['fp8_lm_head_too']:.2f} GiB (LM head too)."]
    lines += ["", "## Serve commands", ""]
    for launch in LAUNCHES:
        for arm in ("bf16", "fp8"):
            command = os.path.join(directory, f"serve_cmd_c6_{arm}_{launch}.txt")
            if os.path.exists(command):
                lines.append(f"- c6_{arm}_{launch}: `{open(command).read().strip()}`")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["predict", "report"])
    parser.add_argument("--model-dir")
    parser.add_argument("--header-kv")
    parser.add_argument("--dir")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.mode == "predict":
        result = {"header": read_header(args.header_kv), **predict(args.model_dir)}
        json.dump(result, open(args.out, "w"), indent=1)
        print("predicted FP8/BF16 speedup: %(primary).3fx (primary), %(lm_head_too).3fx (LM head too)" % result["predicted_speedup"])
        print("bytes per token:", result["bytes_per_token"])
    else:
        open(args.out, "w").write(report(args.dir))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
