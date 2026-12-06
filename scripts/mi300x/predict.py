"""C5 prediction, written BEFORE any sweep: batch-1 decode tokens/s = BW / (W + K * ctx).

W   = weight bytes read per token: every tensor except the embedding table, plus one embedding row.
K   = KV-cache bytes per context token = layers * 2 * kv_heads * head_dim * dtype bytes.
ctx = average context length during decoding (default 100 tokens).
BW  = two figures, shown side by side: the published peak (NOT VERIFIED) and measured copy bandwidth.
Reads W and K from the downloaded model files, not from memory. No server is needed.
STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import glob
import json
import os
import struct
import time

from common import read_header

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
EXPECTED_W_BYTES = 14_141_245_440  # computed on the laptop from Hugging Face metadata, for Qwen/Qwen2.5-7B
ASSUMPTIONS = [
    "decoding is memory-bound", "every non-embedding weight is read once per token, in BF16, with no reuse",
    "KV cache and activations add little", "launch overhead, sampling and scheduling are ignored",
    "one GPU, no tensor parallelism", "vLLM serves BF16",
    "copy bandwidth counts reads and writes, but decoding mostly reads",
]


def safetensors_header(path):
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--microbench", required=True)
    parser.add_argument("--header-kv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ctx", type=int, default=100)
    parser.add_argument("--published-peak-bytes-per-s", type=float, default=5.3e12)
    args = parser.parse_args()

    config = json.load(open(os.path.join(args.model_dir, "config.json")))
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    head_dim = config.get("head_dim") or hidden // heads
    tensors = {}
    for shard in sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors"))):
        tensors.update(safetensors_header(shard))
    weight_bytes = embedding_row = 0
    for name, info in tensors.items():
        begin, end = info["data_offsets"]
        if name == "model.embed_tokens.weight":
            embedding_row = hidden * DTYPE_BYTES[info["dtype"]]
        else:
            weight_bytes += end - begin
    weight_bytes += embedding_row
    kv_per_token = config["num_hidden_layers"] * 2 * config["num_key_value_heads"] * head_dim * 2
    denominator = weight_bytes + kv_per_token * args.ctx

    bandwidths = {"published_peak (NOT VERIFIED)": args.published_peak_bytes_per_s}
    if os.path.exists(args.microbench):
        bandwidths["measured_copy"] = json.load(open(args.microbench))["median_GBps"] * 1e9
    predictions = {name: {"bytes_per_s": bw, "tokens_per_s": bw / denominator, "ms_per_token": 1e3 * denominator / bw}
                   for name, bw in bandwidths.items()}
    result = {
        "header": read_header(args.header_kv), "written_at_epoch": time.time(),
        "formula": "tokens_per_s = BW / (W + K * ctx)", "W_bytes": weight_bytes,
        "K_bytes_per_context_token": kv_per_token, "ctx": args.ctx, "denominator_bytes": denominator,
        "W_matches_hub_metadata_check": weight_bytes == EXPECTED_W_BYTES, "predictions": predictions,
        "assumptions": ASSUMPTIONS,
        "note": "the published peak is the author's recollection of AMD's specification and must be verified",
    }
    json.dump(result, open(args.out, "w"), indent=1)
    for name, p in predictions.items():
        print(f"predicted batch-1 decode: {p['tokens_per_s']:.1f} tokens/s using {name} ({p['bytes_per_s'] / 1e9:.0f} GB/s)")
    print(f"W = {weight_bytes:,} B (matches laptop metadata check: {result['W_matches_hub_metadata_check']}); K = {kv_per_token:,} B")


if __name__ == "__main__":
    main()
