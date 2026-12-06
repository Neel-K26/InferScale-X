"""Copy-bandwidth micro-benchmark: achievable HBM bandwidth, for the C5 prediction.

Counts read + write bytes (2 x size). Decoding mostly reads, so this may not equal weight-read
bandwidth. Run on one GPU with nothing else running. 1 GB = 1e9 bytes.
STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import json
import statistics

import torch

from common import read_header

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--header-kv", required=True)
parser.add_argument("--gib", type=float, default=4.0)
parser.add_argument("--iters", type=int, default=20)
args = parser.parse_args()

size = int(args.gib * 2**30)
src = torch.empty(size, dtype=torch.uint8, device="cuda").fill_(1)  # "cuda" means HIP under ROCm
dst = torch.empty_like(src)
for _ in range(5):  # warmup
    dst.copy_(src)
torch.cuda.synchronize()
seconds = []
for _ in range(args.iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    dst.copy_(src)
    end.record()
    torch.cuda.synchronize()
    seconds.append(start.elapsed_time(end) / 1e3)
rates = [2 * size / s / 1e9 for s in seconds]  # GB/s, read + write
result = {
    "header": read_header(args.header_kv), "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__, "hip": torch.version.hip, "buffer_bytes": size, "iters": args.iters,
    "counted_bytes_per_copy": 2 * size, "median_GBps": statistics.median(rates),
    "min_GBps": min(rates), "max_GBps": max(rates),
    "note": "read+write copy bandwidth, not read-only; GB = 1e9 bytes",
}
json.dump(result, open(args.out, "w"), indent=1)
print(f"copy bandwidth: median {result['median_GBps']:.0f} GB/s (min {result['min_GBps']:.0f}, max {result['max_GBps']:.0f})")
