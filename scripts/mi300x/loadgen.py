"""Closed-loop streaming load generator for a vLLM OpenAI-compatible server (standard library only).

One run = N requests, cycling a fixed prompt list, at a fixed concurrency. The clock for throughput
starts when the first request is sent. Server start-up and compile time are never inside it: the
server is already up and warmed up, and start-up is logged separately by lib.sh.

STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import http.client
import json
import math
import statistics
import threading
import time

from common import read_header


def percentile(values, q):
    """Nearest-rank percentile of a non-empty list. round() removes float noise: 0.07 * 100 is 7.000000000000001."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(round(q * len(ordered), 9)) - 1))]


def one_request(host, port, model, prompt, max_tokens, return_token_ids=False):
    """Send one streamed completion. Returns a dict with timings, or {'error': ...}."""
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
        **({"return_token_ids": True} if return_token_ids else {}),
    })
    try:
        conn = http.client.HTTPConnection(host, port, timeout=900)
        t_send = time.perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return {"error": f"HTTP {response.status}: {response.read()[:200]!r}"}
        t_first = t_last = completion_tokens = None
        token_ids = []
        for raw in response:  # one server-sent-event line at a time
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                completion_tokens = event["usage"]["completion_tokens"]
            choices = event.get("choices") or []
            if choices and choices[0].get("token_ids"):
                token_ids.extend(choices[0]["token_ids"])  # new IDs in this chunk, even if its text is empty
            if choices and choices[0].get("text"):
                t_last = time.perf_counter()
                t_first = t_first or t_last
        t_end = time.perf_counter()
        conn.close()
    except Exception as error:  # a failed request makes the whole run invalid
        return {"error": f"{type(error).__name__}: {error}"}
    if t_first is None or completion_tokens is None:
        return {"error": "no text chunks or no usage block in the stream"}
    decode_tps = (completion_tokens - 1) / (t_last - t_first) if completion_tokens > 1 and t_last > t_first else None
    result = {"ttft_s": t_first - t_send, "latency_s": t_end - t_send,
              "completion_tokens": completion_tokens, "decode_tps": decode_tps}
    if return_token_ids:
        if len(token_ids) != completion_tokens:
            return {"error": f"got {len(token_ids)} token IDs for {completion_tokens} completion tokens"}
        result["token_ids"] = token_ids
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--kind", choices=["run", "warmup"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--header-kv", required=True)
    parser.add_argument("--return-token-ids", action="store_true", help="ask vLLM for, and save, each output's token IDs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.prompts) as f:
        prompts = [line.rstrip("\n") for line in f if line.strip()]
    results = [None] * args.requests
    counter, lock, go = [0], threading.Lock(), threading.Event()

    def worker():
        go.wait()
        while True:
            with lock:
                index = counter[0]
                counter[0] += 1
            if index >= args.requests:
                return
            results[index] = one_request(args.host, args.port, args.model,
                                         prompts[index % len(prompts)], args.max_tokens, args.return_token_ids)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for thread in threads:
        thread.start()
    epoch_start, t0 = time.time(), time.perf_counter()
    go.set()
    for thread in threads:
        thread.join()
    wall, epoch_end = time.perf_counter() - t0, time.time()

    ok = [r for r in results if r and "error" not in r]
    errors = [r["error"] for r in results if r is None or "error" in r]
    short = sum(r["completion_tokens"] != args.max_tokens for r in ok)
    valid = not errors and short == 0
    total = sum(r["completion_tokens"] for r in ok)
    ttfts = [r["ttft_s"] for r in ok]
    decode = [r["decode_tps"] for r in ok if r["decode_tps"] is not None]
    summary = {
        "header": read_header(args.header_kv), "kind": args.kind, "label": args.label,
        "repeat": args.repeat, "concurrency": args.concurrency, "requests": args.requests,
        "max_tokens": args.max_tokens, "prompts_file": args.prompts, "valid": valid,
        "return_token_ids": args.return_token_ids,
        "errors": errors[:5], "error_count": len(errors), "short_outputs": short,
        "epoch_start": epoch_start, "epoch_end": epoch_end, "wall_s": wall,
        "total_output_tokens": total, "throughput_tok_s": total / wall if wall else None,
        "ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "ttft_p99_s": percentile(ttfts, 0.99) if ttfts else None,
        "decode_tps_median": statistics.median(decode) if decode else None,
        "requests_detail": results,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{args.label} c={args.concurrency} {args.kind} r={args.repeat}: valid={valid} "
          f"errors={len(errors)} short={short} tok/s={summary['throughput_tok_s']}")
    raise SystemExit(0 if valid else 2)


if __name__ == "__main__":
    main()
