"""Tests for the Python helpers in scripts/mi300x: percentile, prediction arithmetic, the load generator
(against a fake streaming server on localhost), the summary rules, and the power-sample parser.

Localhost only, no GPU, nothing downloaded. NOT covered: every shell script, docker, amd-smi, vLLM, the real
`amd-smi` output format (the parser tests use shapes I guessed), and anything on the MI300X box itself.
"""

import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "scripts" / "mi300x"
sys.path.insert(0, str(TOOLS))
import loadgen  # noqa: E402
import power_sampler  # noqa: E402
import summarize  # noqa: E402


# ---------------------------------------------------------------- (a) percentile
@pytest.mark.parametrize("n", [1, 2, 3, 10, 64, 100, 128])
@pytest.mark.parametrize("q", [0.01, 0.07, 0.1, 0.5, 0.57, 0.9, 0.99, 1.0])
def test_percentile_equals_exact_nearest_rank(n, q):
    values = [(i * 37) % n + i / 1000 for i in range(n)]  # unsorted, distinct
    rank = math.ceil(Fraction(str(q)) * n)  # exact decimal arithmetic, no float error
    assert loadgen.percentile(values, q) == sorted(values)[rank - 1]


def test_percentile_known_answers():
    assert loadgen.percentile([42.0], 0.99) == 42.0 and loadgen.percentile([42.0], 0.0001) == 42.0
    assert loadgen.percentile(list(range(1, 101)), 0.99) == 99
    assert loadgen.percentile(list(range(1, 11)), 0.5) == 5
    assert loadgen.percentile([5, 1, 9], 1.0) == 9 and loadgen.percentile([5, 1, 9], 0.0001) == 1


# ---------------------------------------------------------------- (b) predict.py arithmetic
def test_predict_with_the_7b_numbers(tmp_path, capsys):
    embed, other = 1_089_994_752, 14_141_238_272  # byte counts from the Hub metadata for Qwen2.5-7B
    header = json.dumps({
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [152064, 3584], "data_offsets": [0, embed]},
        "model.layers.0.big.weight": {"dtype": "BF16", "shape": [other // 2], "data_offsets": [embed, embed + other]},
    }).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)  # header only
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 3584, "num_attention_heads": 28,
        "num_key_value_heads": 4, "num_hidden_layers": 28}))
    (tmp_path / "header.kv").write_text("commit=test\n")
    out = tmp_path / "prediction.json"
    shown = subprocess.run([sys.executable, str(TOOLS / "predict.py"), "--model-dir", str(tmp_path),
        "--microbench", str(tmp_path / "missing.json"), "--header-kv", str(tmp_path / "header.kv"),
        "--out", str(out), "--published-peak-bytes-per-s", "5.3e12"], capture_output=True, text=True, check=True).stdout
    print(shown)
    result = json.loads(out.read_text())
    assert result["W_bytes"] == 14_141_245_440 and result["K_bytes_per_context_token"] == 57_344
    assert result["W_matches_hub_metadata_check"] is True
    assert result["denominator_bytes"] == 14_141_245_440 + 57_344 * 100
    prediction = result["predictions"]["published_peak (NOT VERIFIED)"]
    assert prediction["tokens_per_s"] == pytest.approx(5.3e12 / 14_146_979_840, rel=1e-12)
    assert 374.6 < prediction["tokens_per_s"] < 374.7 and 2.66 < prediction["ms_per_token"] < 2.67
    assert list(result["predictions"]) == ["published_peak (NOT VERIFIED)"]  # no measured figure was given


# ---------------------------------------------------------------- (c) loadgen against a fake server
class FakeServer:
    """Streams `tokens` text chunks (first after first_delay, then gap apart), then a usage chunk and [DONE]."""

    def __init__(self, first_delay=0.05, gap=0.01, tokens=None, usage=True, ids=True):
        self.ids = ids
        self.first_delay, self.gap, self.tokens, self.usage = first_delay, gap, tokens, usage
        self.prompts, self.bodies, self.paths = [], [], []
        self.active, self.max_active, self.lock = 0, 0, threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # body ends when the connection closes

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.prompts.append(body["prompt"])
                    outer.bodies.append(body)
                    outer.paths.append(self.path)
                    outer.active += 1
                    outer.max_active = max(outer.max_active, outer.active)
                try:
                    if "FAIL" in body["prompt"]:
                        self.send_error(500)
                        return
                    count = outer.tokens or body["max_tokens"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    time.sleep(outer.first_delay)
                    for i in range(count):
                        time.sleep(outer.gap if i else 0)
                        choice = {"text": "x"}
                        if body.get("return_token_ids") and outer.ids:
                            choice = {"text": "x" if i != 1 else "", "token_ids": [100 + i]}  # one chunk has no text
                        self.wfile.write(f'data: {json.dumps({"choices": [choice]})}\n\n'.encode())
                        self.wfile.flush()
                    if outer.usage:
                        self.wfile.write(f'data: {json.dumps({"choices": [], "usage": {"completion_tokens": count}})}\n\n'.encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                finally:
                    with outer.lock:
                        outer.active -= 1

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def run_loadgen(server, tmp_path, prompts, concurrency, requests, max_tokens, extra=()):
    (tmp_path / "prompts.txt").write_text("\n".join(prompts) + "\n")
    (tmp_path / "header.kv").write_text("commit=test\n")
    done = subprocess.run([sys.executable, str(TOOLS / "loadgen.py"), "--port", str(server.httpd.server_address[1]),
        "--model", "m", "--prompts", str(tmp_path / "prompts.txt"), "--concurrency", str(concurrency),
        "--requests", str(requests), "--max-tokens", str(max_tokens), "--kind", "run", "--label", "t",
        "--header-kv", str(tmp_path / "header.kv"), "--out", str(tmp_path / "out.json"), *extra], capture_output=True, text=True)
    return done.returncode, json.loads((tmp_path / "out.json").read_text())


@pytest.fixture
def fake():
    servers = []
    yield lambda **kwargs: servers.append(FakeServer(**kwargs)) or servers[-1]
    for server in servers:
        server.close()


def test_loadgen_ttft_token_counts_and_prompt_cycling(tmp_path, fake):
    server = fake(first_delay=0.08, gap=0.02)
    code, run = run_loadgen(server, tmp_path, ["a", "b", "c"], concurrency=1, requests=4, max_tokens=6)
    assert code == 0 and run["valid"] and run["error_count"] == 0 and run["short_outputs"] == 0
    assert run["total_output_tokens"] == 24 and all(r["completion_tokens"] == 6 for r in run["requests_detail"])
    assert all(0.08 <= r["ttft_s"] < 0.5 for r in run["requests_detail"])  # delay is a lower bound
    assert 20 < run["decode_tps_median"] <= 51  # 5 gaps of 20 ms: at most 50 tokens/s
    assert run["throughput_tok_s"] == pytest.approx(24 / run["wall_s"])
    assert server.prompts == ["a", "b", "c", "a"] and run["header"] == {"commit": "test"}


def test_loadgen_concurrency_is_respected(tmp_path, fake):
    server = fake(first_delay=0.05, gap=0.01)
    _, serial = run_loadgen(server, tmp_path, ["p"], concurrency=1, requests=8, max_tokens=5)
    assert server.max_active == 1
    server.max_active = 0
    _, parallel = run_loadgen(server, tmp_path, ["p"], concurrency=4, requests=8, max_tokens=5)
    assert server.max_active == 4 and parallel["wall_s"] < 0.6 * serial["wall_s"]
    assert parallel["total_output_tokens"] == serial["total_output_tokens"] == 40


def test_loadgen_a_failing_request_invalidates_the_run(tmp_path, fake):
    code, run = run_loadgen(fake(), tmp_path, ["ok", "FAIL this one", "ok"], concurrency=1, requests=4, max_tokens=5)
    assert code == 2 and run["valid"] is False and run["error_count"] == 1
    assert "500" in run["errors"][0] and run["total_output_tokens"] == 15  # only the 3 good requests count


@pytest.mark.parametrize("options", [{"tokens": 3}, {"usage": False}], ids=["short_output", "no_usage_block"])
def test_loadgen_short_or_unmeasured_outputs_invalidate_the_run(tmp_path, fake, options):
    code, run = run_loadgen(fake(**options), tmp_path, ["p"], concurrency=2, requests=4, max_tokens=6)
    assert code == 2 and run["valid"] is False
    assert run["short_outputs"] == 4 if "tokens" in options else run["error_count"] == 4


# ---------------------------------------------------------------- (d) summarize.py rules
@pytest.mark.parametrize("on, off, higher_is_better, expected", [
    ((110, 105, 115), (100, 95, 102), True, "ON better"),            # ratio 1.10, ranges apart
    ((110, 100, 115), (100, 95, 105), True, "no clear difference"),  # ratio 1.10 but ranges overlap
    ((104, 103, 105), (100, 99, 101), True, "no clear difference"),  # ranges apart but ratio 1.04
    ((105, 104, 106), (100, 99, 101), True, "no clear difference"),  # ratio exactly 1.05 is not "beyond"
    ((90, 88, 92), (100, 98, 102), True, "ON worse"),
    ((0.9, 0.88, 0.92), (1.0, 0.98, 1.02), False, "ON better"),       # lower TTFT is better
    ((1.2, 1.18, 1.22), (1.0, 0.98, 1.02), False, "ON worse"),
    ((0.97, 0.96, 0.98), (1.0, 0.99, 1.01), False, "no clear difference"),
])
def test_c3_rule(on, off, higher_is_better, expected):
    assert summarize.decision(on, off, higher_is_better).endswith(expected)


def test_c3_rule_handles_missing_data():
    assert summarize.decision((None, None, None), (100, 99, 101), True) == "n/a"


def synthetic_run(label, concurrency, repeat, tput, valid=True, ttft=1.0):
    return {"kind": "run", "label": label, "concurrency": concurrency, "repeat": repeat, "valid": valid,
            "throughput_tok_s": tput, "ttft_median_s": ttft, "ttft_p99_s": ttft, "decode_tps_median": tput / 2,
            "epoch_start": 0.0, "epoch_end": 1.0, "wall_s": 1.0, "total_output_tokens": 100,
            "header": {"commit": "abc", "dirty_files": "0", "image_id": "sha256:x", "serve_cmd": f"serve {label}"}}


def test_summary_excludes_invalid_runs_and_applies_the_c3_rule(tmp_path):
    (tmp_path / "header.kv").write_text("commit=abc\ndirty_files=0\nserve_cmd=ignored\n")
    runs = {"baseline": {1: [100, 110, 999]},  # the 999 run is invalid and must not count
            "aiter_on": {1: [110, 112, 114], 4: [101, 103, 105]},
            "aiter_off": {1: [100, 101, 102], 4: [100, 102, 104]}}
    for label, by_concurrency in runs.items():
        (tmp_path / label).mkdir()
        for concurrency, values in by_concurrency.items():
            for repeat, value in enumerate(values, 1):
                run = synthetic_run(label, concurrency, repeat, value, valid=value != 999)
                (tmp_path / label / f"run_c{concurrency}_r{repeat}.json").write_text(json.dumps(run))
    subprocess.run([sys.executable, str(TOOLS / "summarize.py"), "--dir", str(tmp_path), "--out", str(tmp_path / "s.md")], check=True)
    text = (tmp_path / "s.md").read_text()
    assert "| baseline | 1 | 2/3 | 105.0 (100.0-110.0) |" in text and "999" not in text
    for label in runs:  # provenance: one row per launch, although aiter_on/off each have two concurrencies
        assert text.count(f"| {label} | abc | 0 | sha256:x | `serve {label}` |") == 1
    assert "| 1 | 1.109: ON better |" in text.replace("| 1.109: ON better | 1.000: no clear difference |", "| 1.109: ON better |")
    assert "| 4 | 1.010: no clear difference |" in text
    assert "<!--" in text and "# commit: abc" in text and "serve_cmd: see the per-label" in text


def test_summary_stats_and_formatting():
    assert summarize.stats([3, 1, 2, None]) == (2, 1, 3) and summarize.stats([None]) == (None, None, None)
    assert summarize.fmt((105.0, 100.0, 110.0)) == "105.0 (100.0-110.0)" and summarize.fmt((None, None, None)) == "n/a"


# ---------------------------------------------------------------- power-sample parser (shapes are guesses)
def test_power_parser_prefers_socket_power_and_reads_units_or_strings():
    amd = [{"gpu": 0, "power": {"power_cap": {"value": 750, "unit": "W"}, "socket_power": {"value": 412, "unit": "W"}}}]
    assert power_sampler.find_watts(amd)[0] == 412.0  # not the 750 W cap that comes first
    assert power_sampler.find_watts({"card0": {"Average Graphics Package Power (W)": "350.5"}})[0] == 350.5
    assert power_sampler.find_watts({"gpu": 0, "temperature": {"value": 50}}) is None


def test_power_sampler_tries_amd_smi_once_then_uses_rocm_smi_for_the_rest_of_the_run(tmp_path):
    # Stubs replay the MI300X VF exactly: amd-smi crashes, rocm-smi answers with the droplet's real JSON.
    real = '{"card0": {"Current Socket Graphics Package Power (W)": "132.0"}}'
    crash = """echo "AttributeError: 'Namespace' object has no attribute 'partition'" >&2; exit 1"""
    for name, body in (("amd-smi", crash), ("rocm-smi", f"echo '{real}'")):
        (tmp_path / name).write_text(f'#!/usr/bin/env bash\necho {name} >> "{tmp_path}/calls"\n{body}\n')
        (tmp_path / name).chmod(0o755)
    (tmp_path / "header.kv").write_text("commit=test\n")
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    sampler = subprocess.Popen([sys.executable, str(TOOLS / "power_sampler.py"), "--out", str(tmp_path / "p.csv"),
                                "--interval", "0.05", "--header-kv", str(tmp_path / "header.kv")], env=env)
    time.sleep(0.8)
    sampler.terminate()
    sampler.wait(timeout=10)
    calls = (tmp_path / "calls").read_text().split()
    lines = (tmp_path / "p.csv").read_text().splitlines()
    rows = [line.split(",") for line in lines if not line.startswith("#") and not line.startswith("epoch_s")]
    assert calls.count("amd-smi") == 1 and calls.count("rocm-smi") == len(rows) + 1 and len(rows) >= 3
    assert all(row[1] == "132.0" for row in rows) and "# power_command: rocm-smi -d 0 --showpower --json" in lines


def test_loadgen_request_body_is_explicit_about_decoding(tmp_path, fake):
    server = fake(first_delay=0.0, gap=0.0)
    run_loadgen(server, tmp_path, ["Explain why the sky is blue."], concurrency=1, requests=1, max_tokens=128)
    print("POST", server.paths[0], json.dumps(server.bodies[0]))
    assert server.paths == ["/v1/completions"]
    assert server.bodies == [{"model": "m", "prompt": "Explain why the sky is blue.", "max_tokens": 128, "temperature": 0,
                              "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}]


REAL_BACKEND_LINE = ("(EngineCore pid=1) INFO 12-08 08:46:28 [rocm.py:651] Found incompatible backend(s) [TURBOQUANT] with "
                     "AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: "
                     "['ROCM_ATTN', 'ROCM_AITER_UNIFIED_ATTN', 'TRITON_ATTN'].")  # from the smoke-test log


@pytest.mark.parametrize("on_line, expected", [
    (REAL_BACKEND_LINE, "selected the SAME attention backend (ROCM_ATTN)"),
    (REAL_BACKEND_LINE.replace("with ROCM_ATTN out", "with ROCM_AITER_UNIFIED_ATTN out"),
     "aiter_on selected ROCM_AITER_UNIFIED_ATTN; aiter_off selected ROCM_ATTN."),
    ("nothing about it here", "could not be determined"),
], ids=["same", "different", "unknown"])
def test_summary_records_the_attention_backend_per_launch(tmp_path, on_line, expected):
    for label, line in (("aiter_on", on_line), ("aiter_off", REAL_BACKEND_LINE)):
        (tmp_path / f"server_{label}.log").write_text("start\n" + line + "\n")
    text = "\n".join(summarize.backend_section(str(tmp_path), ["aiter_off", "aiter_on"]))
    assert "| aiter_off | ROCM_ATTN |" in text and expected in text


def test_loadgen_saves_output_token_ids_when_asked(tmp_path, fake):
    server = fake(first_delay=0.0, gap=0.0)
    code, run = run_loadgen(server, tmp_path, ["p"], concurrency=2, requests=3, max_tokens=5, extra=["--return-token-ids"])
    assert code == 0 and run["return_token_ids"] is True and server.bodies[0]["return_token_ids"] is True
    assert [r["token_ids"] for r in run["requests_detail"]] == [[100, 101, 102, 103, 104]] * 3  # the textless chunk counts


def test_loadgen_missing_token_ids_invalidates_the_run(tmp_path, fake):
    code, run = run_loadgen(fake(ids=False), tmp_path, ["p"], concurrency=1, requests=2, max_tokens=4, extra=["--return-token-ids"])
    assert code == 2 and run["valid"] is False and "0 token IDs for 4" in run["errors"][0]


# ---------------------------------------------------------------- C6: FP8 vs BF16
import c6  # noqa: E402


def test_c6_prediction_reproduces_the_preregistered_numbers(tmp_path):
    sizes = {"model.embed_tokens.weight": 1_089_994_752, "lm_head.weight": 1_089_994_752,
             "model.layers.0.mlp.gate_proj.weight": 13_050_576_896,  # all layers' linear weights, BF16
             "model.layers.0.self_attn.q_proj.bias": 258_048, "model.norm.weight": 408_576}
    header, offset = {}, 0
    for name, n in sizes.items():
        header[name] = {"dtype": "BF16", "shape": [n // 2], "data_offsets": [offset, offset + n]}
        offset += n
    blob = json.dumps(header).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 3584, "num_attention_heads": 28,
                                                      "num_key_value_heads": 4, "num_hidden_layers": 28}))
    result = c6.predict(str(tmp_path))
    assert result["bytes_per_token"] == {"bf16": 14_146_979_840, "fp8_primary": 7_621_691_392, "fp8_lm_head_too": 7_076_694_016}
    assert round(result["predicted_speedup"]["primary"], 3) == 1.856 and round(result["predicted_speedup"]["lm_head_too"], 3) == 1.999
    assert round(result["expected_loaded_weights_GiB"]["fp8_primary"], 1) == 8.1


def test_c6_first_divergence():
    assert c6.first_divergence([1, 2, 3], [1, 2, 3]) is None and c6.first_divergence([1, 2, 3], [9, 2, 3]) == 1
    assert c6.first_divergence([1, 2, 3], [1, 2, 4]) == 3 and c6.first_divergence([1, 2, 3], [1, 2]) == 3


def test_c6_report_speedup_agreement_and_log_checks(tmp_path):
    (tmp_path / "header.kv").write_text("commit=abc\n")
    base = [[7] * 128 for _ in range(64)]
    for arm, tps in (("bf16", 200.0), ("fp8", 300.0)):
        for launch in (1, 2, 3):
            folder = tmp_path / f"c6_{arm}_{launch}"
            folder.mkdir()
            ids = [list(s) for s in base]
            if arm == "fp8":
                ids[5][0] = 8      # prompt 5 differs at position 1
                ids[9][40] = 8     # prompt 9 differs at position 41
            for c in (1, 16):
                (folder / f"run_c{c}_r1.json").write_text(json.dumps({"valid": True, "decode_tps_median": tps + launch,
                    "throughput_tok_s": tps * c, "requests_detail": [{"token_ids": s} for s in ids]}))
            quant = "fp8" if arm == "fp8" else "None"
            (tmp_path / f"server_c6_{arm}_{launch}.log").write_text(
                f"config: quantization={quant}, kv_cache_dtype=auto,\nModel loading took 8.11 GiB\n" + REAL_BACKEND_LINE + "\n")
    text = c6.report(str(tmp_path))
    assert "| decode tok/s per request | 1 | 202.0 (201.0-203.0) | 302.0 (301.0-303.0) | 3, 3 | 1.495x |" in text
    assert "| FP8 launch 1 | 62/64 (96.9%) | 1, 0, 0, 1, 0 |" in text and "p5@1, p9@41" in text
    assert "| BF16 launch 2 (control) | 64/64 (100.0%) | 0, 0, 0, 0, 0 |" in text
    assert "| c6_fp8_1 | fp8 | auto | 8.11 | ROCM_ATTN |" in text and "NOT comparable with session 1" in text
    assert "preserv" not in text.lower()
