"""Slow, optional: real Qwen2.5-0.5B weights, our engine against Hugging Face (eager, reference only).

Run:  .venv/bin/python -m pytest tests/test_qwen.py -m slow -v -s -rs
QWEN_DTYPES=bf16 runs only BF16 (default: bf16,fp32). Progress is also written to
results/raw/qwen_run.log and synced line by line, so it survives a crash.
Needs the files from scripts/download_qwen.py; this test never downloads them.
Greedy IDs: identical across ours and HF, cached and uncached, within a dtype.
Last-position logits at every step, like for like (cached with cached, uncached with
uncached): |out - ref| <= atol + rtol * |ref|. fp32: 1e-5, 1e-5. bf16: exact.
Our model and HF's are never in memory together. Each is loaded once, in BF16, then
converted to FP32 (exact, since every BF16 value is an FP32 value).
"""

import gc
import os
import resource
import time
from pathlib import Path

import pytest
import torch

from scripts.download_qwen import local_snapshot
from src.engine.loader import load_model
from src.engine.model import greedy_decode
from tests.test_decoder import TOL
from tests.test_rope import assert_close

pytestmark = pytest.mark.slow

PROMPTS = {"english": "The capital of France is",
           "code": "def fibonacci(n):\n    ",
           "chinese": "机器学习是"}
NEW_TOKENS = 32
THREADS = 2  # leaves cores free so the machine stays usable
MIN_AVAILABLE_GB = {torch.bfloat16: 2.5, torch.float32: 4.0}
MODES = {"cached": True, "uncached": False}
ABORT_BELOW_GB = 1.5  # checked before every decoding step
DTYPE_NAMES = {torch.bfloat16: "bf16", torch.float32: "fp32"}
LOG_PATH = Path(__file__).resolve().parents[1] / "results" / "raw" / "qwen_run.log"


def log(message):
    """Print, and append to a file on disk that is synced before we continue."""
    line = f"{time.strftime('%H:%M:%S')} available={available_gb():.1f}GB {message}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_memory():
    if (free := available_gb()) < ABORT_BELOW_GB:
        log(f"ABORT: below {ABORT_BELOW_GB} GB available")
        pytest.exit(f"stopped: only {free:.1f} GB of memory available", returncode=3)


def available_gb():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1024**2


def run_phase(name, load, decode, prompts):
    """Load once, then decode every prompt in each dtype that fits in memory.

    Returns {dtype: {(prompt, mode): (ids, logits)}}, or a skip reason instead of the dict.
    """
    results, model = {}, None
    wanted = os.environ.get("QWEN_DTYPES", "bf16,fp32").split(",")
    for dtype, needed in MIN_AVAILABLE_GB.items():  # BF16 first, then FP32
        label = f"{name} {DTYPE_NAMES[dtype]}"
        if DTYPE_NAMES[dtype] not in wanted:
            results[dtype] = f"{label}: not requested in QWEN_DTYPES"
            continue
        if (free := available_gb()) < needed:
            results[dtype] = f"{label}: needs {needed} GB available, found {free:.1f} GB"
            log(f"SKIP {results[dtype]}")
            continue
        if model is None:
            log(f"{label}: loading weights")
            model = load()
        if next(model.parameters()).dtype != dtype:
            # Cast only when needed. Module.to(bf16) would also round HF's inv_freq
            # buffer, which from_pretrained keeps in FP32.
            log(f"{label}: converting to {DTYPE_NAMES[dtype]}")
            model.to(dtype)
        results[dtype] = {}
        for key, ids in prompts.items():
            for mode, use_cache in MODES.items():
                log(f"{label}: start {key} {mode}")
                results[dtype][key, mode] = decode(model, ids, use_cache)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        log(f"{label}: done; process peak RSS so far {peak:.2f} GB")
    del model
    gc.collect()
    return results


def decode_ours(model, ids, use_cache):
    steps = []

    def keep_last_logits(module, args, out):
        steps.append(out[:, -1].clone())
        check_memory()

    hook = model.register_forward_hook(keep_last_logits)
    try:
        tokens = greedy_decode(model, ids, NEW_TOKENS, use_cache=use_cache)
    finally:
        hook.remove()
    return tokens, torch.stack(steps)


@torch.no_grad()
def decode_hf(model, ids, use_cache):
    """Greedy loop over HF's forward. It computes logits for all positions, as ours does."""
    from transformers import DynamicCache

    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    cache = DynamicCache(config=model.config) if use_cache else None
    tokens = step_input = ids
    steps = []
    for _ in range(NEW_TOKENS):
        check_memory()
        logits = model(step_input, cache=cache, use_cache=use_cache).logits[:, -1]
        steps.append(logits.clone())
        next_token = logits.argmax(-1, keepdim=True)
        tokens = torch.cat((tokens, next_token), dim=1)
        step_input = next_token if use_cache else tokens
    return tokens, torch.stack(steps)


@pytest.fixture(scope="module")
def runs():
    path = local_snapshot()
    if path is None:
        pytest.skip("weights not downloaded: run python -m scripts.download_qwen")
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = {k: tokenizer(text, return_tensors="pt").input_ids for k, text in PROMPTS.items()}
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        ours = run_phase("ours", lambda: load_model(path), decode_ours, prompts)
        reference = run_phase("hf", lambda: Qwen2ForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
            low_cpu_mem_usage=True,  # ignored by transformers 5, which always loads this way
        ).eval(), decode_hf, prompts)
    finally:
        torch.set_num_threads(previous_threads)
    return tokenizer, ours, reference


@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("dtype", MIN_AVAILABLE_GB, ids=["bf16", "fp32"])
def test_greedy_ids_and_logits_match_hf(runs, dtype, prompt):
    tokenizer, ours, reference = runs
    for result in (ours[dtype], reference[dtype]):
        if isinstance(result, str):
            pytest.skip(result)
    expected = reference[dtype][prompt, "uncached"][0]
    new_ids = expected[0, -NEW_TOKENS:]
    print(f"\n{dtype} {PROMPTS[prompt]!r} -> {tokenizer.decode(new_ids)!r}")
    for mode in MODES:
        (ids, logits), (ref_ids, ref_logits) = ours[dtype][prompt, mode], reference[dtype][prompt, mode]
        assert ids.shape[1] == expected.shape[1]
        assert torch.equal(ids, expected), f"our {mode} IDs differ from HF uncached"
        assert torch.equal(ref_ids, expected), f"HF {mode} IDs differ from HF uncached"
        assert_close(logits, ref_logits, TOL[dtype])
