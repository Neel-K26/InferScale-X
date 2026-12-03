"""Slow, optional: the dense-cache Qwen2.5-0.5B comparison of tests/test_qwen.py, on CUDA.

Run in the GPU venv:  .venv-gpu/bin/python -m pytest tests/test_qwen_cuda.py -m slow -v -s -rs
Skipped without CUDA. Same prompts, 32 greedy tokens and tolerances as tests/test_qwen.py
(fp32: atol = rtol = 1e-5; bf16: exact). Ours and HF both run on cuda in the same
environment; nothing is compared with CPU results. TF32 must be off. Every case prints,
and a failure reports: the first step whose logits differ at all, the first step outside
tolerance, the max |logit difference|, and whether the token IDs still match.
"""

import pytest
import torch

from scripts.download_qwen import local_snapshot
from src.engine.loader import load_model
from tests import test_qwen as base
from tests.test_decoder import TOL
from tests.test_rope import assert_close

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")]
base.LOG_PATH = base.LOG_PATH.with_name("qwen_cuda_run.log")  # keep the CPU log intact
DEVICE = torch.device("cuda")


def checked(decode):
    """Wrap a decode function: parameters, buffers and inputs must all be on cuda."""
    def run(model, ids, use_cache):
        assert ids.device.type == "cuda", "input IDs are not on cuda"
        for name, t in [*model.named_parameters(), *model.named_buffers()]:
            assert t.device.type == "cuda", f"{name} is on {t.device}"
        return decode(model, ids, use_cache)
    return run


def peak_gb_and_reset(label):
    base.log(f"{label}: torch.cuda.max_memory_allocated = "
             f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@pytest.fixture(scope="module")
def runs():
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 matmul must be off"
    path = local_snapshot()
    if path is None:
        pytest.skip("weights not downloaded: run python -m scripts.download_qwen")
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = {k: tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
               for k, text in base.PROMPTS.items()}
    torch.cuda.reset_peak_memory_stats()
    ours = base.run_phase("ours cuda", lambda: load_model(path).to(DEVICE),
                          checked(base.decode_ours), prompts)
    peak_gb_and_reset("ours cuda")
    reference = base.run_phase("hf cuda", lambda: Qwen2ForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(DEVICE).eval(), checked(base.decode_hf), prompts)
    peak_gb_and_reset("hf cuda")
    return tokenizer, ours, reference


def describe(ids, logits, ref_ids, ref_logits, tol):
    atol, rtol = tol
    diff = (logits.double() - ref_logits.double()).abs().flatten(1)  # (steps, vocab)
    allowed = (atol + rtol * ref_logits.double().abs()).flatten(1)
    differs = (diff > 0).any(1).nonzero().flatten().tolist()
    outside = (diff > allowed).any(1).nonzero().flatten().tolist()
    return (f"first step differing at all: {differs[0] if differs else None}; "
            f"first step outside tolerance: {outside[0] if outside else None}; "
            f"max |logit diff| {diff.max().item():.3e}; "
            f"token IDs match: {torch.equal(ids, ref_ids)}")


@pytest.mark.parametrize("prompt", base.PROMPTS)
@pytest.mark.parametrize("dtype", base.MIN_AVAILABLE_GB, ids=["bf16", "fp32"])
def test_cuda_greedy_ids_and_logits_match_hf(runs, dtype, prompt):
    tokenizer, ours, reference = runs
    for result in (ours[dtype], reference[dtype]):
        if isinstance(result, str):
            pytest.skip(result)
    expected = reference[dtype][prompt, "uncached"][0]
    print(f"\n{dtype} {base.PROMPTS[prompt]!r} -> "
          f"{tokenizer.decode(expected[0, -base.NEW_TOKENS:])!r}")
    failures = []
    for mode in base.MODES:
        (ids, logits), (ref_ids, ref_logits) = ours[dtype][prompt, mode], reference[dtype][prompt, mode]
        summary = describe(ids, logits, ref_ids, ref_logits, TOL[dtype])
        print(f"  {mode}: {summary}")
        try:
            assert torch.equal(ids, expected), "our IDs differ from HF uncached"
            assert torch.equal(ref_ids, expected), "HF IDs differ from HF uncached"
            assert_close(logits, ref_logits, TOL[dtype])
        except AssertionError as error:
            failures.append(f"{mode}: {error} | {summary}")
    assert not failures, "\n".join(failures)
