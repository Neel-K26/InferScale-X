# Engine vs Hugging Face on Qwen2.5-0.5B: earlier cloud runs, extracted from their logs

3 prompts, 32 greedy new tokens each (NEW_TOKENS in tests/test_qwen.py, which the other two files reuse).
Criteria (from the test files): BF16 logits exact; FP32 atol = rtol = 1e-5; greedy token IDs identical.

| run | test file | dtype | english | code | chinese | whole run (all 6 cases) |
|---|---|---|---|---|---|---|
| CPU, dense cache | tests/test_qwen.py | bf16 | PASS | PASS | PASS | 6 passed in 367.05s (0:06:07) |
| CPU, dense cache | tests/test_qwen.py | fp32 | PASS | PASS | PASS | 6 passed in 367.05s (0:06:07) |
| CPU, paged cache | tests/test_qwen_paged.py | bf16 | PASS | PASS | PASS | 6 passed in 89.64s (0:01:29) |
| CPU, paged cache | tests/test_qwen_paged.py | fp32 | PASS | PASS | PASS | 6 passed in 89.64s (0:01:29) |
| NVIDIA L4, dense cache | tests/test_qwen_cuda.py | bf16 | PASS | PASS | PASS | 3 failed, 3 passed in 33.95s |
| NVIDIA L4, dense cache | tests/test_qwen_cuda.py | fp32 | FAIL | FAIL | FAIL | 3 failed, 3 passed in 33.95s |

Environments as recorded:
- CPU, paged: Python 3.12.3, torch 2.15.0+cpu, transformers 5.24.1
- CPU, dense: Python 3.12.3 (pytest's platform line); torch and transformers versions are not recorded in that log
- NVIDIA L4: torch 2.14.1+cu130, transformers 5.24.1, Python 3.12.3, GPU and driver NVIDIA L4, 580.126.20, 23034 MiB

## NVIDIA L4, per case and mode (from the run's output)

| dtype | prompt | mode | result of case | first step differing at all | first step outside tolerance | max abs logit diff | token IDs match |
|---|---|---|---|---|---|---|---|
| bf16 | english | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | english | uncached | PASS | None | None | 0.000e+00 | True |
| bf16 | code | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | code | uncached | PASS | None | None | 0.000e+00 | True |
| bf16 | chinese | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | chinese | uncached | PASS | None | None | 0.000e+00 | True |
| fp32 | english | cached | FAIL | 0 | 8 | 2.003e-05 | True |
| fp32 | english | uncached | FAIL | 0 | 7 | 3.719e-05 | True |
| fp32 | code | cached | FAIL | 0 | 9 | 1.478e-05 | True |
| fp32 | code | uncached | FAIL | 0 | 4 | 3.052e-05 | True |
| fp32 | chinese | cached | FAIL | 0 | 15 | 1.574e-05 | True |
| fp32 | chinese | uncached | FAIL | 0 | 12 | 2.670e-05 | True |
