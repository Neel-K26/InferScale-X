# Engine vs Hugging Face on Qwen2.5-0.5B: earlier cloud runs, extracted from their logs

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
