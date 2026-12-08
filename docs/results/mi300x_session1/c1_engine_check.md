# C1: engine vs Hugging Face on the MI300X (Qwen2.5-0.5B), extracted from the test output

- torch in the test environment: 2.11.0+gitd0c8b1f
- transformers recorded in the file header: 5.15.0 (the container's system Python: WRONG for these tests)
- transformers installed by pip into the test environment: 5.24.1
- default tests in the same environment: 933 passed, 18 deselected in 26.42s

| dtype | prompt | mode | result of case | first step differing at all | first step outside tolerance | max abs logit diff | token IDs match |
|---|---|---|---|---|---|---|---|
| bf16 | english | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | english | uncached | PASS | None | None | 0.000e+00 | True |
| bf16 | code | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | code | uncached | PASS | None | None | 0.000e+00 | True |
| bf16 | chinese | cached | PASS | None | None | 0.000e+00 | True |
| bf16 | chinese | uncached | PASS | None | None | 0.000e+00 | True |
| fp32 | english | cached | FAIL | 0 | 0 | 3.338e-05 | True |
| fp32 | english | uncached | FAIL | 0 | 0 | 3.910e-05 | True |
| fp32 | code | cached | FAIL | 0 | 0 | 2.861e-05 | True |
| fp32 | code | uncached | FAIL | 0 | 0 | 2.861e-05 | True |
| fp32 | chinese | cached | FAIL | 0 | 0 | 2.480e-05 | True |
| fp32 | chinese | uncached | FAIL | 0 | 0 | 3.147e-05 | True |
