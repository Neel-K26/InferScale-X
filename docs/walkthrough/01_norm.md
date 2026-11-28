# 01: RMSNorm

A walkthrough of `src/engine/norm.py`. Line numbers match the file as written.

`y = weight * x / sqrt(mean(x², last axis) + eps)`

Each vector along the last axis is scaled to a root mean square of about 1, then each element is
multiplied by a learned weight. Unlike LayerNorm, no mean is subtracted.

Shapes: `x (..., D)`, `weight (D,)`, output `(..., D)`. In the model, `x` is `(B, T, hidden)`.

## Setup (lines 1–8)

| Line | Code | What and why |
|---|---|---|
| 1 | docstring | States that this is a correctness-focused reference, with no speed claim. |
| 3 | `import numbers` | `numbers.Real` accepts Python and NumPy real scalars when checking `eps`. |
| 5 | `import torch` | Tensor operations. |
| 7 | `_SUPPORTED_DTYPES` | FP32 and BF16 only. |
| 8 | `_FP32 = torch.finfo(torch.float32)` | FP32 limits, used for the `eps` range. |

## `rms_norm` (lines 11–46)

| Line | Code | What and why |
|---|---|---|
| 11 | signature | `eps` has no default: HF's class and model configs don't all use the same value, so a default could silently be wrong. |
| 12–39 | docstring | The formula, rounding order, overflow behaviour, shapes and errors. |
| 40 | `_validate(...)` | All checks run before any arithmetic. |
| 42 | `x_fp32 = x.to(torch.float32)` | `(..., D)`. Convert **before** squaring, so BF16 input is squared and averaged as FP32. For FP32 input this returns `x` itself, so nothing after it may work in place. |
| 43 | `mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)` | `(..., 1)`. One value per vector. `keepdim=True` lets it broadcast back over `D`. |
| 44 | `inv_rms = torch.rsqrt(mean_square + float(eps))` | `(..., 1)`. `eps` goes **inside** the root, and keeps an all-zero vector from dividing by zero. `float(eps)` turns other real types into a Python float. |
| 45 | `normalized = (x_fp32 * inv_rms).to(x.dtype)` | `(..., D)`. Scale in FP32, then round to the input dtype: the **first** BF16 rounding. |
| 46 | `return weight * normalized` | `(D,)` broadcasts over `(..., D)`. In BF16 this is the **second** rounding. A new tensor is returned. |

**Why round twice?** HF's `LlamaRMSNorm` does it in this order, so BF16 results can match it
exactly. Multiplying in FP32 and rounding once would be more accurate but would not match. Two
roundings bound the relative error by `(1 + 2⁻⁸)² − 1 ≈ 7.83e-3` for normal-range values, plus
the small FP32 error.

**Overflow.** If a row's sum of squares overflows FP32, the mean is Inf, `rsqrt` gives 0, and
finite elements become 0. HF behaves the same way.

## `_validate` (lines 49–78)

| Line | Code | What and why |
|---|---|---|
| 49 | signature | Keeps checks apart from the arithmetic. |
| 50–52 | tensor check | Gives a clear `TypeError` for lists or arrays. |
| 54–55 | `x` dtype | Rejects other dtypes. |
| 56–57 | matching dtypes | No silent casting. HF would instead return FP32 for BF16 input with FP32 weights. |
| 59–60 | scalar `x` | There is no last axis to normalise. |
| 61–62 | `D == 0` | The mean of nothing is undefined. |
| 63–66 | weight shape | Must be exactly `(D,)`. Shapes such as `(1,)` would otherwise broadcast silently. |
| 67–68 | device | Both tensors must be on one device. |
| 70–71 | `eps` type | `bool` is a subclass of `int`, so it is excluded explicitly. A tensor is not accepted. |
| 72–73 | comment | Explains the range rule below. |
| 74–78 | `eps` range | Must be in FP32's normal range. A tiny positive Python float such as `1e-46` becomes 0 in FP32 and turns a zero row into NaN. The chained comparison is also false for NaN. |

## Testing note

One kind of mistake needs care: calling `.mean()` on BF16 squares stayed within the float64
tolerance on the accumulation test's data. Line 42 is what prevents it. Whether the exact HF
comparison would catch that mistake hasn't been checked.
