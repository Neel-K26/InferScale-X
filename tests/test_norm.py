"""Tests for src/engine/norm.py: rms_norm(x, weight, eps).

References:
  * float64: NumPy, starting from the stored fp32/bf16 values, so only
    computation and output rounding count as error.
  * Hugging Face LlamaRMSNorm (the layer only).

Tolerances are elementwise, |out - ref| <= rtol * |ref|, with atol = 0.
Where ref == 0 the output must be exactly zero.

  dtype   vs float64   vs HF
  fp32    1e-6         5e-7
  bf16    7.85e-3      0 (bit-exact)

The bf16 float64 limit comes from the two bf16 roundings of HF's order,
(1 + 2^-8)^2 - 1 ~= 7.83e-3, plus a small fp32 allowance. The fp32 limit is
about 4x the worst error measured for HF's layer on an x86 CPU; it is not a
proven bound. If a test fails, find the cause before loosening a limit.
"""

import numpy as np
import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from src.engine.norm import rms_norm

DTYPES = [torch.float32, torch.bfloat16]
F64_RTOL = {torch.float32: 1e-6, torch.bfloat16: 7.85e-3}
HF_RTOL = {torch.float32: 5e-7, torch.bfloat16: 0.0}

DIMS = [1, 7, 64, 576, 4096, 8192]
LEADING_SHAPES = [(), (3,), (2, 5)]  # (D,), (B, D), (B, T, D)
SCALES = [1e-2, 1.0, 1e2]
EPSILONS = [1e-5, 1e-6]


# ---------------------------------------------------------------- helpers


def to_f64(t):
    """Exact conversion of an fp32/bf16 tensor to a float64 NumPy array."""
    return t.detach().to(torch.float64).numpy()


def float64_reference(x, weight, eps):
    x64, w64 = to_f64(x), to_f64(weight)
    mean_square = np.mean(x64 * x64, axis=-1, keepdims=True)
    return w64 * x64 / np.sqrt(mean_square + eps)


def hf_reference(x, weight, eps):
    layer = LlamaRMSNorm(weight.shape[0], eps=eps)
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    with torch.no_grad():
        return layer(x.clone())


def assert_rel_close(out, ref, rtol):
    """Elementwise relative check. `ref` is a float64 NumPy array."""
    assert out.shape == ref.shape
    assert np.isfinite(ref).all(), "bad test data: non-finite reference"
    nonzero = np.abs(ref[ref != 0])
    # Relative error means nothing for subnormal outputs.
    assert (nonzero >= np.finfo(np.float32).tiny).all(), "bad test data: subnormal reference"

    out64 = to_f64(out)
    assert np.isfinite(out64).all(), "output has NaN or Inf"
    err = np.abs(out64 - ref)
    bad = err > rtol * np.abs(ref)  # where ref == 0 this requires err == 0
    if bad.any():
        rel = np.divide(err, np.abs(ref), out=np.full_like(err, np.inf), where=ref != 0)
        worst = np.unravel_index(np.argmax(np.where(bad, rel, -1.0)), rel.shape)
        pytest.fail(
            f"{bad.sum()}/{bad.size} elements exceed rtol={rtol:g}; "
            f"worst at {tuple(map(int, worst))}: out={out64[worst]!r}, "
            f"ref={ref[worst]!r}, rel={rel[worst]:.3e}"
        )


def check_against_float64(x, weight, eps):
    out = rms_norm(x, weight, eps)
    assert out.dtype == x.dtype
    assert_rel_close(out, float64_reference(x, weight, eps), F64_RTOL[x.dtype])
    return out


def make_weight(dim, dtype, generator):
    """Non-unit weights, magnitude in [0.5, 2), alternating sign."""
    magnitude = 0.5 + 1.5 * torch.rand(dim, generator=generator)
    sign = torch.ones(dim)
    sign[0::2] = -1.0
    return (magnitude * sign).to(dtype)


def make_inputs(shape, dtype, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(shape, generator=g) * scale).to(dtype)
    return x, make_weight(shape[-1], dtype, g)


# ---------------------------------------------------------- value matrix


def matrix(test):
    for mark in (
        pytest.mark.parametrize("eps", EPSILONS),
        pytest.mark.parametrize("scale", SCALES),
        pytest.mark.parametrize("leading", LEADING_SHAPES, ids=["1d", "2d", "3d"]),
        pytest.mark.parametrize("dim", DIMS),
        pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"]),
    ):
        test = mark(test)
    return test


@matrix
def test_matches_float64(dtype, dim, leading, scale, eps):
    x, w = make_inputs((*leading, dim), dtype, scale, seed=dim)
    check_against_float64(x, w, eps)


@matrix
def test_matches_hf(dtype, dim, leading, scale, eps):
    x, w = make_inputs((*leading, dim), dtype, scale, seed=dim)
    expected = hf_reference(x, w, eps)
    out = rms_norm(x, w, eps)
    assert out.dtype == expected.dtype == dtype
    assert_rel_close(out, to_f64(expected), HF_RTOL[dtype])


# ------------------------------------------------------------ adversarial


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_eps_is_added_inside_the_square_root(dtype):
    eps = 1e-2
    x, w = make_inputs((4, 64), dtype, scale=eps**0.5, seed=1)

    # Guard: this data must tell the correct formula apart from the wrong ones.
    x64, w64 = to_f64(x), to_f64(w)
    ms = np.mean(x64 * x64, axis=-1, keepdims=True)
    ref = float64_reference(x, w, eps)
    for wrong in (w64 * x64 / (np.sqrt(ms) + eps), w64 * x64 / np.sqrt(ms)):
        assert np.max(np.abs(wrong - ref) / np.abs(ref)) > 5 * F64_RTOL[dtype]

    check_against_float64(x, w, eps)


@pytest.mark.parametrize("position", [0, -1], ids=["large_first", "large_last"])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_one_large_value_among_many_small(dtype, position):
    # With a bf16 running sum, 1.0 is lost once the total reaches 256**2
    # (large_first), and the sum of ones stalls at 256 (large_last).
    x = torch.ones(2, 8192, dtype=dtype)
    x[:, position] = 256.0
    w = make_weight(8192, dtype, torch.Generator().manual_seed(2))
    check_against_float64(x, w, 1e-5)


@pytest.mark.parametrize("magnitude", [1e18, 1e-18])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_extreme_magnitudes_in_supported_range(dtype, magnitude):
    # Short rows, so the fp32 sum of squares stays finite at 1e18.
    x, w = make_inputs((4, 8), torch.float32, seed=3)
    x = (x.sign() * (1.0 + x.abs().clamp(max=1.0)) * magnitude).to(dtype)
    check_against_float64(x, w.to(dtype), 1e-5)


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_zero_row_gives_zeros_and_leaves_others_correct(dtype):
    x, w = make_inputs((3, 64), dtype, seed=4)
    x[1] = 0.0
    out = check_against_float64(x, w, 1e-5)
    assert torch.equal(out[1], torch.zeros(64, dtype=dtype))


@pytest.mark.parametrize("fill", [1e3, float("nan"), float("inf")], ids=["finite", "nan", "inf"])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_rows_are_independent(dtype, fill):
    x, w = make_inputs((2, 5, 64), dtype, seed=5)
    before = rms_norm(x, w, 1e-5)

    changed = x.clone()
    changed[1, 2, 7] = fill
    after = rms_norm(changed, w, 1e-5)

    others = torch.ones(2, 5, dtype=torch.bool)
    others[1, 2] = False
    assert torch.equal(after[others], before[others])
    assert not torch.equal(after[1, 2], before[1, 2])


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_nan_poisons_its_whole_row(dtype):
    x, w = make_inputs((3, 64), dtype, seed=6)
    x[1, 7] = float("nan")
    out = rms_norm(x, w, 1e-5)
    assert torch.isnan(out[1]).all()
    assert_rel_close(out[[0, 2]], float64_reference(x[[0, 2]], w, 1e-5), F64_RTOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_inf_in_a_row(dtype):
    # mean square = inf, so the scale is 0: finite * 0 = 0 and inf * 0 = NaN.
    x, w = make_inputs((3, 64), dtype, seed=7)
    x[1, 7] = float("inf")
    out = rms_norm(x, w, 1e-5)
    assert torch.isnan(out[1, 7])
    assert (out[1, torch.arange(64) != 7] == 0).all()
    assert_rel_close(out[[0, 2]], float64_reference(x[[0, 2]], w, 1e-5), F64_RTOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_square_overflow_zeroes_the_row(dtype):
    # Documented limitation, shared with HF: 1e20**2 overflows fp32.
    x, w = make_inputs((3, 64), dtype, seed=8)
    x[1, 7] = 1e20
    assert torch.isfinite(x).all()
    out = rms_norm(x, w, 1e-5)
    assert torch.equal(out[1], torch.zeros(64, dtype=dtype))
    assert_rel_close(out[[0, 2]], float64_reference(x[[0, 2]], w, 1e-5), F64_RTOL[dtype])


@pytest.mark.parametrize("layout", ["transposed", "strided_last_dim", "strided_weight"])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_non_contiguous_inputs(dtype, layout):
    if layout == "transposed":
        base, w = make_inputs((64, 5), dtype, seed=9)
        x = base.t()
        w = make_weight(64, dtype, torch.Generator().manual_seed(9))
        assert not x.is_contiguous()
    elif layout == "strided_last_dim":
        base, w = make_inputs((5, 128), dtype, seed=9)
        x, w = base[:, ::2], w[:64].clone()
        assert not x.is_contiguous()
    else:
        x, base_w = make_inputs((5, 64), dtype, seed=9)
        w = torch.stack([base_w, -base_w], dim=1)[:, 0]
        assert not w.is_contiguous()

    out = check_against_float64(x, w, 1e-5)
    contiguous = rms_norm(x.contiguous(), w.contiguous(), 1e-5)
    assert_rel_close(out, to_f64(contiguous), F64_RTOL[dtype])


# --------------------------------------------------------------- contract


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_inputs_are_not_modified(dtype):
    # fp32 matters most: x.to(float32) returns x itself.
    x, w = make_inputs((2, 5, 64), dtype, seed=10)
    x_before, w_before = x.clone(), w.clone()
    out = rms_norm(x, w, 1e-5)
    assert torch.equal(x, x_before)
    assert torch.equal(w, w_before)
    assert out.shape == x.shape
    assert out.dtype == dtype


@pytest.mark.parametrize("shape", [(0, 64), (2, 0, 64)])
@pytest.mark.parametrize("dtype", DTYPES, ids=["fp32", "bf16"])
def test_empty_leading_dimension(dtype, shape):
    x = torch.empty(shape, dtype=dtype)
    out = rms_norm(x, torch.ones(64, dtype=dtype), 1e-5)
    assert out.shape == x.shape
    assert out.dtype == dtype


def test_signature_names_and_eps_has_no_default():
    x, w = make_inputs((2, 8), torch.float32)
    rms_norm(x=x, weight=w, eps=1e-5)
    with pytest.raises(TypeError):
        rms_norm(x, w)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int32], ids=str)
def test_rejects_unsupported_dtype(dtype):
    # Matching weight dtype, so the unsupported dtype is the only fault.
    x = torch.ones(2, 8, dtype=dtype)
    with pytest.raises(TypeError):
        rms_norm(x, torch.ones(8, dtype=dtype), 1e-5)


@pytest.mark.parametrize(
    "x_dtype, w_dtype",
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float64),
        (torch.bfloat16, torch.float16),
    ],
    ids=str,
)
def test_rejects_mismatched_dtypes(x_dtype, w_dtype):
    with pytest.raises(TypeError):
        rms_norm(torch.ones(2, 8, dtype=x_dtype), torch.ones(8, dtype=w_dtype), 1e-5)


# (1,), () and (1, 8) would broadcast silently without validation.
@pytest.mark.parametrize("w_shape", [(7,), (9,), (1,), (), (1, 8), (2, 8)], ids=str)
def test_rejects_wrong_weight_shape(w_shape):
    with pytest.raises(ValueError):
        rms_norm(torch.ones(2, 8), torch.ones(w_shape), 1e-5)


@pytest.mark.parametrize("w_shape", [(), (1,)], ids=str)
def test_rejects_scalar_x(w_shape):
    with pytest.raises(ValueError):
        rms_norm(torch.tensor(1.0), torch.ones(w_shape), 1e-5)


@pytest.mark.parametrize("x_shape", [(0,), (2, 0)], ids=str)
def test_rejects_zero_size_last_dim(x_shape):
    with pytest.raises(ValueError):
        rms_norm(torch.empty(x_shape), torch.empty(0), 1e-5)


@pytest.mark.parametrize("eps", [0.0, -1e-5])
def test_rejects_non_positive_eps(eps):
    with pytest.raises(ValueError):
        rms_norm(torch.ones(2, 8), torch.ones(8), eps)
