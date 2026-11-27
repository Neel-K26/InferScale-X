"""Root mean square layer normalization (correctness-focused PyTorch reference)."""

import numbers

import torch

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)
_FP32 = torch.finfo(torch.float32)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply RMSNorm over the last dimension of ``x``.

        y = weight * x / sqrt(mean(x**2, dim=-1) + eps)

    The RMS and the normalization are computed in FP32. The normalized values
    are rounded to ``x.dtype`` *before* the multiplication by ``weight``, so
    BF16 results are rounded twice. This is the order used by Hugging
    Face's ``LlamaRMSNorm``.

    If the sum of squares of a row overflows FP32, its finite elements
    normally come out as zero. NaN and Inf inputs are not checked.

    Args:
        x: Tensor of shape ``(..., D)`` with ``D > 0``; FP32 or BF16.
        weight: Tensor of shape ``(D,)`` with the dtype and device of ``x``.
        eps: Added to the mean square, inside the square root. Must be within
            the positive normal range of FP32.

    Returns:
        A tensor with the shape, dtype and device of ``x``. The inputs are not
        modified.

    Raises:
        TypeError: An argument has the wrong type, the dtype of ``x`` is
            unsupported, or the two dtypes differ.
        ValueError: A shape is invalid, the devices differ, or ``eps`` is out
            of range.
    """
    _validate(x, weight, eps)

    x_fp32 = x.to(torch.float32)  # may be x itself, so no in-place ops
    mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_square + float(eps))
    normalized = (x_fp32 * inv_rms).to(x.dtype)
    return weight * normalized


def _validate(x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    for name, value in (("x", x), ("weight", weight)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")

    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"x must be FP32 or BF16, got {x.dtype}")
    if weight.dtype != x.dtype:
        raise TypeError(f"weight dtype {weight.dtype} does not match x dtype {x.dtype}")

    if x.ndim == 0:
        raise ValueError("x must have at least one dimension")
    if x.shape[-1] == 0:
        raise ValueError("the last dimension of x must not be zero")
    if weight.shape != (x.shape[-1],):
        raise ValueError(
            f"weight must have shape ({x.shape[-1]},), got {tuple(weight.shape)}"
        )
    if weight.device != x.device:
        raise ValueError(f"weight is on {weight.device} but x is on {x.device}")

    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        raise TypeError(f"eps must be a real number, got {type(eps).__name__}")
    # Also rejects NaN, Inf, zero and negatives. A smaller positive value can
    # become 0 in FP32 (NaN for a zero row); a larger one becomes Inf.
    if not _FP32.tiny <= eps <= _FP32.max:
        raise ValueError(
            f"eps must be positive and within FP32's normal range "
            f"[{_FP32.tiny}, {_FP32.max}], got {eps}"
        )
