"""Hand-written source of the RMSNorm lesson. Edit this, then run  python -m scripts.guide.build.

Numbers computed by the engine appear only as {placeholders}, which the build fills in. Every item is tagged:
"computed" (our code, run by the build), "measured" (a committed result file) or "background" (general
knowledge). Code-panel highlights are given as text that must occur on exactly one line of the function.
"""

# Chosen for the lesson, not taken from a model. Stored as BF16 by the build.
EXAMPLE = {
    "x": [0.5, -1.25, 2.0, 0.75, -0.25, 1.5, -3.0, 1.0],
    "weight": [1.1, 0.7, -1.3, 0.9, 1.7, -0.6, 1.2, 0.8],
    "eps": 1e-6,
}

VLLM = "https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/"

LESSON = {
    "id": "rmsnorm",
    "title": "RMSNorm",
    "module": "src/engine/norm.py",
    "function": "rms_norm",
    "walkthrough": "walkthrough/01_norm.md",
    "figure": "visuals/01_norm.png",
    "figure_alt": "x, the normalized values and the output; and the error of rounding twice or once",
    "legend": "▸ marks what the step adds; ≠ marks a value that rounding changed or that differs from `y`.",
    "problem": [
        ("background", "The size of the numbers flowing through a deep stack of layers can drift. Before attention "
                       "and before the MLP, each token's vector is rescaled to a predictable size."),
        ("background", "RMSNorm does this with one statistic per vector, its root mean square, followed by one "
                       "learned multiplier per feature."),
    ],
    "formula": "y = weight * x / sqrt(mean(x², last axis) + eps)",
    "concept": [
        ("background", "Shapes: `x` is `(..., D)`, `weight` is `(D,)`, and `y` has the shape of `x`. In the model "
                       "`x` is `(B, T, hidden)`, so every token is normalised on its own."),
        ("background", "Unlike LayerNorm, no mean is subtracted: the vector is only divided by its root mean square."),
        ("computed", "The arithmetic that matters is the number format. This engine works in FP32, rounds to the "
                       "input's dtype, then multiplies by the weight, because Hugging Face's layer does it in that order."),
    ],
    "steps": [
        {"title": "One vector and its weight", "rows": ["x", "weight"],
         "highlight": ["def rms_norm(", "_validate(x, weight, eps)"],
         "text": "One token's vector `x` has {D} features stored in BF16, and `weight` holds one learned number per "
                 "feature. The inputs are validated before any arithmetic.",
         "notice": "These values were chosen for the lesson. They are not from a model."},
        {"title": "Square, in FP32", "rows": ["square"],
         "highlight": ["x_fp32 = x.to(torch.float32)", "mean_square = x_fp32.pow(2)"],
         "text": "`x` is converted to FP32 first, and then each element is squared.",
         "notice": "Converting before squaring keeps the squares and their sum out of BF16."},
        {"title": "Mean of the squares", "rows": ["mean_square"],
         "highlight": ["mean_square = x_fp32.pow(2)"],
         "text": "The squares are averaged over the last axis, giving one number for the whole vector: {mean_square}.",
         "notice": "No mean is subtracted from `x` first. That is the difference from LayerNorm."},
        {"title": "Add eps, take the reciprocal root", "rows": ["inv_rms"],
         "highlight": ["inv_rms = torch.rsqrt"],
         "text": "`eps` ({eps}) is added to the mean square inside the root, and `rsqrt` turns the sum into the "
                 "scale factor {inv_rms}.",
         "notice": "Here `eps` is far smaller than the mean square. It matters for an all-zero vector, which would "
                   "otherwise divide by zero."},
        {"title": "Scale, then round to BF16", "rows": ["scaled", "normalized"],
         "highlight": ["normalized = (x_fp32 * inv_rms)"],
         "text": "Every element is multiplied by the same scale in FP32, then rounded to BF16. The rounding changes "
                 "{n_first_rounding} of the {D} values.",
         "notice": "This is the first of two roundings."},
        {"title": "Multiply by the weight", "rows": ["y"],
         "highlight": ["return weight * normalized"],
         "text": "The rounded values are multiplied by `weight` in BF16, and that result is returned.",
         "notice": "This is the second rounding."},
        {"title": "Check it against references", "rows": ["hf", "float64", "once"],
         "highlight": ["normalized = (x_fp32 * inv_rms)", "return weight * normalized"],
         "text": "Hugging Face's `LlamaRMSNorm` gives the same {D} values bit for bit. A changed copy of the code that "
                 "rounds only once differs in {n_once_differs} of them.",
         "notice": "Where they differ, rounding once lands closer to float64 in {n_once_closer} of {n_once_differs}. "
                   "Matching the reference and being closest to the exact answer are different goals; this engine chooses "
                   "matching."},
    ],
    "break_it": {
        "intro": "Round only once, and see which test notices.",
        "old": ["    normalized = (x_fp32 * inv_rms).to(x.dtype)", "    return weight * normalized"],
        "new": ["    normalized = x_fp32 * inv_rms", "    return (weight.to(torch.float32) * normalized).to(x.dtype)"],
        "command": 'python -m pytest tests/test_norm.py -k "bf16 and (matches_hf or matches_float64)"',
        "expect": "`test_matches_hf` fails for BF16, which demands bit-exact agreement. `test_matches_float64` still "
                  "passes: its BF16 tolerance allows for two roundings, so it cannot tell the two orders apart.",
        "undo": "Undo your edit afterwards (`git restore src/engine/norm.py`, if you have no other changes in that file).",
    },
    "questions": [
        ("Why is `eps` inside the square root?",
         "It is added to the mean square, so an all-zero vector gives a large finite scale times zero instead of a "
         "division by zero. Putting it outside the root gives different values, and "
         "`test_eps_is_added_inside_the_square_root` checks that the two can be told apart."),
        ("Why convert BF16 input to FP32 before squaring?",
         "BF16 keeps only a few significant digits, so small squares can vanish when added to a large running sum. "
         "The squares and the mean are therefore computed in FP32."),
        ("Why round twice when rounding once is more accurate?",
         "Because the reference does. Rounding to BF16 before the weight multiplication is Hugging Face's order, and "
         "following it lets the test require exact equality, which catches far more than a tolerance would."),
        ("How does RMSNorm differ from LayerNorm?",
         "LayerNorm subtracts the mean and divides by the standard deviation. RMSNorm only divides by the root mean "
         "square, so there is no mean to compute or subtract."),
    ],
    "elsewhere": [
        ("background", "vLLM has its own `RMSNorm` layer with the same formula. It dispatches to an `rms_norm` "
                       "operation, or to `fused_add_rms_norm` when a residual has to be added at the same time.",
         [("vLLM v0.27.1: layers/layernorm.py", VLLM + "model_executor/layers/layernorm.py#L37-L94")]),
        ("background", "vLLM's Qwen2 model uses it before attention and before the MLP in every layer, and once more "
                       "after the last layer.",
         [("models/qwen2.py, in the layer", VLLM + "model_executor/models/qwen2.py#L284-L307"),
          ("models/qwen2.py, final norm", VLLM + "model_executor/models/qwen2.py#L390")]),
        ("background", "On AMD GPUs (ROCm), vLLM puts AITER's RMSNorm kernel first when CUDA graph capture is enabled "
                       "and its two environment switches, `VLLM_ROCM_USE_AITER` and `VLLM_ROCM_USE_AITER_RMSNORM`, are on.",
         [("platforms/rocm.py", VLLM + "platforms/rocm.py#L1048-L1075")]),
        ("measured", "On our single virtualised MI300X, the AITER-on launches printed `aiter` first for `rms_norm` and "
                     "`fused_add_rms_norm`; the off and baseline launches printed `native` only.",
         [("log extract", "results/mi300x_session1/aiter_rmsnorm_log_lines.md")]),
        ("measured", "Comparing the whole server with AITER on and off showed no clear difference. That says nothing "
                     "about the speed of the RMSNorm kernel by itself, which was not measured.",
         [("results, C3", "mi300x_results.md")]),
    ],
}
