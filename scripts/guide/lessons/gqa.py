"""Hand-written source of the GQA attention lesson. Edit this, then run  python -m scripts.guide.build.

Numbers computed by the engine appear only as {placeholders}, which the build fills in. Every item is tagged:
"computed" (our code, run by the build), "measured" (a committed result file) or "background" (general
knowledge). Code-panel highlights are given as text that must occur on exactly one line of the code shown.
"""

# Chosen for the lesson, not taken from a model. FP32, so that the numbers can be read. Values are
# ((index * a + b) mod 9 - 4) / 4 over the flattened tensor: no random numbers, the same on every machine.
EXAMPLE = {
    "heads": 4, "kv_heads": 2, "head_dim": 4, "past": 2, "new": 2, "theta": 1e4,
    "pattern": {"q": (5, 1), "k": (3, 2), "v": (7, 4)},
    "cache": {"batch": 8, "tokens": 1024},  # for the cache-size step; the model is the one in tests/test_loader.py
    "shown": {"head_a": 0, "head_b": 1, "token_first": 0, "token_second": 1},  # which rows the diagram shows
}

VLLM = "https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/"

LESSON = {
    "id": "gqa",
    "title": "GQA attention",
    "module": "src/engine/attention.py",
    "function": "causal_gqa_attention",
    "walkthrough": "walkthrough/02_attention.md",
    "figure": "visuals/02_attention.png",
    "figure_alt": "RoPE rotating two pairs of a head vector, and the causal mask with a cache offset",
    "legend": "▸ marks what the step adds; ≠ marks a value that differs from the correct output row.",
    "column_label": "column",
    "problem": [
        ("background", "Each new token has to look back at the tokens before it. That means scoring its query against "
                       "every earlier key, turning the scores into weights, and mixing the earlier values."),
        ("background", "Every earlier key and value is kept in the KV cache, and the cache grows with every token and "
                       "every user. Grouped-query attention (GQA) shrinks it by letting several query heads share one "
                       "key-value head."),
    ],
    "formula": "out = softmax(q kᵀ / sqrt(d) + mask) v      (each group of query heads shares one k and one v)",
    "concept": [
        ("background", "A layer has `H` query heads and `K` key-value heads, with `K` dividing `H`. Multi-head attention "
                       "is the case `K = H`; one key-value head for all is `K = 1`. In between, `G = H / K` query heads "
                       "share each key-value head."),
        ("computed", "Query head `h` reads key-value head `h // G`. The engine builds that by repeating each key-value "
                     "head `G` times in place (`repeat_interleave`), for the length of one call."),
        ("computed", "The cache keeps the keys and values at `K` heads, not `H`, so it is `G` times smaller. Step 2 "
                     "measures it with the engine's own `KVCache.memory_bytes`."),
        ("computed", "The causal mask takes the cache into account: with `P` cached tokens and `T` new ones, new token "
                     "`i` sits at position `P + i`, and sees the keys up to that position."),
    ],
    "steps": [
        {"title": "Query heads and key-value heads", "rows": ["kv_head"],
         "highlight": ["def causal_gqa_attention(", "group_size = H // K", "k_heads = k.repeat_interleave(group_size, dim=1)"],
         "text": "The query has {H} heads and the keys and values have {K}, so {G} query heads share each key-value head. "
                 "The row lists, for each query head (the column), which key-value head the engine's repeated keys came "
                 "from.",
         "notice": "These values were chosen for the lesson. They are not from a model."},
        {"title": "What the cache keeps", "rows": ["cache_shared", "cache_repeated"],
         "highlight": ["present_kv = (k, v)"],
         "text": "`present_kv` holds the keys and values at the key-value head count. For the {model} configuration in "
                 "`tests/test_loader.py` ({layers} layers, {H_model} query heads, {K_model} key-value heads, head size "
                 "{d_model}), with batch {B_model} and {S_model} tokens in BF16, `KVCache.memory_bytes` reports "
                 "{cache_shared} bytes, {cache_shared_mib} MiB. Storing all {H_model} heads would take {cache_repeated} "
                 "bytes, {ratio} times as much.",
         "notice": "In that model {G_model} query heads share each key-value head."},
        {"title": "Repeat each head for its group", "rows": ["k_repeated"],
         "highlight": ["k_heads = k.repeat_interleave(group_size, dim=1)", "v_heads = v.repeat_interleave(group_size, dim=1)"],
         "text": "To compute, each key-value head is repeated {G} times, so the tensors have {H} heads. The row shows one "
                 "key number, at the first position and first feature, for each query head: heads of the same group see "
                 "the same number.",
         "notice": "The repeated copies exist only inside the call. The cache keeps the {K}-head tensors."},
        {"title": "Scores", "rows": ["s_a_first", "s_a_second", "s_b_second"],
         "highlight": ["scores = (q @ k_heads.transpose(-2, -1)) * d**-0.5"],
         "text": "Each new token's query is multiplied with every key, {P} from the cache and {T} new, and scaled by one "
                 "over the square root of the head size ({scale}). The rows show head {a}, token {t0} and token {t1}, and "
                 "head {b}, token {t1}.",
         "notice": "Heads {a} and {b} score the same {S} keys, since they share a key-value head, and still get different "
                   "numbers: their queries differ."},
        {"title": "Mask, with the cache offset", "rows": ["mask_first", "mask_second", "masked_a_first"],
         "highlight": ["query_position = (S - T) + torch.arange(T, device=q.device)",
                       "visible = key_position <= query_position[:, None]", "scores = scores.masked_fill(~visible, float(\"-inf\"))"],
         "text": "New token `i` sits at position `P + i`. The first new token may see {see_first} of the {S} keys and the "
                 "second {see_second}. The last row is the first row of scores after masking: every key the token may not "
                 "see now scores minus infinity.",
         "notice": "A key is visible when its position is at most `(S - T) + i`; `S - T` is the number of cached tokens."},
        {"title": "Softmax", "rows": ["w_a_first", "w_a_second", "w_b_second"],
         "highlight": ["weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)"],
         "text": "Softmax turns each row of scores into weights that add up to {weight_sum}, and a masked key gets weight "
                 "{masked_weight}. It runs in FP32 and the result is cast back to the dtype of `q`.",
         "notice": "The module's docstring says its arithmetic order and BF16 rounding follow Hugging Face's Llama "
                   "eager attention."},
        {"title": "Weights times values", "rows": ["out_b_second"],
         "highlight": ["return weights @ v_heads, present_kv"],
         "text": "The weights mix the {S} value vectors of the head's key-value head. The row is the output of head {b} for "
                 "token {t1}: {d} features. The whole output has shape {out_shape}: batch, query heads, new tokens, head "
                 "size.",
         "notice": "The second returned value is `present_kv`, which goes back to the cache."},
        {"title": "Check it against references", "rows": ["hf", "float64", "repeat_copy"],
         "highlight": ["k_heads = k.repeat_interleave(group_size, dim=1)", "v_heads = v.repeat_interleave(group_size, dim=1)"],
         "text": "Hugging Face's eager attention helper, given the same inputs, differs from this engine's output by at most "
                 "{hf_max}, inside the test's tolerance of {hf_tol}. A float64 scaled-dot-product reference differs by at "
                 "most {f64_max}, inside {f64_tol}. A changed copy that tiles the heads with `repeat` instead of "
                 "`repeat_interleave` gives different outputs for {n_heads_differ} of the {H} query heads.",
         "notice": "The changed copy still runs and still returns the right shape. Only the assignment of query heads to "
                   "key-value heads changed."},
    ],
    "break_it": {
        "intro": "Tile the key-value heads with `repeat` instead of `repeat_interleave`. Both make `H` heads out of `K`, "
                 "but `repeat` gives the order `0, 1, 0, 1, ...` where the engine needs `0, 0, 1, 1, ...`.",
        "file": "src/engine/attention.py",
        "old": ["    k_heads = k.repeat_interleave(group_size, dim=1)  # (B, H, S, d)",
                "    v_heads = v.repeat_interleave(group_size, dim=1)  # (B, H, S, d)"],
        "new": ["    k_heads = k.repeat(1, group_size, 1, 1)  # (B, H, S, d)",
                "    v_heads = v.repeat(1, group_size, 1, 1)  # (B, H, S, d)"],
        "command": "python -m pytest tests/test_attention.py -k \"test_matches_references or test_cached_decoding or hf_llama\"",
        "expect": "The three tests fail for the `gqa` case, where `1 < K < H`. The `mha` case (`K = H`) and the `k1` case "
                  "(`K = 1`) still pass: with one group member or with one key-value head, the two orders are the same. "
                  "`test_future_tokens_do_not_change_earlier_outputs` also still passes, because it only checks that later "
                  "tokens leave earlier outputs alone, which holds under any head assignment.",
        "undo": "Undo your edit afterwards (`git restore src/engine/attention.py`, if you have no other changes in that file).",
        "fails": ["test_matches_references", "test_cached_decoding_matches_full_sdpa", "test_matches_hf_llama_attention_layer"],
        "fails_for": "gqa",
        "still_pass_for": ["mha", "k1"],
        "target": "causal_gqa_attention",
    },
    "questions": [
        ("Why does the cache store `K` heads and not `H`?",
         "Attention only needs one key and one value per key-value head, and the repeated copies add nothing. Storing "
         "`K` heads makes the cache `H / K` times smaller, as `kv_cache.py` says, and step 2 measures it."),
        ("Why are scores divided by the square root of the head size?",
         "A dot product of two vectors of size `d` has a spread that grows with `d`. Dividing by the square root of `d` keeps "
         "the scores at a similar scale for any head size, so softmax does not collapse onto one key. This is general "
         "background; the engine applies it as `* d**-0.5`."),
        ("Why does the mask depend on the number of cached tokens?",
         "New token `i` is at position `P + i`, not `i`. The mask compares key positions with `(S - T) + i`, where `S - T` "
         "is `P`. `test_future_tokens_do_not_change_earlier_outputs` checks that changing later tokens does not change "
         "earlier outputs."),
        ("Why softmax in FP32 and a cast back?",
         "The module's docstring says its arithmetic order and BF16 rounding follow Hugging Face's Llama eager attention, "
         "and the BF16 tests in `tests/test_attention.py` compare with zero tolerance. Softmax is computed in FP32 and "
         "the weights are cast to the dtype of `q` before multiplying with the values."),
    ],
    "elsewhere": [
        ("background", "vLLM's Qwen2 attention is built with the query head count and the key-value head count, and a "
                       "scale of one over the square root of the head size, as here.",
         [("vLLM v0.27.1: models/qwen2.py", VLLM + "model_executor/models/qwen2.py#L148-L152"),
          ("building the attention layer", VLLM + "model_executor/models/qwen2.py#L189-L193")]),
        ("background", "The ROCm attention backend sizes its KV cache by key-value heads, as `(2, num_blocks, block_size, "
                       "num_kv_heads, head_size)`, and works out how many query heads share each of them.",
         [("v1/attention/backends/rocm_attn.py, cache shape", VLLM + "v1/attention/backends/rocm_attn.py#L247-L256"),
          ("queries per key-value head", VLLM + "v1/attention/backends/rocm_attn.py#L306")]),
        ("measured", "On our MI300X, attention ran on `ROCM_ATTN` in every launch of the vLLM study, including with AITER on. "
                     "That says which backend was selected; the speed of attention was not measured.",
         [("results, backend table", "mi300x_results.md")]),
    ],
}
