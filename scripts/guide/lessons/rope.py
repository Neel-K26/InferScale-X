"""Hand-written source of the RoPE lesson. Edit this, then run  python -m scripts.guide.build.

Numbers computed by the engine appear only as {placeholders}, which the build fills in. Every item is tagged:
"computed" (our code, run by the build), "measured" (a committed result file) or "background" (general
knowledge). Code-panel highlights are given as text that must occur on exactly one line of the code shown.
"""

# Chosen for the lesson, not taken from a model. FP32, so that the numbers can be read.
EXAMPLE = {
    "head_dim": 8,
    "theta": 1e4,
    "position": 5,
    "x": [1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.75],   # a query vector for one head
    "k": [0.5, -1.0, 1.5, 0.25, -0.75, 1.0, 0.5, -0.5],  # a key vector for one head
    # (query position, key position) pairs for step 7: the first two have the same gap
    "pairs": [(5, 3), (7, 5), (5, 1)],
}

VLLM = "https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/"

LESSON = {
    "id": "rope",
    "title": "RoPE",
    "module": "src/engine/attention.py",
    "functions": ["rope_tables", "apply_rope"],
    "walkthrough": "walkthrough/02_attention.md",
    "figure": "visuals/02_attention.png",
    "figure_alt": "RoPE rotating two pairs of a head vector, and the causal mask with a cache offset",
    "legend": "▸ marks what the step adds; ≠ marks a value that differs from `y`.",
    "problem": [
        ("background", "Attention scores every query against every key, but a vector by itself does not say where in "
                       "the sentence its token sits. Position has to be put into the vectors."),
        ("background", "RoPE (rotary position embedding) does it by rotating: each query and key vector is turned by an "
                       "angle that grows with the token's position."),
    ],
    "formula": "pair i of x turns by  position * theta^(-2i/d)  radians",
    "concept": [
        ("background", "A head vector of size `d` is cut into `d/2` pairs. Each pair is a point in a plane, and RoPE "
                       "turns that point. Early pairs turn fast and late pairs slowly, because the speed falls as "
                       "`theta^(-2i/d)`."),
        ("background", "Only queries and keys are rotated, not values. A rotation does not change a vector's length."),
        ("computed", "What attention needs from this: after rotation, the dot product of a query at position `m` and a key "
                     "at position `n` depends on the gap `m - n`, not on `m` and `n` separately. Step 7 shows it by "
                     "running this code."),
        ("computed", "The engine pairs element `i` with element `i + d/2`, the layout Hugging Face's code uses. Step 8 "
                     "and the break-it exercise show what a different layout does."),
    ],
    "steps": [
        {"title": "A query vector and a position", "rows": ["x"],
         "highlight": ["def rope_tables(", "def apply_rope("],
         "text": "One query vector `x` for one head has {d} features in FP32, and its token sits at position {position}. "
                 "`theta` is {theta}. The {d} features make {pairs} pairs.",
         "notice": "These values were chosen for the lesson. They are not from a model."},
        {"title": "One rotation speed per pair", "rows": ["inv_freq"],
         "highlight": ["even_index = torch.arange", "inv_freq = 1.0 / (theta"],
         "text": "`inv_freq` holds the speed of each pair in radians per position: {inv_first} for the first pair, "
                 "falling to {inv_last} for the last of the {pairs}.",
         "notice": "There are {pairs} speeds, one per pair, not one per feature."},
        {"title": "Angles at this position", "rows": ["angles"],
         "highlight": ["angles = position_ids[..., None].float() * inv_freq", "angles = torch.cat((angles, angles), dim=-1)"],
         "text": "Each speed times the position gives an angle: {angle_first} radians for the first pair and "
                 "{angle_last} for the last. The {pairs} angles are then written twice, so that feature `i` and "
                 "feature `i + {pairs}` share one.",
         "notice": "Pairing each feature with the one half a vector later is the layout the engine takes from Hugging "
                   "Face. The break-it exercise changes it."},
        {"title": "Cosine and sine", "rows": ["cos", "sin"],
         "highlight": ["return angles.cos().to(dtype)"],
         "text": "`rope_tables` returns the cosine and the sine of each angle, {d} values each, in the dtype of `x`.",
         "notice": "The angles, cosines and sines are computed in FP32 and cast to the dtype of `x` only at the end."},
        {"title": "Rotate half", "rows": ["rotated_half"],
         "highlight": ["first, second = x.chunk(2, dim=-1)", "rotated_half = torch.cat((-second, first), dim=-1)"],
         "text": "`x` is cut into its first and second half of {pairs} features each. `rotated_half` is the second half "
                 "negated, followed by the first half.",
         "notice": "For a pair `(a, b)` this gives `(-b, a)`: the same point turned a quarter of a turn."},
        {"title": "Two products and a sum", "rows": ["x_cos", "rot_sin", "y"],
         "highlight": ["return x * cos + rotated_half * sin"],
         "text": "`x * cos` and `rotated_half * sin` are computed separately and added. For a pair `(a, b)` at angle `t` "
                 "that is `(a cos t - b sin t, b cos t + a sin t)`, a rotation by `t`.",
         "notice": "The length of the vector is unchanged: {norm_x} before and {norm_y} after."},
        {"title": "Scores depend on the gap", "rows": ["score_a", "score_b", "score_c", "score_plain"],
         "highlight": ["return x * cos + rotated_half * sin"],
         "text": "A rotated query at position {qa} scored against a rotated key at position {ka} gives {score_a}. Move "
                 "both to {qb} and {kb}, the same gap of {gap_ab}, and the score is {score_b}: the two agree to within "
                 "{gap_diff}. A gap of {gap_c} (positions {qc} and {kc}) gives {score_c}. With no rotation the score "
                 "is {score_plain} at every position.",
         "notice": "Position enters the score only through the gap."},
        {"title": "Check it against references", "rows": ["hf", "float64", "broken", "score_a_broken", "score_b_broken"],
         "highlight": ["angles = torch.cat((angles, angles), dim=-1)", "return x * cos + rotated_half * sin"],
         "text": "Hugging Face's `apply_rotary_pos_emb`, fed Hugging Face's own tables, gives {hf_matches} of the {d} "
                 "values bit for bit, and the largest difference is {hf_max}, inside the test's tolerance of {tol}. A "
                 "changed copy of `rope_tables` that writes each angle twice in a row differs from `y` in {n_broken} of "
                 "the {d} values.",
         "notice": "With that change the two equal-gap scores of the previous steps become {score_a_broken} and {score_b_broken}: they no "
                   "longer agree, because the two features of a pair no longer share an angle."},
    ],
    "break_it": {
        "intro": "Write each angle twice in a row (`a, a, b, b, ...`) instead of as two halves (`a, b, ..., a, b, ...`), "
                 "and see which test notices.",
        "file": "src/engine/attention.py",
        "old": ["    angles = torch.cat((angles, angles), dim=-1)  # (..., T, d)"],
        "new": ["    angles = angles.repeat_interleave(2, dim=-1)  # (..., T, d)"],
        "command": "python -m pytest tests/test_rope.py -k test_tables_match_hf",
        "expect": "`test_tables_match_hf` fails for every head size above 2. With two features there is a single pair, "
                  "and the two layouts coincide. `test_apply_rope_matches_hf` is not affected: it gives `apply_rope` "
                  "Hugging Face's own tables, so it never sees ours.",
        "undo": "Undo your edit afterwards (`git restore src/engine/attention.py`, if you have no other changes in that file).",
        "fails": ["test_tables_match_hf"],
        "target": "rope_tables",
    },
    "questions": [
        ("Why are queries and keys rotated, but not values?",
         "The rotation exists to make the query-key score depend on the gap between positions. Values are not part of "
         "that score; they are only mixed using the weights. `causal_gqa_attention` calls `apply_rope` on `q` and `k` "
         "and leaves `v` alone."),
        ("Why does a cached key need no second rotation?",
         "A key is rotated once, at its own position, before it is stored. The docstring says the `past_k` passed in "
         "is already rotated, and only the new keys are rotated on later calls."),
        ("Why are the angles computed in FP32, and why do the tests include positions near 131000?",
         "The angle is a position times a speed, rounded in FP32, and the rounding error grows with the position. "
         "`tests/test_rope.py` includes a table of positions starting at 131000 because that is where the error "
         "shows, as its comment says."),
        ("What goes wrong if the pairs are neighbours instead of halves?",
         "The tables no longer match Hugging Face's, which the break-it exercise shows. The two features that "
         "`apply_rope` combines in a pair no longer share an angle, so the scores stop depending on the gap alone."),
    ],
    "elsewhere": [
        ("background", "vLLM computes the cosine and sine for every position once and stores them as a cache, then reads "
                       "rows of it per token. This engine builds the tables again for the positions of each call.",
         [("vLLM v0.27.1: building the cache", VLLM + "model_executor/layers/rotary_embedding/base.py#L80-L103"),
          ("reading rows of it", VLLM + "model_executor/layers/rotary_embedding/base.py#L173")]),
        ("background", "vLLM's `rotate_neox` is the half-split rotation used here, and its `rotate_gptj` is the "
                       "interleaved layout.",
         [("rotary_embedding/common.py", VLLM + "model_executor/layers/rotary_embedding/common.py#L19-L31")]),
        ("background", "vLLM's Qwen2 attention builds its rotary embedding with `get_rope` and applies it to the query "
                       "and key before attention.",
         [("models/qwen2.py, building it", VLLM + "model_executor/models/qwen2.py#L178-L183"),
          ("models/qwen2.py, applying it", VLLM + "model_executor/models/qwen2.py#L230")]),
        ("background", "A comment in vLLM's code says that computing the cache on the GPU, as it does, may differ "
                       "slightly from Hugging Face's CPU computation.",
         [("rotary_embedding/base.py", VLLM + "model_executor/layers/rotary_embedding/base.py#L81-L90")]),
    ],
}
