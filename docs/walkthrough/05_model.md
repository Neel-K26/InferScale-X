# 05: Tiny Llama-style model and greedy decoding

A walkthrough of `src/engine/model.py`. Line numbers match the file as written. Figure:
[`05_model.png`](../visuals/05_model.png), made by [`05_model.py`](../visuals/05_model.py).

**Idea.** Token IDs → vectors → decoder blocks → norm → one score (logit) per vocabulary entry.
Greedy decoding repeatedly appends the highest-scoring token. The weights are random, so the
output has no meaning; the point is that the computation is correct.

| Line | Code | What and why |
|---|---|---|
| 1 | docstring | Scope. |
| 3–8 | imports | PyTorch plus our RoPE tables, decoder and cache. No HF code. |
| 11–15 | class, constructor signature | `seed` makes the weights repeatable. |
| 16–17 | `self.config = config` | Needed in `forward` for `d` and `theta`. |
| 18 | `embed_tokens` | Lookup table `(vocab, hidden)`. |
| 19 | `layers` | `ModuleList` registers each block's parameters. |
| 20 | `norm` | Final RMSNorm. |
| 21 | `lm_head` | `hidden → vocab`. Untied: it doesn't share the embedding's weights. |
| 22 | `self._init_weights(seed)` | Overwrites PyTorch's default initialisation. |
| 23–25 | `_init_weights` | Matrices are random; norm weights stay 1. |
| 26 | `generator` | A private generator, so the weights depend only on `seed`, not on global random state. |
| 27–29 | loop | `ndim > 1` selects matrices. `normal_` with std 0.02 writes in place, with gradient tracking off. Weights are created in FP32; `.to(torch.bfloat16)` casts them afterwards. |
| 31 | `forward` signature | `input_ids (B, T)` integers. |
| 32–36 | docstring | With a cache, pass **only new tokens**. Passing the whole sequence again would append it twice. |
| 37 | `past_length = ...` | `P`: 0 without a cache or on the first call. Read once, before any layer updates. |
| 38 | `positions = past_length + torch.arange(T)` | `(T,)`: `P … P+T−1`. A wrong offset would rotate new tokens as if they were elsewhere. |
| 39 | `hidden = self.embed_tokens(input_ids)` | `(B, T, hidden)`. |
| 40–42 | `rope_tables` | `cos`, `sin` each `(T, d)`, in the weights' dtype. Built once and shared by all layers and batch rows. |
| 44 | layer loop | The stream passes through the blocks in order. |
| 45 | `past_kv = ...` | This layer's cache, or `None`. |
| 46 | `hidden, present_kv = layer(...)` | `(B, T, hidden)` plus two `(B, K, P+T, d)`. |
| 47–48 | `cache.update` | Saves this layer's history. Without a cache, `present_kv` is dropped. If an exception interrupts the loop, layers disagree, so reset the cache. |
| 50 | `return self.lm_head(self.norm(hidden))` | `(B, T, vocab)`. Every position gets logits; decoding uses only the last. |
| 53 | `@torch.no_grad()` | Decoding needs no gradients; this also stops the cache from keeping autograd history. |
| 54–60 | signature, docstring | Equal-length prompts only, since there is no padding. |
| 61 | `cache = ...` | A fresh cache per call, so sequences can't leak into each other. |
| 62 | `tokens = step_input = input_ids` | The output so far, and the next model input. Neither is modified in place. |
| 63 | loop | Exactly `max_new_tokens` steps; 0 returns the prompt. |
| 64 | `logits = model(step_input, cache)` | First call `(B, P₀, vocab)`. Later: `(B, 1, vocab)` cached, or `(B, current length, vocab)` uncached. |
| 65 | `next_token = logits[:, -1].argmax(...)` | `(B, 1)`. Only the last position predicts the next token. `argmax` returns the first index on an exact tie. |
| 66 | `tokens = torch.cat(...)` | `(B, length + 1)`. |
| 67–68 | `step_input = ...` | Cached: only the new token. Uncached: everything. This is the only difference between the modes besides the cache. |
| 69 | return | `(B, P₀ + max_new_tokens)`. |

## Cached and uncached equality

In exact arithmetic the two modes compute the same last-position logits. In floating point they
run matrix products of different shapes, which need not round identically. The argmax stays the
same only while that difference is smaller than the gap between the top two logits. The tests
found identical IDs for every case they ran (5 seeds, batch 3, 48 new tokens, FP32 and BF16, on
CPU). That is **evidence, not a guarantee** for other weights, lengths, thread counts or hardware.

## Comparing with Hugging Face

A BF16 reference should keep HF's `inv_freq` buffer in FP32, as `from_pretrained` does. Building
HF's model and then calling `.to(torch.bfloat16)` also casts that buffer, so the tests rebuild
`rotary_emb` after the cast. Before that correction, BF16 logits disagreed.
