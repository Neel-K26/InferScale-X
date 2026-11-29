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
| 11–15 | class, constructor signature | `seed` makes the random weights repeatable. |
| 16 | `self.config = config` | Needed later for `d`, `theta` and tying. |
| 17 | `embed_tokens` | Lookup table `(vocab, hidden)`. |
| 18 | `layers` | `ModuleList` registers each block's parameters. |
| 19 | `norm` | Final RMSNorm. |
| 20 | `lm_head` | `hidden → vocab`, no bias. |
| 21 | `self.tie_weights()` | Ties before initialisation, so a shared matrix is filled once. |
| 22 | `self._init_weights(seed)` | Overwrites PyTorch's default initialisation. |
| 24–27 | `tie_weights` | Only if the config asks: `lm_head.weight` becomes the embedding's parameter object, `(vocab, hidden)`. See [`06_loader.md`](06_loader.md). |
| 29–30 | `_init_weights` | Matrices are random, biases zero, norm weights stay 1. |
| 31–32 | meta check | A model built on the `meta` device has shapes but no storage, so there is nothing to fill. The loader uses this. |
| 33 | `generator` | A private CPU generator, so the weights depend only on `seed`, not on global random state. |
| 34–39 | loop | `ndim > 1` selects matrices: `normal_` with std 0.02, in place, without gradient tracking. Names ending `.bias` are zeroed, because PyTorch's default biases would come from global random state. Weights are created in FP32; `.to(torch.bfloat16)` casts them afterwards. |
| 41 | `forward` signature | `input_ids (B, T)` integers. |
| 42–46 | docstring | With a cache, pass **only new tokens**. Passing the whole sequence again would append it twice. |
| 47 | `past_length = ...` | `P`: 0 without a cache or on the first call. Read once, before any layer updates. |
| 48 | `positions = past_length + torch.arange(T)` | `(T,)`: `P … P+T−1`. A wrong offset would rotate new tokens as if they were elsewhere. |
| 49 | `hidden = self.embed_tokens(input_ids)` | `(B, T, hidden)`. |
| 50–52 | `rope_tables` | `cos`, `sin` each `(T, d)`, in the weights' dtype. Built once and shared by all layers and batch rows. |
| 54 | layer loop | The stream passes through the blocks in order. |
| 55 | `past_kv = ...` | This layer's cache, or `None`. |
| 56 | `hidden, present_kv = layer(...)` | `(B, T, hidden)` plus two `(B, K, P+T, d)`. |
| 57–58 | `cache.update` | Saves this layer's history. Without a cache, `present_kv` is dropped. If an exception interrupts the loop, layers disagree, so reset the cache. |
| 60 | `return self.lm_head(self.norm(hidden))` | `(B, T, vocab)`. Every position gets logits; decoding uses only the last. |
| 63 | `@torch.no_grad()` | Decoding needs no gradients; this also stops the cache from keeping autograd history. |
| 64–72 | signature, docstring | Equal-length prompts only, since there is no padding. `cache` lets a caller supply another cache with the same interface, such as the paged one ([`08_paged_kv_cache.md`](08_paged_kv_cache.md)). |
| 73–74 | supplied-cache check | A used cache would append this prompt after old tokens, and a cache with `use_cache=False` is contradictory. |
| 75–76 | `cache = KVCache(...)` | By default, a fresh dense cache per call, so sequences can't leak into each other. |
| 77 | `tokens = step_input = input_ids` | The output so far, and the next model input. Neither is modified in place. |
| 78 | loop | Exactly `max_new_tokens` steps; 0 returns the prompt. |
| 79 | `logits = model(step_input, cache)` | First call `(B, P₀, vocab)`. Later: `(B, 1, vocab)` cached, or `(B, current length, vocab)` uncached. |
| 80 | `next_token = logits[:, -1].argmax(...)` | `(B, 1)`. Only the last position predicts the next token. `argmax` returns the first index on an exact tie. |
| 81 | `tokens = torch.cat(...)` | `(B, length + 1)`. |
| 82–83 | `step_input = ...` | Cached: only the new token. Uncached: everything. This is the only difference between the modes besides the cache. |
| 84 | return | `(B, P₀ + max_new_tokens)`. |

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
