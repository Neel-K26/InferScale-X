# C6 pre-registration: FP8 vs BF16 serving (Qwen2.5-7B, vLLM online FP8)

> Written and committed **before** the code that runs it and before any FP8 server was started.
> Approved by the owner on 2026-12-08. It adds C6 to [`mi300x_session1_plan.md`](mi300x_session1_plan.md);
> anything not listed here is exploratory.

## Comparison

`Qwen/Qwen2.5-7B` at revision `d149729398750b98c0af14eb82c78cfe92750796`, the same image, flags, environment
and 64-prompt workload as session 1. **The only difference between arms is `--quantization fp8`.**

Six separate server launches, alternating **BF16, FP8, BF16, FP8, BF16, FP8**. Each launch: a discarded warm-up
at concurrency 1 and 16, then one measured run of 128 requests at 1 and one at 16 (128 output tokens, greedy,
`ignore_eos`). That is 3 repeats per arm, each from a fresh launch.

**Both arms use loadgen's token-ID option** (`return_token_ids`). The request body therefore differs from
session 1's, so **C6's absolute numbers are not comparable with session 1's tables.** Any write-up must say so.

## Predicted speedup (written before any server starts)

predicted speedup = BF16 bytes read per decoded token ÷ FP8 bytes read per decoded token

Context 100 tokens, KV cache in BF16, one embedding row; the same accounting as C5.

| Assumption (all **to verify from the vLLM log**) | FP8 bytes per token | Predicted speedup |
|---|---|---|
| **Primary:** the layers' linear weights are FP8; LM head, embedding, biases and norms stay BF16 | 7,621,691,392 | **1.856×** |
| Shown alongside: the LM head is FP8 too | 7,076,694,016 | 1.999× |

BF16: 14,146,979,840 bytes per token. These figures come from Hub metadata; the run recomputes them from the
shard files. Log checks: the engine config shows `quantization=fp8`; "Model loading took" about **8.1 GiB** for
the primary assumption or 7.6 GiB if the LM head is FP8 (BF16 showed 14.27 GiB); the KV-cache dtype; the
attention backend. **The primary prediction stays 1.856× whatever the log says**; a failed assumption is reported.

## Reported

1. **Speedup** = FP8 ÷ BF16 of medians over the 3 launches, with min–max per arm:
   per-request decode tokens/s at concurrency 1 (shown next to the prediction), and aggregate output tokens/s at
   concurrency 1 and 16.
2. **Agreement with BF16** (concurrency 1, requests 0–63, i.e. each of the 64 prompts once): the share of prompts
   whose first 128 greedy token IDs are all equal to those of the **first BF16 launch**; the first differing
   position for each prompt, as a list and in bins 1, 2–8, 9–32, 33–64, 65–128.
3. **Control:** BF16 launches 2 and 3 against BF16 launch 1, the same way.

## Rules for interpretation

- **Agreement is descriptive only.** Report the percentages and the divergence positions. **Do not describe FP8
  as preserving quality**, or as losing it: equality of tokens is not a measure of answer quality, and no quality
  was evaluated. There is no pass threshold.
- **No claim about causes** of any difference in speed or tokens.

## Stop rules and limits

- If an FP8 server fails to start, log it and stop: no retry.
- If a warm-up request does not return as many token IDs as tokens, stop.
- Box time 45 minutes. Hard stop 16:40 IST on 2026-12-08; the droplet is destroyed by 17:00 IST by the owner.
- No script edits on the droplet: fixes are made locally, committed and copied.
- One GPU (an MI300X VF), one invented prompt set, 3 repeats: a median and a range, not a confidence interval.
