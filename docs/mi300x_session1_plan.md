# MI300X session 1: plan

> **Status: written and syntax-checked only.** The scripts passed `bash -n` and a Python AST parse.
> **None of them has run on a real box**, so none is known to work. Treat the first run as a test of the
> scripts as much as of the hardware.
> Run it from a **clean checkout of the commit that contains this plan**; each result file records the
> commit and a dirty-file count, and the summary warns if either looks wrong.

## Goal and scope

Four things, in this order: baseline vLLM serving of a 7B-class model on one MI300X, the same with
AITER on and off, our engine against Hugging Face on the GPU, and a power measurement alongside.
The vLLM numbers describe **vLLM**, not our engine. We make no performance claim about our engine
and make no comparison between the two.

- **Serving model (steps 1 and 2):** `Qwen/Qwen2.5-7B`, base model, pinned at revision
  `d149729398750b98c0af14eb82c78cfe92750796`. Licence `apache-2.0`, not gated (checked on the Hub's
  public metadata, 2026-12-06). Four BF16 safetensors shards, 15,231,271,888 bytes. Qwen2 architecture,
  28 layers, 28 query heads, 4 KV heads, head size 128, untied embeddings.
- **Engine check (step 3):** `Qwen/Qwen2.5-0.5B` only, with the existing test `tests/test_qwen_cuda.py`.
- **One persistent container** (`docker run -d`, repo mounted at `/work`) serves every step through
  `docker exec`. vLLM servers start and stop inside it.

## Order, time boxes, expected outputs, stop conditions

Budget **300 min**. Everything below is written under `results/raw/mi300x/<UTC run id>/`.
A **failure** is a non-zero exit or a time-out. Every step gets **two attempts**. A second failure skips
the step and logs why in `skipped_steps.txt`. The driver is `scripts/mi300x/run_session.sh`.

| # | Step (script) | Box | Expected output | Stop condition |
|---|---|---|---|---|
| 0 | Inventory (`00_inventory.sh`): disk check, **background `docker pull $IMAGE`** (up to 20 min of the box), host inventory, container start (two tries), **7B download in the background**, copy-bandwidth micro-benchmark | 40 min | `inventory.txt`, `microbench_bw.json`, `docker_pull.log`, `download_7b.log` | Container will not start after two tries: **stop all remaining steps**. No GPU visible, or not enough disk: stop all. |
| 1 | vLLM baseline (`01_vllm_baseline.sh`): verify model hashes, **write the C5 prediction**, server, sweep | 50 min | `prediction.json`, `model_verify.txt`, `baseline/run_c*_r*.json`, `startup_baseline.json`, `power_baseline.csv`, `baseline_summary.md` | Two failures: skip steps 1, 2 and 2b (they need vLLM) and go on to step 3. |
| 2 | AITER on/off (`02_aiter_ab.sh`) | 70 min | `aiter_on/`, `aiter_off/`, `startup_*.json`, `power_*.csv`, `aiter_log_lines_*.txt`, `aiter_summary.md` | Two failures: skip and log. |
| 2b | Same, launch order reversed, concurrency 1 and 16 only (`02_aiter_ab.sh --reverse`) | 40 min | `aiter_rev_*`, `aiter_rev_summary.md` | **Starts only if at least 150 min remain** (its 40, plus 60 for steps 3 to 5, plus a 50 min buffer). |
| 3 | Engine check inside the container (`03_engine_check.sh`) | 40 min | `engine_default_tests.txt`, `engine_cuda_test.txt` | Two failures: skip and log. A test that fails is a result, not a script failure. |
| 4 | Power (`04_power.sh`): 2 min idle capture, final summary | 10 min | `power_idle.csv`, `power_idle_summary.txt`, `summary_final.md` | Log and go on. |
| 5 | Wrap-up (`99_wrapup.sh`): fix ownership, tar | 10 min | `results/raw/mi300x_session1_<run id>.tar.gz` | None. |

Mandatory boxes sum to **220 min**, so the buffer is **80 min**. With step 2b the gate guarantees a buffer
of at least **50 min**. The pull is the unknown: if the image is already on the box the pull is quick; if
it is not, up to 20 min of step 0's box goes to it. The 7B download overlaps it only after the container is up,
because the download runs inside the container.

**Power is sampled during steps 1 and 2** (a sampler on the host, one CSV per server launch), because it must
overlap the runs. Step 4 adds only an idle reading and the final summary.

## Fixed workload (identical for every vLLM run)

- 64 short prompts from `scripts/mi300x/prompts.txt` (checksum in every header), cycled.
- **128 requests** per run, **128 output tokens** each, greedy (`temperature 0`), `ignore_eos`, streamed.
- Closed loop at concurrency **1, 4, 16, 64**. Before the measured runs, one **discarded warm-up** at each
  concurrency (`max(16, 2 × concurrency)` requests), so first-use compilation is not counted.
- **3 repeats**, interleaved: the whole 1, 4, 16, 64 pass, then again, so drift doesn't favour one setting.
- A run with any request error, or any output shorter than 128 tokens, is **invalid**: retried once, then
  kept and flagged, and never counted.
- Report **median and min–max** over the valid repeats.
- **Start-up and compile time** (server launch to ready) is logged separately in `startup_<label>.json`
  and `startup_<label>_lines.txt` and is **never part of any throughput figure**. The first launch of the
  session is marked `cold_start: true`. Throughput timing starts when the first measured request is sent.
- vLLM flags, identical in every launch: `--served-model-name qwen7b --dtype bfloat16 --max-model-len 2048
  --host 127.0.0.1 --port 8000 --seed 0 --no-enable-prefix-caching`. Only the AITER variable differs between launches.
  **Prefix caching is off** because the fixed prompt set repeats: cached prefixes would shorten prefill in later runs
  (decided before any result existed). The API listens on loopback
  only (host networking would otherwise expose it). Every launch also sets `VLLM_HOST_IP=127.0.0.1` and
  `GLOO_SOCKET_IFNAME=lo` (this droplet's hostname is `0`, which resolves to 0.0.0.0).

## C5 prediction (written before any server starts)

**Formula:** predicted batch-1 decode tokens/s = **BW ÷ (W + K × ctx)**

| Symbol | Meaning | Value |
|---|---|---|
| W | weight bytes read per token: every tensor except the embedding table, plus one embedding row | 14,141,245,440 B for the 7B (`predict.py` recomputes it from the downloaded shards and compares) |
| K | KV-cache bytes per context token: layers × 2 × KV heads × head size × 2 bytes | 57,344 B |
| ctx | average context while decoding | 100 tokens |
| BW | two figures shown side by side | **measured copy bandwidth** (step 0) and the **published peak, about 5.3 TB/s, unverified** (my recollection of AMD's specification: check it) |

With the unverified peak the formula gives about 375 tokens/s. That is a preview of the formula, not a result.

**Assumptions:** decoding is memory-bound; every non-embedding weight is read once per token, in BF16, with no
reuse (the weights are far larger than any on-chip cache); KV cache and activations add little; launch overhead,
sampling and scheduling are ignored; one GPU, no tensor parallelism; vLLM serves BF16. A copy benchmark counts
**reads and writes**, while decoding mostly reads, so it may not equal weight-read bandwidth.

**Measured side:** decode tokens/s at concurrency 1 = (output tokens − 1) ÷ (last token time − first token time),
per request; the median over requests, then the median over the 3 repeats. This is **not** the aggregate
throughput in C2, which includes prefill.

**Micro-benchmark:** two 4 GiB tensors, 5 warm-up copies, 20 timed copies with GPU events, median; counted bytes
are 2 × size; GB = 10⁹ bytes. Run once, alone on one GPU, before any server exists.

## Pre-registered comparisons (the only confirmatory results)

| ID | Comparison | How it is reported |
|---|---|---|
| C1 | Our engine vs Hugging Face on the GPU, Qwen2.5-0.5B, BF16 and FP32, 3 prompts | Pass/fail per case, token-ID match, first step beyond tolerance, max logit difference. **Tolerances are not changed.** On the NVIDIA L4, BF16 matched exactly and FP32 failed the logit tolerance with identical IDs; a repeat on MI300X is reported as it comes out. |
| C2 | vLLM baseline vs concurrency (1, 4, 16, 64) | Aggregate output tokens/s and median time to first token (TTFT): median and min–max of 3 repeats. |
| C3 | AITER on vs off, per concurrency | Ratio of the median throughput and of the median TTFT, with ranges. **A difference is reported only if the ratio is beyond 1.05 and the min–max ranges do not overlap**; otherwise "no clear difference". The exact variable is `VLLM_ROCM_USE_AITER=1` or `=0`, recorded in every header. |
| C4 | Power per configuration | Mean GPU power (gross, idle not subtracted) and joules per output token, descriptive only. |
| C5 | Predicted vs measured batch-1 decode tokens/s | Both numbers side by side for both bandwidth figures, with the gap (measured ÷ predicted, and the difference). **No claim about the cause.** |

**Order check (step 2b):** if the reversed launch order contradicts C3's direction at concurrency 1 or 16, C3
is reported as order-sensitive. It is a validity check, not a new hypothesis.

**Everything else is exploratory** and labelled that way: p99 latency, per-token latency, startup times,
any flag variation, any comparison I think of after seeing the data, and anything about the first repeat
being slower. We make **no** comparison between our engine and vLLM.

## What every result file records

Each **result** file starts with a header (a `# key: value` block, an HTML comment in markdown, or a `header` field in JSON) with:

- the **repo commit hash**, branch and the number of uncommitted files;
- the **full `vllm serve` command and flags**, the exact environment variables set for it, and the image's own `VLLM_*`/ROCm variables;
- the **image tag, image ID and repo digests**;
- versions (Python, torch, HIP, vLLM, transformers, ROCm, `amd-smi`), kernel, GPU index, prompt-file checksum and the workload settings.

Files made when no server runs say so (`n/a`). The prediction file records the **planned** serve command, marked as planned.
**Raw program logs** (vLLM server logs, pip, docker, the progress log) carry no header: they are referenced from the headed files.
Summaries list each label's own commit, image ID and serve command from the run files, and warn if labels differ.

## Files

`docs/mi300x_session1_plan.md` (this file) and `scripts/mi300x/`:
`run_session.sh` (driver), `lib.sh` (helpers), `00_inventory.sh`, `01_vllm_baseline.sh`, `02_aiter_ab.sh`,
`03_engine_check.sh`, `04_power.sh`, `99_wrapup.sh`, `loadgen.py`, `power_sampler.py`, `microbench_bw.py`,
`predict.py`, `download_model.py`, `summarize.py`, `common.py`, `prompts.txt`.

**Run:** `IMAGE=<image you verified> bash scripts/mi300x/run_session.sh`. Without `IMAGE` it stops and lists the images on the box.
**Outputs stay under `results/raw/`:** the venv, weights and Hugging Face cache go to `results/raw/_cache/`, which the tarball excludes.

## Assumptions to verify on the box

1. **GPU:** an AMD GPU is visible on the host and in the container, `amd-smi` exists, nothing else uses it, and `HIP_VISIBLE_DEVICES` and `amd-smi -g` agree on the index. Record the performance mode.
2. **Host tools:** `python3` (standard library only), `docker`, `awk`, `sha256sum`, `timeout`, `tar` and GNU `df --output` exist on the host. The sampler runs on the host.
3. **Docker:** you can run it without `sudo`, the ROCm flags in `start_container` are valid (`--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 16g --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --network host`), and `--entrypoint sleep` works for the image.
4. **Image:** the tag is yours to supply. Verify it contains `vllm serve`, a ROCm torch (`torch.version.hip` set; its version will not be 2.15.0 or 2.14.1), `python3`, `pkill`, `huggingface_hub`, and `pip`/`venv`.
5. **Disk:** at least 50 GB free where Docker stores images and 25 GB for the cache (the check sums them if they share a filesystem). 50 GB is a guess at the image size: check `docker images`. If `df` cannot read Docker's directory, the script stops; check by hand and set `ACK_DOCKER_DISK=1`.
6. **Network:** the Hugging Face Hub is reachable without a token for both models, and `docker pull` works.
7. **Hub API:** the image's `huggingface_hub` supports `snapshot_download(local_dir=…)` and `get_paths_info(...).lfs.sha256`.
8. **Repo delivery:** the repo reaches the box with its `.git` (otherwise the commit is recorded as unknown), `results/raw` is writable, and root-owned files from the container do not block the tar (the wrap-up runs `chown`).
9. **vLLM:** the installed version serves `Qwen2ForCausalLM` on ROCm, accepts the flags above, and its completions API accepts `ignore_eos` and `stream_options.include_usage`. Port 8000 is free.
10. **AITER:** `VLLM_ROCM_USE_AITER` exists in the installed vLLM (see `aiter_env_info.txt`) and its default there is known. I cannot confirm that `0` disables every AITER path, or that this model uses AITER kernels at all. Read `aiter_log_lines_*.txt` and the server log for the backend actually selected. Related `VLLM_ROCM_USE_AITER_*` variables are listed but not set.
11. **First-use compilation:** the warm-up may not cover every kernel shape (AITER may compile kernels on first use). If repeat 1 is much slower than 2 and 3, that is exploratory evidence, not a result.
12. **Power:** `amd-smi metric -g N --power --json` (or the `rocm-smi` fallback) works, and a key holding watts is found. The first raw reply is copied into the CSV header: **read it**. Check whether it is socket power or an average, and that about one sample per second is achieved.
13. **Memory release:** after each server stops, GPU memory is freed before the next launch (the stop step logs `amd-smi` output; read it).
14. **`amd-smi` syntax:** `list`, `static -g`, `monitor -g`, `process -g` and `metric -g … --mem-usage` are guesses at the CLI; inventory failures are recorded, not fatal.
15. **Engine check:** the pins install into a venv with `--system-site-packages` without touching the container's torch; `torch.cuda.is_available()` is true under ROCm; and the TF32 assertion in `tests/test_qwen_cuda.py` holds there. Even a correct run depends on the Python version meeting the pins.
16. **Published bandwidth:** the 5.3 TB/s figure is **unverified**.
17. **Synthetic prompts:** the 64 prompts are short and invented; results are about this workload only.

## Limits

- A 7B model on one MI300X is a **small workload for this GPU**. Results say little about larger models or multi-GPU serving, and AITER may show no effect.
- 3 repeats give a median and a range, **not** a confidence interval.
- The throughput from a Python thread-based client may itself limit the highest concurrency; the client's own CPU use is not measured.
- We make no claim about our engine's speed, and none of this validates the scripts beyond what a real run shows.
