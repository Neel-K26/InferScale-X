#!/usr/bin/env bash
# Step 1: vLLM baseline on Qwen2.5-7B (pinned revision). Writes the C5 prediction BEFORE the first server starts.
# AITER variables are NOT set here: this records vLLM's own defaults. Exit 45 = vLLM/model unusable.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out; need_image
ensure_container || exit 42
log "step 1 start (baseline)"

gate_download || { log "model download or SHA-256 verification failed"; exit 45; }
log "model files verified against the published SHA-256 values"

# ---- C5 prediction, written before any server exists ----
compose_serve_cmd; set_kv serve_cmd "PLANNED, not started yet: $SERVE_CMD"
in_ctr python3 "$SCRIPTS/predict.py" --model-dir "$MODEL_7B_DIR" --microbench "$(ctr_path "$OUT/microbench_bw.json")" \
  --header-kv "$(ctr_path "$OUT/header.kv")" --out "$(ctr_path "$OUT/prediction.json")" 2>&1 | tee -a "$OUT/session_log.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "prediction failed"; exit 1; }

# ---- which AITER variables does this vLLM know, and what are their defaults? ----
ctr_py <<'PY' 2>&1 | with_header "$OUT/aiter_env_info.txt"
import importlib.util, os
spec = importlib.util.find_spec("vllm")
path = os.path.join(os.path.dirname(spec.origin), "envs.py") if spec else None
print("vllm envs.py:", path)
if path and os.path.exists(path):
    for number, line in enumerate(open(path), 1):
        if "AITER" in line:
            print(f"{number}: {line.rstrip()}")
PY

label=baseline
launch_server "$label" || { cleanup_after_failure; exit 45; }
power_start "power_${label}.csv"
run_sweep "$label" $CONCURRENCIES
power_stop
stop_server "$label"
summarize baseline_summary.md "$label"
log "step 1 done"
