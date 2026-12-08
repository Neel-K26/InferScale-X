#!/usr/bin/env bash
# C6 (docs/mi300x_c6_fp8_plan.md): BF16 vs FP8, six alternating server launches, one run at concurrency 1 and 16.
# Usage:  IMAGE=... PORT=8001 timeout 45m bash scripts/mi300x/05_fp8_ab.sh
# Both arms use the token-ID option, so numbers are not comparable with session 1.
# Exit 45 = model or BF16 server unusable; 46 = FP8 server would not start (stop, no retry);
# 47 = a warm-up did not return valid token IDs.
set -u
RUN_ID="${RUN_ID:-c6_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="${OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/results/raw/mi300x_c6/$RUN_ID}"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out; need_image
ensure_container || exit 42
SERVER_START_BOX_MIN=10
export LOADGEN_EXTRA="--return-token-ids"
record_static_header
set_kv workload "C6: requests=$REQUESTS max_tokens=$MAX_TOKENS temperature=0 ignore_eos=true concurrencies='1 16' one run per launch, 3 launches per arm, prefix_caching=disabled, return_token_ids=true (NOT comparable with session 1)"
log "C6 start (FP8 vs BF16)"

in_ctr env PYTHONDONTWRITEBYTECODE=1 python3 "$SCRIPTS/download_model.py" verify --repo "$MODEL_7B_REPO" --revision "$MODEL_7B_REV" --out "$MODEL_7B_DIR" 2>&1 | with_header "$OUT/model_verify.txt"
{ ! grep -q '^FAIL' "$OUT/model_verify.txt" && grep -q '^OK' "$OUT/model_verify.txt"; } || { log "model hash check failed"; exit 45; }
# The prediction, before any server exists.
in_ctr python3 "$SCRIPTS/c6.py" predict --model-dir "$MODEL_7B_DIR" --header-kv "$(ctr_path "$OUT/header.kv")" \
  --out "$(ctr_path "$OUT/prediction_c6.json")" 2>&1 | tee -a "$OUT/session_log.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "prediction failed"; exit 1; }

finish_report() { python3 "$LIB_DIR/c6.py" report --dir "$OUT" --out "$OUT/c6_report.md" 2>&1 | tee -a "$OUT/session_log.txt"; }

for launch in 1 2 3; do
  for arm in bf16 fp8; do
    label="c6_${arm}_${launch}"; extra=""; [ "$arm" = fp8 ] && extra="--quantization fp8"
    log "C6 launch $label"
    if ! SERVE_EXTRA="$extra" launch_server "$label"; then
      cleanup_after_failure; finish_report
      if [ "$arm" = fp8 ]; then log "STOP: the FP8 server did not start (pre-registered stop rule: no retry)"; exit 46; fi
      log "STOP: the BF16 server did not start"; exit 45
    fi
    for c in 1 16; do
      loadgen_run "$label" "$c" warmup 0 $(( 2 * c > 16 ? 2 * c : 16 ))
      if ! grep -q '"valid": true' "$OUT/$label/warmup_c${c}.json" 2>/dev/null; then
        log "STOP: warm-up at concurrency $c was not valid (token IDs or requests)"; stop_server "$label"; finish_report; exit 47
      fi
    done
    for c in 1 16; do loadgen_run "$label" "$c" run 1 "$REQUESTS"; done
    stop_server "$label"
  done
done
finish_report
log "C6 done"
