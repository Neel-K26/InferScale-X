#!/usr/bin/env bash
# Step 2: AITER on/off on the same sweep. The exact variable is VLLM_ROCM_USE_AITER (=1 / =0), recorded in
# every file header (serve_env). ASSUMES this variable exists in the installed vLLM: see aiter_env_info.txt.
# Default order: ON then OFF, concurrency 1 4 16 64. With --reverse (step 2b, order check): OFF then ON,
# concurrency 1 and 16 only. Exit 45 = server would not start.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out; need_image
ensure_container || exit 42

if [ "${1:-}" = "--reverse" ]; then
  prefix=aiter_rev_; order="0 1"; concs="1 16"; summary=aiter_rev_summary.md
else
  prefix=aiter_; order="1 0"; concs="$CONCURRENCIES"; summary=aiter_summary.md
fi
log "step 2 start: prefix $prefix, AITER order '$order', concurrencies '$concs'"

for value in $order; do
  if [ "$value" = 1 ]; then label="${prefix}on"; else label="${prefix}off"; fi
  launch_server "$label" "VLLM_ROCM_USE_AITER=$value" || { cleanup_after_failure; exit 45; }
  # Evidence of what actually ran: lines that mention AITER or the attention backend.
  grep -iE 'aiter|attention.*backend|backend.*attention' "$OUT/server_${label}.log" 2>/dev/null | with_header "$OUT/aiter_log_lines_${label}.txt"
  power_start "power_${label}.csv"
  run_sweep "$label" $concs
  power_stop
  stop_server "$label"
done
summarize "$summary" "${prefix}on" "${prefix}off"
log "step 2 done"
