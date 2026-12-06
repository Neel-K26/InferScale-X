#!/usr/bin/env bash
# Driver for MI300X session 1. Usage:  IMAGE=<the image you verified> bash scripts/mi300x/run_session.sh
# Order: 0 inventory, 1 vLLM baseline, 2 AITER on/off, [2b reversed replicate], 3 engine check, 4 power, 5 wrap-up.
# Time boxes (min): 40, 50, 70, 40, 40, 10, 10. A failure is a non-zero exit or a time-out. Each step gets
# two attempts; a second failure skips the step and is logged in skipped_steps.txt.
# Exit 42 (container will not start), 43 (no GPU visible), 44 (not enough disk) stop ALL remaining steps.
# If the baseline is skipped, steps 2 and 2b are skipped too (they need vLLM).
# Budget: 300 min. Step 2b starts only if at least 150 min remain (its 40, plus 60 for steps 3-5, plus 50 buffer).
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
export IMAGE RUN_ID OUT REPO
need_image
init_out
SESSION_BUDGET_MIN="${SESSION_BUDGET_MIN:-300}"
SESSION_START="$(date +%s)"
remaining_min() { echo $(( SESSION_BUDGET_MIN - ( $(date +%s) - SESSION_START ) / 60 )); }
log "session start; run $RUN_ID; budget $SESSION_BUDGET_MIN min; output $OUT"

finish() {
  cleanup_after_failure
  timeout 10m bash "$LIB_DIR/99_wrapup.sh" || log "wrap-up failed"
  log "session end; $(remaining_min) min of the budget left"
  [ -s "$OUT/skipped_steps.txt" ] && { echo "SKIPPED STEPS:"; cat "$OUT/skipped_steps.txt"; }
  return 0  # without this, a session with nothing skipped would exit 1 (the `[ -s ]` test above fails)
}

run_step() {  # name box_minutes command...   returns 0 ok, 1 skipped
  local name="$1" box="$2"; shift 2; local rc reason=""
  for attempt in 1 2; do
    log "STEP $name attempt $attempt (box $box min, $(remaining_min) min of the budget left)"
    timeout "${box}m" "$@"; rc=$?
    if [ "$rc" -eq 0 ]; then log "STEP $name ok"; return 0; fi
    case "$rc" in
      42|43|44) log "STOP ALL: step $name exited $rc"; echo "$name: stopped the session (exit $rc)" >> "$OUT/skipped_steps.txt"; finish; exit "$rc" ;;
    esac
    reason="exit code $rc"; [ "$rc" -eq 124 ] && reason="time box of $box min exceeded"
    log "STEP $name attempt $attempt failed: $reason"
    cleanup_after_failure
  done
  echo "$name: skipped after two failures ($reason)" >> "$OUT/skipped_steps.txt"
  return 1
}

run_step "0 inventory"     40 bash "$LIB_DIR/00_inventory.sh"
run_step "1 vllm baseline" 50 bash "$LIB_DIR/01_vllm_baseline.sh"; baseline_ok=$?
if [ "$baseline_ok" -eq 0 ]; then
  run_step "2 aiter on/off" 70 bash "$LIB_DIR/02_aiter_ab.sh"; aiter_ok=$?
  if [ "$aiter_ok" -eq 0 ] && [ "$(remaining_min)" -ge 150 ]; then
    run_step "2b aiter reversed" 40 bash "$LIB_DIR/02_aiter_ab.sh" --reverse
  else
    log "step 2b not started (needs step 2 ok and at least 150 min left; now $(remaining_min))"
  fi
else
  echo "2 aiter on/off, 2b: skipped because the baseline was skipped (both need vLLM)" >> "$OUT/skipped_steps.txt"
fi
run_step "3 engine check" 40 bash "$LIB_DIR/03_engine_check.sh"
run_step "4 power"        10 bash "$LIB_DIR/04_power.sh"
finish
