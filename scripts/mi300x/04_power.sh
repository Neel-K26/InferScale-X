#!/usr/bin/env bash
# Step 4: idle-power capture (GPU quiet, no server) and the final summary. The per-run power samples were
# already taken during steps 1 and 2 by power_sampler.py. C4 reports GROSS power (idle is NOT subtracted);
# the idle figure is shown only for context.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out
log "step 4 start (idle power, final summary)"
docker exec "$CTR" pkill -f -i vllm >/dev/null 2>&1 || true
sleep 5
set_kv serve_cmd "n/a (idle capture, no server)"; set_kv serve_env "n/a"
power_start power_idle.csv
sleep 120
power_stop
python3 - "$OUT/power_idle.csv" <<'PY' | with_header "$OUT/power_idle_summary.txt"
import csv, statistics, sys
rows = [r for r in csv.reader(l for l in open(sys.argv[1]) if not l.startswith("#")) if r and r[0] != "epoch_s" and len(r) > 1 and r[1]]
watts = [float(r[1]) for r in rows]
print(f"idle samples: {len(watts)}" + (f", mean {statistics.mean(watts):.1f} W, min {min(watts):.1f}, max {max(watts):.1f}" if watts else " (none parsed: check the sampler header)"))
PY
cat "$OUT/power_idle_summary.txt" | tail -n 1 | tee -a "$OUT/session_log.txt"
python3 "$LIB_DIR/summarize.py" --dir "$OUT" --out "$OUT/summary_final.md"
log "step 4 done"
