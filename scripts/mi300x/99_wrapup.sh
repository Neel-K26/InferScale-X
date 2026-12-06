#!/usr/bin/env bash
# Step 5: fix file ownership, then tar results/raw for download. The cache (venv, weights, HF cache) is
# excluded. Leaves the container running. Nothing is deleted.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out
log "step 5 start (wrap-up)"
# Files created inside the container are owned by root; hand them to the current user.
docker exec "$CTR" chown -R "$(id -u):$(id -g)" "$CTR_REPO/results/raw" 2>/dev/null || log "chown skipped (container not available)"
[ -s "$OUT/skipped_steps.txt" ] && { log "skipped steps:"; cat "$OUT/skipped_steps.txt" | tee -a "$OUT/session_log.txt"; }
archive="$RAW/mi300x_session1_${RUN_ID}.tar.gz"
tar -C "$REPO" --exclude='results/raw/_cache' --exclude="results/raw/mi300x_session1_${RUN_ID}.tar.gz" \
    -czf "$archive" results/raw && log "wrote $archive ($(du -h "$archive" | cut -f1)); copy it back with scp or rsync"
echo "To remove the container later: docker rm -f $CTR   (not done here)"
