#!/usr/bin/env bash
# Step 0: disk check, background image pull, host inventory, container start, background 7B download,
# copy-bandwidth micro-benchmark. No installs. Exit codes: 42 container will not start, 43 no GPU visible,
# 44 not enough disk. 42/43/44 stop the whole session.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out; need_image
log "step 0 start; run $RUN_ID; output $OUT"

disk_check || exit 44
start_pull_bg                                   # the very first action, so it overlaps the inventory

# ---- host inventory (read-only commands; failures are recorded, not fatal) ----
host_body="$OUT/inventory_host.tmp"
{
  echo "## date";            date -u
  echo "## uname";           uname -a
  echo "## os-release";      cat /etc/os-release 2>&1
  echo "## cpu / memory";    lscpu 2>&1 | head -20; free -h 2>&1
  echo "## disk";            df -h "$REPO" 2>&1
  echo "## id / groups";     id 2>&1
  echo "## amd-smi version"; amd-smi version 2>&1
  echo "## amd-smi list";    amd-smi list 2>&1
  echo "## amd-smi static (asic, board, driver)"; amd-smi static -g "$GPU" 2>&1 | head -60
  echo "## amd-smi monitor / processes"; amd-smi monitor -g "$GPU" 2>&1 | head -10; amd-smi process -g "$GPU" 2>&1 | head -20
  echo "## rocm-smi";        rocm-smi --showproductname --showdriverversion --showmeminfo vram 2>&1 | head -40
  echo "## rocminfo (agents)"; rocminfo 2>&1 | grep -E 'Marketing Name|Name:.*gfx|Compute Unit' | head -20
  echo "## ROCm version";    cat /opt/rocm/.info/version 2>&1
  echo "## docker version";  docker --version 2>&1
  echo "## docker info";     docker info --format 'server={{.ServerVersion}} root={{.DockerRootDir}} runtimes={{json .Runtimes}} cgroup={{.CgroupVersion}}' 2>&1
  echo "## docker images";   docker images 2>&1 | head -20
  echo "## host python";     python3 -V 2>&1
} > "$host_body" 2>&1
gpu_lines="$(amd-smi list 2>/dev/null | grep -ci 'gpu' || true)"
log "host inventory done (amd-smi lists $gpu_lines GPU-looking lines; judged properly inside the container below)"

# ---- container ----
wait_pull || { log "image pull failed and no local copy of $IMAGE"; exit 42; }
start_container || { log "container would not start after two tries"; exit 42; }
record_static_header
ctr_py <<'PY' || { echo "no GPU visible inside the container"; exit 43; }
import sys, torch
ok = torch.cuda.is_available()
print("cuda_available", ok, "| torch", torch.__version__, "| hip", torch.version.hip,
      "| device", torch.cuda.get_device_name(0) if ok else None)
sys.exit(0 if ok else 3)
PY
[ $? -eq 0 ] || exit 43
{ cat "$host_body"; echo "## container: python/torch/vllm/ROCm"; grep -E '^(python_container|torch_version|torch_hip|vllm_version|transformers_version|huggingface_hub_version|rocm_container)=' "$OUT/header.kv"; } | with_header "$OUT/inventory.txt"
rm -f "$host_body"

# ---- 7B download in the background, then the bandwidth micro-benchmark (GPU idle: no server yet) ----
start_download_bg
log "bandwidth micro-benchmark (4 GiB copy, 20 timed repeats)"
in_ctr python3 "$SCRIPTS/microbench_bw.py" --out "$(ctr_path "$OUT/microbench_bw.json")" \
  --header-kv "$(ctr_path "$OUT/header.kv")" 2>&1 | tee -a "$OUT/session_log.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "micro-benchmark failed"; exit 1; }
log "step 0 done (download may still be running in the background)"
