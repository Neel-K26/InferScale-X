#!/usr/bin/env bash
# Shared helpers for the MI300X session-1 scripts. SOURCE this file; do not run it.
# STATUS: checked with `bash -n` only. Nothing here has run on a real box yet.
# Everything is written under results/raw/ (the repo's git-ignored output folder).

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIB_DIR
REPO="${REPO:-$(cd "$LIB_DIR/../.." && pwd)}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RAW="$REPO/results/raw"
OUT="${OUT:-$RAW/mi300x/$RUN_ID}"
CACHE="$RAW/_cache"                       # venv, model weights, HF cache: excluded from the tarball
CTR="${CTR:-mi300x_s1}"                   # one persistent container for every step
GPU="${GPU:-0}"
PORT="${PORT:-8000}"
DOCKER_MIN_GB="${DOCKER_MIN_GB:-50}"      # ASSUMPTION: image size; check `docker images` on the box
CACHE_MIN_GB="${CACHE_MIN_GB:-25}"        # 15.2 GB 7B weights + 0.5B + venv + results
PULL_BOX_MIN="${PULL_BOX_MIN:-20}"
DOWNLOAD_WAIT_MIN="${DOWNLOAD_WAIT_MIN:-20}"
SERVER_START_BOX_MIN="${SERVER_START_BOX_MIN:-20}"
CONCURRENCIES="${CONCURRENCIES:-1 4 16 64}"
REPEATS="${REPEATS:-3}"
REQUESTS=128
MAX_TOKENS=128
SERVED_NAME="qwen7b"
MODEL_7B_REPO="Qwen/Qwen2.5-7B"
MODEL_7B_REV="d149729398750b98c0af14eb82c78cfe92750796"
CTR_REPO=/work                            # the repo is mounted here inside the container
MODEL_7B_DIR="$CTR_REPO/results/raw/_cache/models/qwen2.5-7b"
SCRIPTS="scripts/mi300x"                  # relative to /work inside the container
# Set on EVERY server launch, identical for all configurations. VLLM_HOST_IP keeps vLLM's internal rendezvous
# on loopback; GLOO_SOCKET_IFNAME stops Gloo resolving the hostname (this droplet's is "0" -> 0.0.0.0).
FIXED_SERVER_ENV=( HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo )

# ---------- logging and the header file ----------
init_out() { mkdir -p "$OUT" "$CACHE"; touch "$OUT/session_log.txt" "$OUT/header.kv"; }
log() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUT/session_log.txt"; }
ctr_path() { printf '%s' "$CTR_REPO${1#"$REPO"}"; }          # host path under the repo -> container path
need_image() {
  if [ -z "${IMAGE:-}" ]; then
    echo "IMAGE is not set. Set it to the vLLM ROCm image you verified on this box, e.g. IMAGE=<repo>:<tag>."
    echo "Images already present:"; docker images 2>&1 | head -20
    exit 2
  fi
}
# header.kv: one key=value per line. Every result file records commit, serve command and image digest from it.
set_kv() {  # key value [file]
  local key="$1" value="${2//$'\n'/ }" file="${3:-$OUT/header.kv}"
  grep -v "^${key}=" "$file" > "$file.tmp" 2>/dev/null || true
  printf '%s=%s\n' "$key" "$value" >> "$file.tmp"; mv "$file.tmp" "$file"
}
header_lines() { sed 's/^/# /; s/=/: /' "${1:-$OUT/header.kv}"; }   # first '=' only
with_header() { { header_lines; cat; } > "$1"; }               # body on stdin -> file with header on top
ctr_py() { docker exec -i -w "$CTR_REPO" "$CTR" python3 -; }   # python source on stdin, run in the container
in_ctr() { docker exec -w "$CTR_REPO" "$CTR" "$@"; }

die() { log "STOP ($1): $2"; exit "$1"; }          # exit codes: 42 container, 43 no GPU, 44 disk, 45 vLLM/model unusable

dump_aiter_env_info() {  # the exact AITER-related variables this vLLM build knows about, with their defaults
  ctr_py <<'PY' | with_header "$OUT/aiter_env_info.txt"
import importlib.util, os, re
spec = importlib.util.find_spec("vllm")
path = os.path.join(os.path.dirname(spec.origin), "envs.py") if spec and spec.origin else None
print("vllm envs.py:", path)
if path and os.path.exists(path):
    for number, line in enumerate(open(path), 1):
        if re.search(r"AITER", line):
            print(f"{number}: {line.rstrip()}")
else:
    print("envs.py not found")
PY
}

# ---------- step 0 helpers ----------
disk_check() {  # exit 44 if too little space for the image pull and the caches
  local root a b same
  root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)"; root="${root:-/var/lib/docker}"
  a="$(df --output=avail -BG "$root" 2>/dev/null | tail -1 | tr -dc 0-9)"
  b="$(df --output=avail -BG "$REPO" 2>/dev/null | tail -1 | tr -dc 0-9)"
  same=0; [ "$(df --output=source "$root" 2>/dev/null | tail -1)" = "$(df --output=source "$REPO" 2>/dev/null | tail -1)" ] && same=1
  log "free disk: docker root '$root' ${a:-unknown} GB; repo '$REPO' ${b:-unknown} GB (need $DOCKER_MIN_GB and $CACHE_MIN_GB GB; sum if the same filesystem: same=$same)"
  [ -n "$b" ] || { log "cannot read free space for the repo path"; return 1; }
  if [ -z "$a" ]; then
    [ "${ACK_DOCKER_DISK:-0}" = 1 ] || { log "cannot read free space under '$root' (permissions?). Check by hand, then re-run with ACK_DOCKER_DISK=1"; return 1; }
    [ "$b" -ge "$CACHE_MIN_GB" ] || { log "not enough disk for the caches"; return 1; }
  elif [ "$same" = 1 ]; then
    [ "$a" -ge $((DOCKER_MIN_GB + CACHE_MIN_GB)) ] || { log "not enough disk: $a GB free, need $((DOCKER_MIN_GB + CACHE_MIN_GB))"; return 1; }
  else
    [ "$a" -ge "$DOCKER_MIN_GB" ] && [ "$b" -ge "$CACHE_MIN_GB" ] || { log "not enough disk"; return 1; }
  fi
}
start_pull_bg() {  # docker pull in the background; status goes to $OUT/pull.status
  rm -f "$OUT/pull.status"; log "background: docker pull $IMAGE"
  ( s=$(date +%s); if docker pull "$IMAGE" > "$OUT/docker_pull.log" 2>&1; then r=ok; else r=fail; fi
    echo "$r $(( $(date +%s) - s ))" > "$OUT/pull.status" ) &
  PULL_PID=$!
}
wait_pull() {  # waits up to PULL_BOX_MIN; falls back to a local copy of the image if there is one
  local waited=0
  while [ ! -s "$OUT/pull.status" ] && [ "$waited" -lt $((PULL_BOX_MIN * 60)) ]; do sleep 5; waited=$((waited + 5)); done
  if [ ! -s "$OUT/pull.status" ]; then kill "$PULL_PID" 2>/dev/null; echo "timeout $waited" > "$OUT/pull.status"; fi
  log "docker pull result: $(cat "$OUT/pull.status") seconds"
  grep -q '^ok' "$OUT/pull.status" && return 0
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then log "pull did not succeed; using the image already on this box"; return 0; fi
  return 1
}
start_container() {  # two tries; ASSUMES these ROCm docker flags are valid on the box
  if [ "$(docker inspect -f '{{.State.Running}}' "$CTR" 2>/dev/null)" = true ]; then log "container $CTR already running"; return 0; fi
  docker rm "$CTR" >/dev/null 2>&1 || true            # only a stopped container of the same name
  for try in 1 2; do
    log "container start, try $try"
    if docker run -d --name "$CTR" --network host --ipc=host --shm-size 16g \
         --device=/dev/kfd --device=/dev/dri --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
         -v "$REPO":"$CTR_REPO" -w "$CTR_REPO" \
         -e HIP_VISIBLE_DEVICES="$GPU" -e HF_HOME="$CTR_REPO/results/raw/_cache/hf" -e HF_HUB_DISABLE_TELEMETRY=1 \
         --entrypoint sleep "$IMAGE" infinity > "$OUT/docker_run.log" 2>&1 && docker exec "$CTR" true; then
      log "container up"; return 0
    fi
    docker rm -f "$CTR" >/dev/null 2>&1 || true; sleep 5
  done
  return 1
}
ensure_container() { [ "$(docker inspect -f '{{.State.Running}}' "$CTR" 2>/dev/null)" = true ] || start_container; }

gpu_name() {  # from the HOST: inside the container the name comes back empty on the MI300X VF
  local name
  name="$(rocm-smi -d "$GPU" --showproductname 2>/dev/null | sed -n 's/.*Card Series:[[:space:]]*//p' | head -1 | sed 's/[[:space:]]*$//')"
  printf '%s' "${name:-unknown (rocm-smi reported no Card Series)}"
}
record_static_header() {  # commit, image digest, versions -> header.kv
  set_kv run_id "$RUN_ID"; set_kv host "$(hostname)"; set_kv kernel "$(uname -sr)"; set_kv gpu_index "$GPU"; set_kv gpu_name "$(gpu_name)"
  if git -C "$REPO" rev-parse HEAD >/dev/null 2>&1; then
    set_kv commit "$(git -C "$REPO" rev-parse HEAD)"; set_kv branch "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
    set_kv dirty_files "$(git -C "$REPO" status --porcelain | wc -l | tr -d ' ')"
  else
    set_kv commit "unknown (no .git in the repo copy)"; set_kv dirty_files unknown
  fi
  set_kv image_tag "$IMAGE"
  set_kv image_id "$(docker image inspect "$IMAGE" --format '{{.Id}}' 2>/dev/null || echo unknown)"
  set_kv image_repo_digests "$(docker image inspect "$IMAGE" --format '{{json .RepoDigests}}' 2>/dev/null || echo unknown)"
  set_kv amd_smi "$(amd-smi version 2>&1 | head -1)"
  set_kv prompts_sha256 "$(sha256sum "$LIB_DIR/prompts.txt" | cut -d' ' -f1)"
  set_kv workload "requests=$REQUESTS max_tokens=$MAX_TOKENS temperature=0 ignore_eos=true concurrencies='$CONCURRENCIES' repeats=$REPEATS prefix_caching=disabled(the fixed prompt set repeats)"
  set_kv serve_cmd "n/a (no server running at this point)"; set_kv serve_env "n/a"
  while IFS= read -r line; do set_kv "${line%%=*}" "${line#*=}"; done < <(ctr_py <<'PY'
import importlib, os, platform
def version(name):
    try:
        return importlib.import_module(name).__version__
    except Exception as error:
        return f"unavailable ({type(error).__name__})"
print("python_container=" + platform.python_version())
for name in ("torch", "vllm", "transformers", "huggingface_hub"):
    print(f"{name}_version=" + version(name))
try:
    import torch
    print("torch_hip=" + str(torch.version.hip))
except Exception:
    print("torch_hip=unavailable")
path = "/opt/rocm/.info/version"
print("rocm_container=" + (open(path).read().strip() if os.path.exists(path) else "unknown"))
PY
)
}

# ---------- model download (7B, in the container, in the background) ----------
start_download_bg() {
  log "background: download $MODEL_7B_REPO @ $MODEL_7B_REV"
  docker exec -d -w "$CTR_REPO" "$CTR" bash -c \
    "python3 $SCRIPTS/download_model.py download --repo $MODEL_7B_REPO --revision $MODEL_7B_REV --out $MODEL_7B_DIR --done-marker '$(ctr_path "$OUT")/download_7b.done' > '$(ctr_path "$OUT")/download_7b.log' 2>&1"
}
gate_download() {  # wait up to DOWNLOAD_WAIT_MIN, retry once (resumes), then verify SHA-256 against Hugging Face
  local waited=0
  while [ ! -e "$OUT/download_7b.done" ] && [ "$waited" -lt $((DOWNLOAD_WAIT_MIN * 60)) ]; do sleep 10; waited=$((waited + 10)); done
  if [ ! -e "$OUT/download_7b.done" ]; then
    log "download not finished after $DOWNLOAD_WAIT_MIN min; retrying once (resumes)"
    in_ctr python3 "$SCRIPTS/download_model.py" download --repo "$MODEL_7B_REPO" --revision "$MODEL_7B_REV" --out "$MODEL_7B_DIR" \
      --done-marker "$(ctr_path "$OUT")/download_7b.done" >> "$OUT/download_7b.log" 2>&1 || true
  fi
  [ -e "$OUT/download_7b.done" ] || { log "download failed twice"; return 1; }
  in_ctr python3 "$SCRIPTS/download_model.py" verify --repo "$MODEL_7B_REPO" --revision "$MODEL_7B_REV" --out "$MODEL_7B_DIR" 2>&1 | with_header "$OUT/model_verify.txt"
  ! grep -q '^FAIL' "$OUT/model_verify.txt" && grep -q '^OK' "$OUT/model_verify.txt"
}

# ---------- vLLM server ----------
vram_used() {  # bytes, from the HOST's rocm-smi (amd-smi crashes on the MI300X VF); empty if unreadable
  rocm-smi -d "$GPU" --showmeminfo vram 2>/dev/null | sed -n 's/.*VRAM Total Used Memory (B):[[:space:]]*//p' | head -1 | tr -dc 0-9
}
wait_vram_release() {  # label: wait until usage is back within 1 GB of its level before that launch (max 120 s)
  local before used="" tries=0
  before="$(cat "$OUT/vram_before_$1" 2>/dev/null)"
  if [ -z "$before" ]; then log "WARNING: no memory reading from before launch '$1'; cannot confirm GPU memory release"; return 0; fi
  while [ "$tries" -lt 60 ]; do
    used="$(vram_used)"
    if [ -n "$used" ] && [ "$used" -le $((before + 1000000000)) ]; then
      log "GPU memory released after '$1': $used B in use ($before B before launch), after $((tries * 2)) s of waiting"; return 0
    fi
    tries=$((tries + 1)); sleep 2
  done
  log "WARNING: GPU memory NOT released 120 s after stopping '$1': ${used:-unreadable} B in use ($before B before launch)"
}
compose_serve_cmd() {  # [VAR=value ...] -> SERVE_CMD, the one full command line used for every server launch
  local -a envs=( "$@" "${FIXED_SERVER_ENV[@]}" )
  # Prefix caching off: the fixed prompt set repeats, so cached prefixes would flatter later runs.
  # Loopback only: the container uses host networking, so any other address would expose an unauthenticated API.
  local -a serve=( vllm serve "$MODEL_7B_DIR" --served-model-name "$SERVED_NAME" --dtype bfloat16 --max-model-len 2048 --host 127.0.0.1 --port "$PORT" --seed 0 --no-enable-prefix-caching )
  # shellcheck disable=SC2206
  [ -n "${SERVE_EXTRA:-}" ] && serve+=( $SERVE_EXTRA )
  SERVE_CMD="env ${envs[*]} ${serve[*]}"
}
launch_server() {  # label [VAR=value ...]; 0 = ready, 1 = failed
  local label="$1"; shift
  local logf pidf; logf="$(ctr_path "$OUT/server_${label}.log")"; pidf="$(ctr_path "$OUT/server_${label}.pid")"
  compose_serve_cmd "$@"; local cmd="$SERVE_CMD"
  printf '%s\n' "$cmd" > "$OUT/serve_cmd_${label}.txt"
  set_kv serve_cmd "$cmd"; set_kv serve_env "this launch: ${*:-nothing extra (vLLM defaults)} | every launch: ${FIXED_SERVER_ENV[*]}"; set_kv server_label "$label"
  # The image may set its own VLLM_/ROCm variables; "defaults" means defaults of this image, so record them.
  set_kv container_env "$(docker exec "$CTR" env 2>/dev/null | grep -E '^(VLLM|HIP|ROCM|HSA|AITER|PYTORCH)' | sort | tr '\n' ' ')"
  local cold=true; [ -e "$OUT/.server_started_once" ] && cold=false; touch "$OUT/.server_started_once"
  vram_used > "$OUT/vram_before_$label"
  log "launching server '$label' (cold start: $cold): $cmd"
  local t0 now; t0=$(date +%s.%N)
  docker exec -d -w "$CTR_REPO" "$CTR" bash -c "echo \$\$ > '$pidf'; exec $cmd > '$logf' 2>&1"
  local deadline=$(( $(date +%s) + SERVER_START_BOX_MIN * 60 ))
  until docker exec "$CTR" python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=3)" >/dev/null 2>&1; do
    sleep 5
    if ! docker exec "$CTR" bash -c "kill -0 \$(cat '$pidf') 2>/dev/null"; then log "server process died; last log lines:"; tail -n 30 "$OUT/server_${label}.log" | tee -a "$OUT/session_log.txt"; return 1; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then log "server not ready after $SERVER_START_BOX_MIN min"; stop_server "$label"; return 1; fi
  done
  now=$(date +%s.%N)
  grep -iE 'aiter|attention backend|backend|compil|graph|took .* sec|warmup|cuda graph|cudagraph' "$OUT/server_${label}.log" > "$OUT/startup_${label}_lines.txt" 2>/dev/null || true
  python3 - "$OUT/startup_${label}.json" "$label" "$cold" "$(awk -v a="$now" -v b="$t0" 'BEGIN { printf "%.1f", a - b }')" "$OUT/header.kv" <<'PY'
import json, os, sys
sys.path.insert(0, os.environ["LIB_DIR"])
from common import read_header
out, label, cold, seconds, kv = sys.argv[1:6]
json.dump({"header": read_header(kv), "label": label, "cold_start": cold == "true", "seconds_to_ready": float(seconds),
           "note": "start-up and compile time; excluded from all throughput figures; log lines in startup_<label>_lines.txt"},
          open(out, "w"), indent=1)
PY
  log "server '$label' ready after $(awk -v a="$now" -v b="$t0" 'BEGIN { printf "%.1f", a - b }') s (logged separately; not in any throughput figure)"
}
stop_server() {
  local label="$1" pidf; pidf="$(ctr_path "$OUT/server_${label}.pid")"
  docker exec "$CTR" bash -c "p=\$(cat '$pidf' 2>/dev/null); [ -z \"\$p\" ] && exit 0; kill \$p 2>/dev/null; for i in \$(seq 1 60); do kill -0 \$p 2>/dev/null || exit 0; sleep 1; done; kill -9 \$p 2>/dev/null; exit 0" || true
  docker exec "$CTR" pkill -f -i vllm >/dev/null 2>&1 || true
  wait_vram_release "$label"   # before any next launch; a force-killed EngineCore is not a failure
  { echo "--- after stopping '$label' (check that GPU memory was released):"; rocm-smi -d "$GPU" --showmeminfo vram 2>&1 | head -20   # amd-smi crashes on the MI300X VF
    docker exec "$CTR" bash -c "ps -eo pid,args | grep -i [v]llm" 2>&1 | head -5; } >> "$OUT/session_log.txt" 2>&1
}

# ---------- load runs ----------
loadgen_run() {  # label concurrency kind repeat requests
  local label="$1" c="$2" kind="$3" rep="$4" n="$5" name; mkdir -p "$OUT/$label"
  if [ "$kind" = warmup ]; then name="warmup_c${c}.json"; else name="run_c${c}_r${rep}.json"; fi
  for attempt in 1 2; do   # a run with request errors is invalid; retry once, then keep it flagged
    in_ctr python3 "$SCRIPTS/loadgen.py" --port "$PORT" --model "$SERVED_NAME" --prompts "$SCRIPTS/prompts.txt" \
      --concurrency "$c" --requests "$n" --max-tokens "$MAX_TOKENS" --kind "$kind" --label "$label" --repeat "$rep" \
      --header-kv "$(ctr_path "$OUT/header.kv")" --out "$(ctr_path "$OUT/$label/$name")" ${LOADGEN_EXTRA:-} 2>&1 | tee -a "$OUT/session_log.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] && return 0
    log "run $label c=$c $kind r=$rep invalid (attempt $attempt)"
  done
  return 0
}
run_sweep() {  # label concurrency...   warm-up at each concurrency first, then REPEATS interleaved passes
  local label="$1"; shift; local c r
  for c in "$@"; do loadgen_run "$label" "$c" warmup 0 $(( 2 * c > 16 ? 2 * c : 16 )); done
  for r in $(seq 1 "$REPEATS"); do for c in "$@"; do loadgen_run "$label" "$c" run "$r" "$REQUESTS"; done; done
}
power_start() {  # csv file name under $OUT; sampler runs on the HOST
  python3 "$LIB_DIR/power_sampler.py" --out "$OUT/$1" --gpu "$GPU" --interval 1 --header-kv "$OUT/header.kv" > "$OUT/$1.sampler.log" 2>&1 &
  echo $! > "$OUT/sampler.pid"
}
power_stop() { [ -s "$OUT/sampler.pid" ] && kill "$(cat "$OUT/sampler.pid")" 2>/dev/null; sleep 2; rm -f "$OUT/sampler.pid"; }
cleanup_after_failure() { power_stop; docker exec "$CTR" pkill -f -i vllm >/dev/null 2>&1 || true; }
summarize() {  # out-file label...
  local dest="$1"; shift
  python3 "$LIB_DIR/summarize.py" --dir "$OUT" --out "$OUT/$dest" --labels "$@"
}
