#!/usr/bin/env bash
# Step 3: our engine on the GPU, inside the same container. A venv with --system-site-packages keeps the
# container's ROCm torch; requirements.txt is installed WITHOUT its torch==...+cpu line. Runs the default tests
# and the slow real-weights test for Qwen2.5-0.5B (BF16 and FP32) against Hugging Face (C1).
# Never edits engine code, tests or tolerances. Failures are reported as they are.
# STATUS: checked with `bash -n` only. Not run on a real box yet.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
init_out; need_image
ensure_container || exit 42
log "step 3 start (engine check)"
set_kv serve_cmd "n/a (engine check: no vLLM server)"; set_kv serve_env "n/a"

venv="$CTR_REPO/results/raw/_cache/venv"
grep -v '^torch==' "$REPO/requirements.txt" > "$OUT/requirements-rocm.txt"
if ! in_ctr test -x "$venv/bin/python"; then
  in_ctr python3 -m venv --system-site-packages "$venv" > "$OUT/engine_venv.log" 2>&1 || { log "venv creation failed"; exit 1; }
fi
in_ctr "$venv/bin/pip" install --no-cache-dir -r "$(ctr_path "$OUT/requirements-rocm.txt")" > "$OUT/engine_pip.log" 2>&1 \
  || { log "pip install of the pins failed (see engine_pip.log); not changing requirements.txt"; exit 1; }
in_ctr "$venv/bin/python" -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, 'cuda_available', torch.cuda.is_available())" 2>&1 | tee -a "$OUT/session_log.txt"

# The tests run in the venv, not in the container's system Python: their headers must show the venv's versions.
engine_header="$OUT/header_engine.kv"; cp "$OUT/header.kv" "$engine_header"
while IFS= read -r line; do set_kv "${line%%=*}" "${line#*=}" "$engine_header"; done < <(
  docker exec -i -w "$CTR_REPO" "$CTR" "$venv/bin/python" - <<'PY'
import importlib, platform
print("python_container=" + platform.python_version())
for name in ("torch", "transformers", "numpy", "huggingface_hub"):
    print(f"{name}_version=" + importlib.import_module(name).__version__)
import torch
print("torch_hip=" + str(torch.version.hip))
PY
)
set_kv test_environment "venv $venv (--system-site-packages): versions are the ones imported by that interpreter" "$engine_header"

env_args=( env "HF_HOME=$CTR_REPO/results/raw/_cache/hf" PYTHONDONTWRITEBYTECODE=1 )
log "downloading Qwen2.5-0.5B with the existing script (about 1 GB)"
in_ctr "${env_args[@]}" "$venv/bin/python" -m scripts.download_qwen > "$OUT/engine_download_05b.log" 2>&1 || { log "0.5B download failed"; exit 1; }

log "default tests (CPU, fast; the slow tests are deselected by pytest's own setting)"
{ header_lines "$engine_header"; in_ctr "${env_args[@]}" "$venv/bin/python" -m pytest tests -q -p no:cacheprovider 2>&1; } > "$OUT/engine_default_tests.txt"
log "default tests: $(tail -n 1 "$OUT/engine_default_tests.txt")"

log "slow real-weights test on the GPU (tests/test_qwen_cuda.py), BF16 and FP32"
{ header_lines "$engine_header"; in_ctr "${env_args[@]}" HF_HUB_OFFLINE=1 "$venv/bin/python" -m pytest tests/test_qwen_cuda.py -m slow -v -s -rs -p no:cacheprovider --durations=0 2>&1; } > "$OUT/engine_cuda_test.txt"
cp "$RAW/qwen_cuda_run.log" "$OUT/engine_cuda_progress.log" 2>/dev/null || true
log "GPU test: $(tail -n 1 "$OUT/engine_cuda_test.txt")"
grep -E 'PASSED|FAILED|SKIPPED|ERROR|max \|logit diff\|' "$OUT/engine_cuda_test.txt" | head -40 | tee -a "$OUT/session_log.txt"
log "step 3 done (pass or fail is reported as it is; exit status does not decide the session)"
exit 0
