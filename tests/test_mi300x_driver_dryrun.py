"""Dry run of scripts/mi300x/run_session.sh: the REAL driver, lib.sh and 99_wrapup.sh, copied into a temp tree
with FAKE step scripts (they only record that they ran, then exit with a chosen code) and stub `docker`,
`amd-smi`, `nvidia-smi` and `sleep` commands first on PATH. Laptop only: no docker, GPU or network is touched.

PROVES: the driver's control flow: a step that fails twice is skipped and logged while later steps still run;
exit 42 stops all remaining steps; step 2b is gated at exactly 150 minutes remaining.
DOES NOT PROVE: that any real step script works (none is run); anything about docker, ROCm or vLLM; time-outs
(the time boxes are hard-coded in run_session.sh and cannot be shortened by an environment variable, so no
time-out path is exercised); or that the stubs behave like the real tools.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "scripts" / "mi300x"
STEPS = {"00_inventory.sh": "0", "01_vllm_baseline.sh": "1", "02_aiter_ab.sh": "2",
         "03_engine_check.sh": "3", "04_power.sh": "4"}


def run_driver(tmp_path, exit_codes, budget_minutes):
    """Run the copied driver. exit_codes maps a step tag ('0'..'4') to the code its fake script returns."""
    scripts = tmp_path / "repo" / "scripts" / "mi300x"
    scripts.mkdir(parents=True)
    for name in ("run_session.sh", "lib.sh", "99_wrapup.sh"):  # unmodified copies of the real files
        shutil.copy(TOOLS / name, scripts / name)
    for name, tag in STEPS.items():
        (scripts / name).write_text(f'#!/usr/bin/env bash\necho "{tag} $*" >> "$OUT/ran.txt"\nexit {exit_codes.get(tag, 0)}\n')
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name in ("docker", "amd-smi", "nvidia-smi"):
        (stubs / name).write_text('#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "$STUB_LOG"\nexit 0\n')
    (stubs / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")  # the real helpers sleep a few seconds
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("REPO", "OUT", "CTR", "GPU", "RUN_ID")}
    env.update(PATH=f"{stubs}:{env['PATH']}", STUB_LOG=str(tmp_path / "stub.log"), IMAGE="stub/image:test",
               RUN_ID="dry", SESSION_BUDGET_MIN=str(budget_minutes))
    done = subprocess.run(["bash", str(scripts / "run_session.sh")], env=env, capture_output=True, text=True, timeout=60)
    out = tmp_path / "repo" / "results" / "raw" / "mi300x" / "dry"
    ran = [line.strip() for line in (out / "ran.txt").read_text().splitlines()] if (out / "ran.txt").exists() else []
    skipped = (out / "skipped_steps.txt").read_text() if (out / "skipped_steps.txt").exists() else ""
    log = (out / "session_log.txt").read_text()
    return done, ran, skipped, log, tmp_path / "repo" / "results" / "raw" / "mi300x_session1_dry.tar.gz"


def test_a_step_that_fails_twice_is_skipped_and_logged_and_later_steps_still_run(tmp_path):
    done, ran, skipped, log, tarball = run_driver(tmp_path, {"3": 1}, budget_minutes=300)
    assert ran == ["0", "1", "2", "2 --reverse", "3", "3", "4"]  # step 3 tried exactly twice, step 4 still ran
    assert skipped.strip() == "3 engine check: skipped after two failures (exit code 1)"
    assert "STEP 3 engine check attempt 1 failed: exit code 1" in log and "attempt 2 failed" in log
    assert "STEP 4 power ok" in log
    assert tarball.exists()  # the real 99_wrapup.sh ran and tarred the (fake) results
    assert "docker exec" in (tmp_path / "stub.log").read_text()  # cleanup and wrap-up went to the stub, not a real docker


def test_exit_code_42_stops_all_remaining_steps(tmp_path):
    done, ran, skipped, log, tarball = run_driver(tmp_path, {"0": 42}, budget_minutes=300)
    assert ran == ["0"]  # tried once (no retry on a stop-all code), nothing after it
    assert "0 inventory: stopped the session (exit 42)" in skipped and "STOP ALL: step 0 inventory exited 42" in log
    assert done.returncode == 42
    assert tarball.exists()  # the wrap-up still runs after a stop


@pytest.mark.parametrize("budget, step_2b_runs", [(300, True), (150, True), (149, False), (100, False)])
def test_step_2b_needs_at_least_150_minutes_remaining(tmp_path, budget, step_2b_runs):
    done, ran, skipped, log, tarball = run_driver(tmp_path, {}, budget_minutes=budget)
    assert ("2 --reverse" in ran) is step_2b_runs
    assert ran[:3] == ["0", "1", "2"] and ran[-2:] == ["3", "4"]  # the other steps are unaffected
    assert ("step 2b not started" in log) is not step_2b_runs
    assert skipped == ""  # skipping 2b for lack of time is a logged decision, not a failure


def test_a_clean_session_exits_zero(tmp_path):
    # Regression test: finish() used to end with a failed `[ -s skipped_steps.txt ]` test, so this exited 1.
    done, *_ = run_driver(tmp_path, {}, budget_minutes=300)
    assert done.returncode == 0


@pytest.mark.parametrize("extra", [(), ("VLLM_ROCM_USE_AITER=1",)], ids=["baseline", "with_env"])
def test_serve_command_listens_on_loopback_only(extra):
    # Calls the real compose_serve_cmd: the container uses host networking, so the API must not be public.
    script = f'source "{TOOLS}/lib.sh"; compose_serve_cmd {" ".join(extra)}; printf "%s" "$SERVE_CMD"'
    command = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.split()
    assert command.count("--host") == 1 and command[command.index("--host") + 1] == "127.0.0.1"


@pytest.mark.parametrize("rocm_smi, expected", [
    ("printf 'GPU[0]\\t\\t: Card Series: \\t\\tAMD Instinct MI300X VF\\n'", "AMD Instinct MI300X VF"),  # real output
    ("exit 1", "unknown (rocm-smi reported no Card Series)"),
], ids=["droplet_output", "rocm_smi_fails"])
def test_result_header_carries_the_host_gpu_name(tmp_path, rocm_smi, expected):
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in (("rocm-smi", rocm_smi), ("docker", "exit 0"), ("amd-smi", "exit 0")):
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "REPO": str(tmp_path), "OUT": str(tmp_path / "out"),
           "IMAGE": "stub/image:test", "RUN_ID": "t", "GPU": "0"}
    script = f'source "{TOOLS}/lib.sh"; init_out; record_static_header; header_lines'
    header = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    assert f"# gpu_name: {expected}\n" in header  # header_lines is what every result file starts with


def run_with_stubs(tmp_path, stub_bodies, script, extra_env=()):
    """Source the real lib.sh with stub commands first on PATH and run `script`. Returns (stdout, OUT folder)."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in {"sleep": "exit 0", **stub_bodies}.items():
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "REPO": str(tmp_path), "OUT": str(tmp_path / "out"),
           "IMAGE": "stub/image:test", "RUN_ID": "t", "GPU": "0", **dict(extra_env)}
    done = subprocess.run(["bash", "-c", f'source "{TOOLS}/lib.sh"; init_out; {script}'], env=env, capture_output=True,
                          text=True, check=True, timeout=60)
    return done.stdout, tmp_path / "out"


def test_every_launch_gets_the_same_loopback_variables_and_records_them(tmp_path):
    # The real launch_server, with a stub docker (so "ready" immediately): baseline, AITER on, AITER off.
    script = "launch_server base; launch_server on VLLM_ROCM_USE_AITER=1; launch_server off VLLM_ROCM_USE_AITER=0"
    _, out = run_with_stubs(tmp_path, {"docker": "exit 0"}, script)
    commands = {label: (out / f"serve_cmd_{label}.txt").read_text().split() for label in ("base", "on", "off")}
    for command in commands.values():
        assert "VLLM_HOST_IP=127.0.0.1" in command and "GLOO_SOCKET_IFNAME=lo" in command
    strip = lambda c: [part for part in c if not part.startswith("VLLM_ROCM_USE_AITER=")]
    assert strip(commands["base"]) == strip(commands["on"]) == strip(commands["off"])  # only AITER differs
    header = json.loads((out / "startup_off.json").read_text())["header"]  # what a result file records
    for key in ("serve_cmd", "serve_env"):
        assert "VLLM_HOST_IP=127.0.0.1" in header[key] and "GLOO_SOCKET_IFNAME=lo" in header[key]
    assert "VLLM_ROCM_USE_AITER=0" in header["serve_env"]


AMD_SMI_CRASH = """echo "AttributeError: 'Namespace' object has no attribute 'partition'" >&2; exit 1"""  # real, on the VF


def test_stop_server_reports_gpu_memory_with_rocm_smi(tmp_path):
    rocm = "printf 'GPU[0]\\t\\t: VRAM Total Used Memory (B): 299687936\\n'"  # real droplet line
    _, out = run_with_stubs(tmp_path, {"docker": "exit 0", "rocm-smi": rocm, "amd-smi": AMD_SMI_CRASH}, "stop_server x")
    log = (out / "session_log.txt").read_text()
    assert "VRAM Total Used Memory (B): 299687936" in log and "AttributeError" not in log


def test_prefix_caching_is_off_in_every_launch_and_the_header_says_why(tmp_path):
    script = ('compose_serve_cmd; echo "$SERVE_CMD"; compose_serve_cmd VLLM_ROCM_USE_AITER=1; echo "$SERVE_CMD"; '
              'record_static_header; header_lines')
    out, _ = run_with_stubs(tmp_path, {"docker": "exit 0", "rocm-smi": "exit 0", "amd-smi": "exit 0"}, script)
    commands = [line for line in out.splitlines() if " vllm serve " in line and not line.startswith("#")]
    assert len(commands) == 2 and all(line.split().count("--no-enable-prefix-caching") == 1 for line in commands)
    assert "prefix_caching=disabled(the fixed prompt set repeats)" in out


def vram_stub(tmp_path, readings):
    """A rocm-smi that returns the given used-byte readings in turn, repeating the last one."""
    (tmp_path / "readings").write_text("\n".join(str(r) for r in readings) + "\n")
    return (f'f="{tmp_path}/readings"; v=$(head -1 "$f"); [ "$(wc -l < "$f")" -gt 1 ] && sed -i 1d "$f"; '
            'printf "GPU[0]\\t\\t: VRAM Total Used Memory (B): %s\\n" "$v"')


@pytest.mark.parametrize("readings, expected", [
    ([299687936, 190788964352, 190788964352, 299687936], "GPU memory released after 'x': 299687936 B in use (299687936 B before launch), after 4 s"),
    ([299687936, 190788964352], "WARNING: GPU memory NOT released 120 s after stopping 'x': 190788964352 B"),
], ids=["waits_then_released", "never_released_is_a_warning_not_a_failure"])
def test_stop_server_waits_for_gpu_memory_release(tmp_path, readings, expected):
    stubs = {"docker": "exit 0", "rocm-smi": vram_stub(tmp_path, readings)}
    out_text, out = run_with_stubs(tmp_path, stubs, "launch_server x; stop_server x; echo STOP_RETURNED_$?")
    assert expected in (out / "session_log.txt").read_text()
    assert "STOP_RETURNED_0" in out_text  # never makes the step fail


def test_engine_check_headers_record_the_test_environment_versions(tmp_path):
    # The real 03_engine_check.sh with a stub docker: system Python reports transformers 5.15.0, the venv 5.24.1.
    docker = ('case "$*" in *"/venv/bin/python -") cat >/dev/null; echo transformers_version=5.24.1; echo numpy_version=2.5.5;; '
              '*"inspect -f"*) echo true;; *) exit 0;; esac')
    (tmp_path / "requirements.txt").write_text("torch==0+cpu\ntransformers==5.24.1\n")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "header.kv").write_text("commit=abc\ntransformers_version=5.15.0\n")
    _, out = run_with_stubs(tmp_path, {"docker": docker}, f'bash "{TOOLS}/03_engine_check.sh"')
    for name in ("engine_cuda_test.txt", "engine_default_tests.txt"):
        text = (out / name).read_text()
        assert "# transformers_version: 5.24.1\n" in text and "5.15.0" not in text and "# test_environment: venv" in text
        assert "# commit: abc\n" in text
    assert "transformers_version=5.15.0" in (out / "header.kv").read_text()  # other steps keep the container's


C6_DOCKER = r'''case "$*" in
  *"inspect -f"*) echo true;;
  *"download_model.py verify"*) echo "OK shard";;
  *loadgen.py*) out=$(echo "$*" | sed -n 's/.*--out \([^ ]*\).*/\1/p'); out="$REPO${out#/work}"; mkdir -p "$(dirname "$out")"; echo '{"valid": true}' > "$out";;
  *urllib.request*|*"kill -0"*) if [ "${FAIL_FP8:-0}" = 1 ] && grep -q "quantization fp8" "$OUT/header.kv"; then exit 1; fi;;
  *) exit 0;;
esac'''


@pytest.mark.parametrize("fail_fp8, code, launched", [
    ("0", 0, ["bf16_1", "fp8_1", "bf16_2", "fp8_2", "bf16_3", "fp8_3"]),
    ("1", 46, ["bf16_1", "fp8_1"]),  # stop rule: no retry, nothing after the failed FP8 launch
], ids=["six_alternating_launches", "fp8_fails_to_start"])
def test_c6_step_launch_order_and_stop_rule(tmp_path, fail_fp8, code, launched):
    stubs = {"docker": C6_DOCKER, "rocm-smi": "exit 0", "amd-smi": "exit 0"}
    stdout, out = run_with_stubs(tmp_path, stubs, f'bash "{TOOLS}/05_fp8_ab.sh"; echo EXIT=$?', {"FAIL_FP8": fail_fp8}.items())
    log = (out / "session_log.txt").read_text()
    assert f"EXIT={code}" in stdout
    assert [line.split("C6 launch c6_")[1] for line in log.splitlines() if "C6 launch c6_" in line] == launched
    commands = {name: (out / f"serve_cmd_c6_{name}.txt").read_text().split() for name in launched}
    assert commands["fp8_1"] == commands["bf16_1"] + ["--quantization", "fp8"]  # the only difference
    if fail_fp8 == "0":
        assert (out / "c6_fp8_3" / "run_c16_r1.json").exists()
