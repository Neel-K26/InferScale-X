"""Sample GPU power to CSV until SIGTERM. Runs on the HOST (needs amd-smi or rocm-smi there).

Output: '# key: value' header lines (commit, serve command, image digest, ...), then 'epoch_s,watts,source_key'.
Each sample calls the tool once, so the real interval is the tool's run time plus --interval.
ASSUMES: `amd-smi metric -g N --power --json` works (fallback: `rocm-smi -d N --showpower --json`)
and some key containing 'power' holds watts. The first raw reply is copied into the header so the
parsing can be checked by eye. If no number can be parsed, watts is left empty.
STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import json
import re
import signal
import subprocess
import time

from common import comment_lines, read_header

COMMANDS = [["amd-smi", "metric", "-g", "{gpu}", "--power", "--json"],
            ["rocm-smi", "-d", "{gpu}", "--showpower", "--json"]]
SPECIFIC = re.compile(r"socket_power", re.I)  # also matches average_/current_socket_power
GENERIC = re.compile(r"power", re.I)          # fallback only: it also matches fields such as power_cap


def find_watts(node):
    """Watts from the first key naming socket power; else from the first key containing 'power'."""
    return _find(node, "", SPECIFIC) or _find(node, "", GENERIC)


def _find(node, path, key):
    """First numeric value under a key matching `key`. Handles {'value': x, 'unit': 'W'} and plain strings."""
    if isinstance(node, dict):
        if "value" in node and key.search(path.split("/")[-1] or ""):
            try:
                return float(node["value"]), path
            except (TypeError, ValueError):
                pass
        for name, value in node.items():
            found = _find(value, f"{path}/{name}", key)
            if found:
                return found
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found = _find(value, f"{path}/{index}", key)
            if found:
                return found
    elif key.search(path.split("/")[-1] or ""):
        match = re.search(r"-?\d+(?:\.\d+)?", str(node))
        if match:
            return float(match.group()), path
    return None


def sample(command):
    reply = subprocess.run(command, capture_output=True, text=True, timeout=20).stdout
    return reply, find_watts(json.loads(reply))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--header-kv", required=True)
    args = parser.parse_args()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))

    chosen, first_reply = None, ""
    for template in COMMANDS:
        command = [part.format(gpu=args.gpu) for part in template]
        try:
            first_reply, found = sample(command)
            chosen = command
            if found:
                break
        except Exception:
            continue
    header = read_header(args.header_kv)
    header["power_command"] = " ".join(chosen) if chosen else "none worked"
    header["first_raw_sample"] = " ".join(first_reply.split())[:1500]
    with open(args.out, "w") as f:
        f.write("\n".join(comment_lines(header)) + "\nepoch_s,watts,source_key\n")
        while not stop and chosen:
            started = time.time()
            try:
                _, found = sample(chosen)
            except Exception:
                found = None
            f.write(f"{time.time():.3f},{found[0] if found else ''},{found[1] if found else ''}\n")
            f.flush()
            time.sleep(max(0.0, args.interval - (time.time() - started)))


if __name__ == "__main__":
    main()
