"""Download or verify a pinned Hugging Face model snapshot, run inside the container.

  download_model.py download --repo R --revision SHA --out DIR [--done-marker FILE]
  download_model.py verify   --repo R --revision SHA --out DIR   (SHA-256 of every *.safetensors)

Only the files vLLM needs. Verification compares against the hashes Hugging Face publishes for the
pinned revision. ASSUMES: huggingface_hub is installed in the image and the Hub is reachable.
STATUS: syntax-checked only. Not run on a real box yet.
"""

import argparse
import glob
import hashlib
import os
import sys

from huggingface_hub import HfApi, snapshot_download

PATTERNS = ["*.safetensors", "*.json", "merges.txt", "vocab.json", "LICENSE"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(repo, revision, out):
    api = HfApi()
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "*.safetensors")))
    if not names:
        print("FAIL: no *.safetensors files found")
        return False
    published = {i.path: i for i in api.get_paths_info(repo, names, revision=revision)}
    ok = True
    for name in names:
        info, actual = published[name], sha256(os.path.join(out, name))
        match = bool(info.lfs) and actual == info.lfs.sha256 and os.path.getsize(os.path.join(out, name)) == info.lfs.size
        ok &= match
        print(f"{'OK  ' if match else 'FAIL'} {name} sha256 {actual} published {info.lfs.sha256 if info.lfs else None}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["download", "verify"])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--done-marker")
    args = parser.parse_args()
    if args.mode == "download":
        snapshot_download(args.repo, revision=args.revision, local_dir=args.out, allow_patterns=PATTERNS)
        if args.done_marker:
            open(args.done_marker, "w").write("done\n")
        print("download finished:", args.out)
        return 0
    return 0 if verify(args.repo, args.revision, args.out) else 1


if __name__ == "__main__":
    sys.exit(main())
