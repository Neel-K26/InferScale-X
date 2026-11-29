"""Download Qwen2.5-0.5B (about 1 GB) into the Hugging Face cache. Nothing else downloads it.

Run from the repo root:  HF_HUB_DISABLE_XET=1 .venv/bin/python -m scripts.download_qwen
"""

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download, try_to_load_from_cache

REPO = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
FILES = ["config.json", "generation_config.json", "model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
NEEDED_BYTES = 1_200_000_000


def local_snapshot() -> Path | None:
    """The cached snapshot folder if every file is present, else None. Never downloads."""
    paths = [try_to_load_from_cache(REPO, name, revision=REVISION) for name in FILES]
    if all(isinstance(path, str) for path in paths):
        return Path(paths[0]).parent
    return None


if __name__ == "__main__":
    if (cached := local_snapshot()) is not None:
        print(f"already downloaded: {cached}")
    else:
        free = shutil.disk_usage(Path.home()).free
        if free < NEEDED_BYTES:
            raise SystemExit(f"need {NEEDED_BYTES / 1e9:.1f} GB free, have {free / 1e9:.1f} GB")
        path = snapshot_download(REPO, revision=REVISION, allow_patterns=FILES)
        print(f"downloaded to: {path}")
