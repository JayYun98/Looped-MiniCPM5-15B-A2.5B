"""Download and verify the pinned public MiniCPM5 checkpoints and datasets."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from .data import GSM8K, MBPP
from .model import (
    BASE_ID, BASE_REVISION, BASE_WEIGHTS_SHA256,
    DRAFT_ID, DRAFT_REVISION, DRAFT_WEIGHTS_SHA256, sha256,
)

TARGET_FILES = (
    "model.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
)
DRAFT_FILES = ("model.safetensors", "config.json")


def pull(repo, revision, local, files, *, digest=None, repo_type="model"):
    snapshot_download(repo, revision=revision, repo_type=repo_type, local_dir=local,
                      allow_patterns=list(files), token=False)
    missing = [name for name in files if not (local / name).is_file()]
    if missing:
        raise ValueError(f"Missing pinned files in {repo}: {missing}")
    if digest is not None and sha256(local / "model.safetensors") != digest:
        raise ValueError(f"Pinned weight digest mismatch for {repo}")
    (local / ".upstream-revision").write_text(revision + "\n")
    print(f"{repo}@{revision} -> {local}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", choices=("all", "target", "draft", "data"), default="all")
    a = p.parse_args()
    if a.only in ("all", "target"):
        pull(BASE_ID, BASE_REVISION, a.out / "teacher", TARGET_FILES, digest=BASE_WEIGHTS_SHA256)
    if a.only in ("all", "draft"):
        pull(DRAFT_ID, DRAFT_REVISION, a.out / "draft", DRAFT_FILES, digest=DRAFT_WEIGHTS_SHA256)
    if a.only in ("all", "data"):
        for slug, (repo, revision, _), subset in (("gsm8k", GSM8K, "main"), ("mbpp", MBPP, "sanitized")):
            files = tuple(f"{subset}/{split}-00000-of-00001.parquet" for split in ("train", "test"))
            pull(repo, revision, a.out / "data" / slug, files, repo_type="dataset")


if __name__ == "__main__":
    main()
