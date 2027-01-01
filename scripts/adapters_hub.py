#!/usr/bin/env python3
"""Store trained LoRA adapters in a private HF model repo, and download them again.

Usage:
    python -I scripts/adapters_hub.py push ADAPTERS_DIR "MESSAGE"
    python -I scripts/adapters_hub.py fetch REVISION DEST_DIR NAME [NAME ...]
    python -I scripts/adapters_hub.py fetch-public MODEL_ID SEED DEST_DIR

fetch-public downloads one released main-sweep adapter (no token needed, except for the gated
repos, which need the base model's license accepted on Hugging Face) from the public repo
Rzoro/pocket-counsel-<model>-lora, seed folder s<SEED>, into DEST_DIR/s<SEED>/.

push uploads every run folder in ADAPTERS_DIR (e.g. lr-Falcon-H1-1.5B-Instruct-2e-4-s0):
its adapter/ folder and train_log.jsonl. It creates the repo as private if it does not
exist, and refuses to upload if the repo is public. It prints the new revision; record it
in docs/decisions.md so later runs pin it.

fetch downloads the named run folders (main sweep: m3/<job>) at that revision into DEST_DIR. To use one:
    python -I scripts/eval_lora.py MODEL_ID DEST_DIR/NAME/adapter ...
The base model comes from its pinned revision (adapters.MODEL_REVISIONS); the adapter
alone is not a model.
Needs an HF token: read access to fetch, write access to push.
"""
import sys
from pathlib import Path

REPO_ID = "Rzoro/pocket-counsel-adapters"


def push_patterns():
    return ["*/adapter/*", "*/train_log.jsonl"]


def fetch_patterns(names):
    if not names:
        raise ValueError("name at least one run folder")
    return [f"{n}/adapter/*" for n in names] + [f"{n}/train_log.jsonl" for n in names]


def push(folder, message):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=True)
    if api.model_info(REPO_ID).private is not True:
        raise SystemExit(f"{REPO_ID} is not private; refusing to upload")
    commit = api.upload_folder(repo_id=REPO_ID, repo_type="model", folder_path=folder,
                               allow_patterns=push_patterns(), commit_message=message)
    return commit.oid


def fetch(revision, dest, names):
    from huggingface_hub import snapshot_download
    out = snapshot_download(REPO_ID, repo_type="model", revision=revision, local_dir=dest,
                            allow_patterns=fetch_patterns(names))
    check_fetched(dest, names)
    return out


def check_fetched(dest, names):
    """snapshot_download succeeds even when no file matches, so check for the adapters."""
    missing = [n for n in names if not any((Path(dest) / n / "adapter").glob("*.safetensors"))]
    if missing:
        raise SystemExit(f"not in {REPO_ID} at this revision: {missing}")


def public_repo(model_id):
    """Public repo of a base model's main-sweep adapters (docs/decisions.md, Release scope)."""
    return f"Rzoro/pocket-counsel-{model_id.split('/', 1)[1].lower()}-lora"


def fetch_public(model_id, seed, dest):
    from huggingface_hub import snapshot_download
    return snapshot_download(public_repo(model_id), repo_type="model", local_dir=dest,
                             allow_patterns=[f"s{int(seed)}/*"])


def main(argv):
    if len(argv) >= 5 and argv[1] == "fetch-public":
        print("downloaded to", fetch_public(argv[2], argv[3], argv[4]))
        return 0
    if len(argv) >= 4 and argv[1] == "push":
        print(f"pushed {REPO_ID} revision {push(argv[2], argv[3])}")
        return 0
    if len(argv) >= 5 and argv[1] == "fetch":
        print("downloaded to", fetch(argv[2], argv[3], argv[4:]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
