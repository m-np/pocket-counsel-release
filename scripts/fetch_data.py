#!/usr/bin/env python3
"""Fetch the data from the HF dataset named in data_manifest.json into $PC_DATA, and check it.

Usage:
    python3 -I scripts/fetch_data.py fetch              # download, check, unzip XML, check XML
    python3 -I scripts/fetch_data.py check              # check files already in $PC_DATA
    python3 -I scripts/fetch_data.py push "MESSAGE"     # upload changes, then update the manifest
    python3 -I scripts/fetch_data.py manifest REVISION  # rewrite data_manifest.json for a revision

data_manifest.json pins the HF revision and the SHA-256 and size of every file.
Any mismatch stops the run.

XML: the T01 tree hash was made in the xml folder with
    find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum
under an en_US locale, where usc05A.xml sorts before usc05.xml. The manifest
stores the 58 files in that order with their hashes, so the check does not
depend on the locale of the machine it runs on.
fetch needs an HF token only for a private dataset; push (working data only) needs write access.
After push, commit data_manifest.json so the code pins the new data revision.
"""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_manifest.json"
REPO_ID = "Rzoro/pocket-counsel-data"
XML_ZIP = "raw/xml_uscAll@119-136.zip"
XML_TREE_SHA256 = "e528f62b64145a8de8c8ff00d9ff118b2d0e2bb2cebe644a2a507873b84eabf8"   # T01
PUSH_PATTERNS = ["README.md", "raw/*.zip", "sections/*", "index/*/*", "retrieval/*", "runs/*", "items/*", "finetune/*",
                 "t42/sections_all_t42.jsonl", "t42/items/test_t42_v1.jsonl"]   # prereg-t42-v1 runs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha256(listing):
    """Hash of sha256sum-style lines "<hash>  ./<name>" in the given order."""
    return hashlib.sha256("".join(f"{h}  ./{n}\n" for n, h in listing).encode()).hexdigest()


def t01_order(names):
    """en_US collation for these names: punctuation ignored, case folded."""
    return sorted(names, key=lambda n: (n.replace(".", "").lower(), n))


def data_dir():
    d = os.environ.get("PC_DATA")
    if not d:
        raise SystemExit("set PC_DATA to the data folder first (see README)")
    return Path(d)


def check_files(data, files):
    """Problems with the shipped files; empty if all match."""
    problems = []
    for rel, meta in sorted(files.items()):
        p = data / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif p.stat().st_size != meta["size"] or sha256(p) != meta["sha256"]:
            problems.append(f"hash or size differs: {rel}")
    return problems


def check_xml(data, listing):
    """Problems with xml/; empty if the listing reproduces T01 and every file matches it."""
    if tree_sha256(listing) != XML_TREE_SHA256:
        return ["manifest XML listing does not reproduce the T01 tree hash"]
    problems = []
    for name, h in listing:
        p = data / "xml" / name
        if not p.exists():
            problems.append(f"missing: xml/{name}")
        elif sha256(p) != h:
            problems.append(f"hash differs: xml/{name}")
    extra = {p.name for p in (data / "xml").glob("*")} - {n for n, _ in listing}
    problems += [f"unexpected file: xml/{n}" for n in sorted(extra)]
    return problems


def unzip_xml(data):
    out = data / "xml"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data / XML_ZIP) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if name.endswith(".xml") and not (out / name).exists():
                (out / name).write_bytes(z.read(info))


def manifest_files(data, shipped, old):
    """Hash and size of every shipped file. A file uploaded from another machine (for example the
    frontier logs from the laptop, while the GPU pushes) keeps its entry from the current manifest."""
    files = {}
    for rel in sorted(shipped):
        p = data / rel
        if p.exists():
            files[rel] = {"sha256": sha256(p), "size": p.stat().st_size}
        elif rel in old:
            files[rel] = old[rel]
        else:
            raise SystemExit(f"{rel} is on HF but neither here nor in {MANIFEST.name}; manifest not written")
    return files


def write_manifest(data, revision):
    from huggingface_hub import HfApi
    shipped = set(HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=revision))
    old = json.loads(MANIFEST.read_text())["files"] if MANIFEST.exists() else {}
    files = manifest_files(data, shipped - {".gitattributes"}, old)
    listing = [[n, sha256(data / "xml" / n)]
               for n in t01_order(p.name for p in (data / "xml").glob("*.xml"))]
    if tree_sha256(listing) != XML_TREE_SHA256:
        raise SystemExit("local XML does not reproduce the T01 tree hash; manifest not written")
    MANIFEST.write_text(json.dumps({
        "repo_id": REPO_ID, "repo_type": "dataset", "revision": revision, "files": files,
        "xml": {"from": XML_ZIP, "tree_sha256": XML_TREE_SHA256, "files": listing},
    }, indent=2) + "\n")
    return files, listing


def push(data, message):
    """Upload the working folders to the private dataset, then pin the new revision."""
    from huggingface_hub import HfApi
    api = HfApi()
    if api.dataset_info(REPO_ID).private is not True:
        raise SystemExit(f"{REPO_ID} is not private; refusing to upload")
    commit = api.upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path=str(data),
                               allow_patterns=PUSH_PATTERNS, commit_message=message)
    write_manifest(data, commit.oid)
    return commit.oid


def main(argv):
    if len(argv) < 2 or argv[1] not in ("fetch", "check", "manifest", "push"):
        print(__doc__)
        return 2
    data = data_dir()
    if argv[1] == "push":
        print(f"pushed revision {push(data, argv[2])}; now commit {MANIFEST.name}")
        return 0
    if argv[1] == "manifest":
        files, listing = write_manifest(data, argv[2])
        print(f"wrote {MANIFEST.name}: {len(files)} files, {len(listing)} XML, revision {argv[2]}")
        return 0
    m = json.loads(MANIFEST.read_text())
    if argv[1] == "fetch":
        from huggingface_hub import snapshot_download
        snapshot_download(m["repo_id"], repo_type="dataset", revision=m["revision"],
                          local_dir=data, allow_patterns=list(m["files"]))
    problems = check_files(data, m["files"])
    if not problems and argv[1] == "fetch":
        unzip_xml(data)
    has_xml = (data / "xml").exists()
    if not problems and has_xml:
        problems = check_xml(data, m["xml"]["files"])
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s): data does not match {MANIFEST.name}")
    print(f"ok: {len(m['files'])} files match HF revision {m['revision'][:12]}"
          + (f"; {len(m['xml']['files'])} XML files match the T01 tree hash" if has_xml else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
