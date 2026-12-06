#!/usr/bin/env python3
"""Export the public release repo (m-np/pocket-counsel-release) into a local folder.

Usage:
    python3 -I scripts/export_public.py OUT_DIR [--commit]

Copies every git-tracked file that matches a decided PUBLIC_FILES line (lines marked
"?" are skipped until decided; lines marked "!" exclude a path inside a listed folder). Nothing under private/ is ever copied. With --commit it
runs `git init` in OUT_DIR and makes one commit, so the public history starts fresh.
It never pushes. OUT_DIR must not exist yet.

Files under release_overrides/ are copied to the same path at the root of OUT_DIR, replacing
the working version: the public README.md and the data_manifest.json that pins the public
dataset. The release_overrides/ folder itself is not exported.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = "release_overrides/"


def parse_public_files(text):
    """(decided, undecided, excluded) path lists from PUBLIC_FILES text."""
    decided, undecided, excluded = [], [], []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("?"):
            undecided.append(line[1:].strip())
        elif line.startswith("!"):
            excluded.append(line[1:].strip())
        else:
            decided.append(line)
    return decided, undecided, excluded


def matches(path, entries):
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in entries)


def select(tracked, decided, excluded=()):
    """Tracked files to export: matching a decided entry and no exclusion, never private/."""
    return sorted(f for f in tracked if not f.startswith("private/") and matches(f, decided)
                  and not matches(f, excluded))


def tracked_files(root):
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return [f for f in out.stdout.decode().split("\0") if f]


PAPER_PDF = "pocket-counsel.pdf"   # the named preprint, built by `cd paper && make release-pdf`


def last_commit_time(root, path):
    out = subprocess.run(["git", "log", "-1", "--format=%ct", "--", path], cwd=root,
                         capture_output=True, text=True, check=True).stdout.strip()
    return int(out) if out else 0


def check_paper_pdf(root, files):
    """The public repo carries the paper PDF; refuse to export one older than the paper source."""
    if PAPER_PDF not in files:
        return
    if last_commit_time(root, "paper/") > last_commit_time(root, PAPER_PDF):
        raise SystemExit(f"paper/ changed after {PAPER_PDF} was committed: "
                         "run `cd paper && make release-pdf` and commit the PDF first")


def export(out_dir, commit=False, root=ROOT):
    out = Path(out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    decided, undecided, excluded = parse_public_files((root / "PUBLIC_FILES").read_text())
    files = select(tracked_files(root), decided, excluded)
    tracked = tracked_files(root)
    overrides = {f[len(OVERRIDES):]: f for f in tracked if f.startswith(OVERRIDES)}
    files = sorted(set(files) | set(overrides))
    check_paper_pdf(root, files)
    for f in files:
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / overrides.get(f, f), dst)
    if commit:
        git = ["git", "-C", str(out)]
        subprocess.run(git + ["init", "-q", "-b", "main"], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["-c", "user.name=Mandar Narendra Parab",
                              "-c", "user.email=mandar4tech@gmail.com",
                              "commit", "-q", "-m", "Pocket Counsel: public release"], check=True)
    return files, undecided


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    files, undecided = export(argv[1], commit="--commit" in argv)
    print(f"exported {len(files)} files to {argv[1]}")
    if undecided:
        print("not exported (undecided in PUBLIC_FILES):", ", ".join(undecided))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
