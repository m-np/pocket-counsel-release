#!/usr/bin/env python3
"""Build the arXiv source folder for the paper (named preprint, comments removed).

Usage (from paper/, after `make preprint`):
    python3 -I ../scripts/paper_arxiv.py . arxiv_src

arXiv publishes the LaTeX source, so internal notes in % comments would be public. This copies
main.tex, sections/, tables/, figures/, refs.bib, acl.sty and acl_natbib.bst into OUT, removes
every comment from the .tex files (the % itself is kept at the end of a line that had code
before it, so line-end spacing does not change), makes main.tex build the preprint (named,
no line numbers), and copies preprint.bbl to main.bbl (arXiv does not run BibTeX).
"""
import re
import shutil
import sys
from pathlib import Path

COMMENT = re.compile(r"(?<!\\)%")
PREPRINT = "\\def\\preprintmode{}\n"
LEFT = re.compile(r"(?<!\\)%[^\n]")     # a % with comment text after it


def strip_comments(text):
    """Remove TeX comments. Comment-only lines go; code before a % keeps the %."""
    out = []
    for line in text.splitlines():
        m = COMMENT.search(line)
        if m is None:
            out.append(line)
        elif line[:m.start()].strip():
            out.append(line[:m.start() + 1])
    return "\n".join(out) + "\n"


def build(src, out):
    src, out = Path(src), Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ["sections", "tables", "figures"]:
        shutil.copytree(src / name, out / name, ignore=shutil.ignore_patterns("*.png"))
    for name in ["refs.bib", "acl.sty", "acl_natbib.bst"]:
        shutil.copy(src / name, out / name)
    shutil.copy(src / "preprint.bbl", out / "main.bbl")
    (out / "main.tex").write_text(PREPRINT + strip_comments((src / "main.tex").read_text()))
    for p in list((out / "sections").glob("*.tex")) + list((out / "tables").glob("*.tex")):
        p.write_text(strip_comments(p.read_text()))
    return out


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    out = build(argv[1], argv[2])
    left = [str(p) for p in out.rglob("*.tex") if LEFT.search(p.read_text())]
    if left:
        raise SystemExit(f"comments left in {left}")
    print(f"arXiv source in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
