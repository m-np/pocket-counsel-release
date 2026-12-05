#!/usr/bin/env python3
"""Scan an exported folder for things that must not be published.

Usage:
    python3 -I scripts/scan_public.py DIR

Flags: tokens and keys, email addresses other than the author's public one, home-directory
and machine paths, IP addresses, cloud-instance details, and large files. Prints one line
per finding and exits 1 if there are any. A finding is a prompt to look, not proof of a leak.
"""
import re
import sys
from pathlib import Path

ALLOWED_EMAILS = {"mandar4tech@gmail.com", "noreply@anthropic.com"}
PATTERNS = {
    "hf-token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "openai-key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{10,}"),
    "aws-key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "home-path": re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|C:\\\\Users"),
    "ipv4": re.compile(r"\b(?!0\.0\.0\.0|127\.0\.0\.1)(?:\d{1,3}\.){3}\d{1,3}\b"),
    "instance": re.compile(r"(?i)\btnr\b|thunder[- ]?compute instance id|instance[_ -]id"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}
MAX_BYTES = 5_000_000


def scan_text(text):
    """(kind, match) pairs found in one file's text."""
    out = []
    for kind, pat in PATTERNS.items():
        for m in pat.finditer(text):
            s = m.group(0)
            if kind == "email" and s in ALLOWED_EMAILS:
                continue
            if kind == "ipv4" and not all(int(p) <= 255 for p in s.split(".")):
                continue
            out.append((kind, s))
    return out


def scan_dir(root):
    root = Path(root)
    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.relative_to(root).parts:
            continue
        rel = p.relative_to(root).as_posix()
        if p.stat().st_size > MAX_BYTES:
            findings.append((rel, "large-file", f"{p.stat().st_size} bytes"))
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, s in scan_text(line):
                findings.append((f"{rel}:{lineno}", kind, s))
    return findings


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    findings = scan_dir(argv[1])
    for where, kind, s in findings:
        print(f"{kind}\t{where}\t{s[:80]}")
    print(f"{len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
