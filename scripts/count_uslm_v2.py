#!/usr/bin/env python3
"""T01 helper: profile US Code USLM XML files to decide the study corpus.

Usage:
    python3 -I count_uslm.py DIR_OR_FILE [DIR_OR_FILE ...] > profile.tsv

Input: usc*.xml files from an OLRC release point (one file per title).
Output: one TSV row per title, then a TOTAL row, plus threshold flags.
Streams each file, so large titles do not exhaust memory.
Heuristics are approximate. Check 20 sections by hand (task T04).
"""
import re
import sys
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

MIN_CHAPTERS_TOTAL = 40      # split units needed (spec section 2)
MIN_SECTIONS, MAX_SECTIONS = 1500, 5000

INACTIVE = re.compile(r"^\s*\[?\s*(repealed|omitted|transferred|reserved|"
                      r"renumbered|expired)", re.I)
NUMERIC_SLOT = re.compile(
    r"\$\s?\d[\d,]*|\b\d+\s+(?:calendar\s+)?(?:days?|months?|years?)\b", re.I)
EXCEPTION = re.compile(r"\b(except as provided|unless|notwithstanding|"
                       r"provided that|does not apply)\b", re.I)


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


SKIP_TEXT = {"notes", "note", "sourceCredit", "quotedContent", "toc"}
QUOTE_CONTEXT = {"quotedContent", "note", "notes"}


def body_text(el):
    """Text of a section without statutory notes, source credits, or quotes."""
    parts = []

    def walk(e):
        if e.text:
            parts.append(e.text)
        for c in e:
            if local(c.tag) not in SKIP_TEXT:
                walk(c)
            if c.tail:
                parts.append(c.tail)

    walk(el)
    return " ".join("".join(parts).split())


def real_id(el):
    return el.get("identifier", "").startswith("/us/usc/")


def profile_file(path):
    chapters = 0
    sections = []
    quote_depth = 0
    for event, el in ET.iterparse(path, events=("start", "end")):
        name = local(el.tag)
        if event == "start":
            if name in QUOTE_CONTEXT:
                quote_depth += 1
            elif name == "chapter" and quote_depth == 0 and real_id(el):
                chapters += 1
            continue
        if name in QUOTE_CONTEXT:
            quote_depth -= 1
            continue
        if name != "section" or quote_depth > 0 or not real_id(el):
            continue
        heading = ""
        for child in el:
            if local(child.tag) == "heading":
                heading = "".join(child.itertext()).strip()
                break
        text = body_text(el)
        status = el.get("status", "")
        inactive = bool(status) or bool(INACTIVE.match(heading))
        refs = [r.get("href", "") for r in el.iter()
                if local(r.tag) == "ref"
                and r.get("href", "").startswith("/us/usc/")]
        sections.append({
            "inactive": inactive,
            "definition": "definition" in heading.lower(),
            "has_ref": bool(refs),
            "numeric": bool(NUMERIC_SLOT.search(text)),
            "exception": bool(EXCEPTION.search(text)),
            "chars": len(text),
        })
        el.clear()
    return chapters, sections


def summarize(label, chapters, secs):
    active = [s for s in secs if not s["inactive"]]
    n = max(len(active), 1)
    return {
        "title": label,
        "chapters": chapters,
        "sections": len(secs),
        "active": len(active),
        "inactive": len(secs) - len(active),
        "definition": sum(s["definition"] for s in active),
        "pct_xref": round(100 * sum(s["has_ref"] for s in active) / n, 1),
        "pct_numeric": round(100 * sum(s["numeric"] for s in active) / n, 1),
        "pct_exception": round(100 * sum(s["exception"] for s in active) / n, 1),
        "median_chars": int(median([s["chars"] for s in active])) if active else 0,
    }


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    files = []
    for arg in argv[1:]:
        p = Path(arg)
        files += sorted(p.glob("usc*.xml")) if p.is_dir() else [p]
    rows, all_secs, all_ch = [], [], 0
    for f in files:
        ch, secs = profile_file(f)
        rows.append(summarize(f.stem, ch, secs))
        all_secs += secs
        all_ch += ch
    rows.append(summarize("TOTAL", all_ch, all_secs))
    cols = list(rows[0])
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    t = rows[-1]
    print(f"# chapters >= {MIN_CHAPTERS_TOTAL}: {t['chapters'] >= MIN_CHAPTERS_TOTAL}",
          file=sys.stderr)
    print(f"# active sections in [{MIN_SECTIONS},{MAX_SECTIONS}]: "
          f"{MIN_SECTIONS <= t['active'] <= MAX_SECTIONS}", file=sys.stderr)
    print(f"# inactive sections present (needed for T5B): {t['inactive'] > 0}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
