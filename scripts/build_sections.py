#!/usr/bin/env python3
"""T04: parse USLM XML into a section table, one JSON line per section.

Usage:
    python3 -I scripts/build_sections.py [--drop-duplicates] OUT.jsonl usc15.xml [usc18.xml ...]

--drop-duplicates: a section ID used twice (the Code has a few duplicate numbers)
gets section_id null instead of stopping the build. Used only for the titles
outside the corpus (T5A sources); the corpus table must have none.

Row fields (spec section 6, plus extras):
    section_id     model-facing ID (D1), or null if not addressable
                   (range entries like "81...134", two-section entries)
    uslm_id        identifier attribute from the XML
    title          title number (int)
    unit_id        USLM identifier of the enclosing chapter (split unit)
    heading        section heading
    status         "active" or the USLM status (repealed, omitted, ...)
    is_definition  heading contains "definition"
    text           body text, one line per structural element; notes,
                   source credits, the table of contents, and footnote
                   markers are left out
    refs_out       section IDs (D1) cited in the body by <ref> tags, sorted,
                   self excluded; refs in notes are not counted
    refs_text      section IDs found only as plain text in the body (not in
                   refs_out), sorted, self excluded. Rules in text_refs().
                   Refs to a parsed title must exist in the table.
    n_chars        len(text)

Summary counts and the output SHA-256 go to stderr.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schemas import SECTION_ID, uslm_to_section_id  # noqa: E402

SKIP = {"notes", "note", "sourceCredit", "toc"}
OUTSIDE = {"notes", "note", "quotedContent"}   # sections inside these are not real
LEVEL = {"subsection", "paragraph", "subparagraph", "clause", "subclause",
         "item", "subitem", "subsubitem", "level"}
BLOCK = LEVEL | {"chapeau", "continuation", "proviso", "content", "p",
                 "tr", "table", "thead", "tbody"}
CELL = {"td", "th"}
REF_SECTION = re.compile(r"^(/us/usc/t\d+/s[^/]+)")

# Plain-text citations. NUM is a section number, SUBS its subsection labels.
NUM = r"\d+[A-Za-z]*(?:[-–]\d+[A-Za-z]*)*"
SUBS = r"(?:\([A-Za-z0-9]+\))*"
ITEM = rf"(?:{NUM}{SUBS}|\([A-Za-z0-9]+\){SUBS})"
SEP = r"(?:,\s*(?:and\s+|or\s+)?|\s+(?:and|or|through|to)\s+)"
SEC_LIST = re.compile(rf"\b[Ss]ections?\s+({ITEM}(?:{SEP}{ITEM})*)")
LIST_NUM = re.compile(rf"(?:^|{SEP})({NUM})")
OF_THIS_TITLE = re.compile(r"\s*of this title\b")
OF_TITLE = re.compile(r"\s*of title (\d+)\b")
OF_OTHER = re.compile(r"\s*of\b")
RANGE = re.compile(r"(\d+)-(\d+)")   # "9304-9308" is a range; "694-1" is a section
USC_CITE = re.compile(rf"\b(\d+)\s+U\.S\.C\.\s+({NUM})({SUBS})(\s+note\b)?")


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


class Renderer:
    """Turn a section body into lines of text and collect its <ref> targets."""

    def __init__(self):
        self.lines, self.buf, self.refs = [], [], set()
        self.after_num = False   # buffer ends with a level label, e.g. "(a) In general"
        self.only_num = False    # buffer is only level numbers, e.g. "(3)"

    def flush(self):
        line = " ".join("".join(self.buf).split()).strip(" |")
        if line:
            self.lines.append(line)
        self.buf = []
        self.after_num = self.only_num = False

    def walk(self, el, top=False):
        name = local(el.tag)
        if name in SKIP or (top is False and name == "section"):
            return
        if name == "ref" and el.get("class") == "footnoteRef":
            return   # footnote marker; the footnote itself sits in notes
        if name == "ref":
            m = REF_SECTION.match(el.get("href", ""))
            sid = uslm_to_section_id(m.group(1)) if m else None
            if sid:
                self.refs.add(sid)
        block = name in BLOCK
        keep = self.only_num if name in LEVEL else self.after_num
        if block and not keep:
            self.flush()
        if el.text and not top:
            self.buf.append(el.text)
            if el.text.strip() and name not in ("num", "heading"):
                self.after_num = self.only_num = False
        for child in el:
            if top and local(child.tag) in ("num", "heading"):
                if child.tail:
                    self.buf.append(child.tail)
                continue
            self.walk(child)
            if local(child.tag) in ("num", "heading"):
                self.buf.append(" ")
                self.only_num = local(child.tag) == "num" and (self.only_num or not self.after_num)
                self.after_num = True
            if child.tail:
                self.buf.append(child.tail)
                if child.tail.strip():
                    self.after_num = self.only_num = False
        if name in CELL:
            self.buf.append(" | ")
        if block:
            self.flush()


def text_refs(text, title, positive_law):
    """Section IDs cited as plain text.

    "section N ... of this title" -> this title; "of title T" -> title T;
    "of the/such/this Act ..." -> skipped (an Act's own section number);
    bare "section N" -> this title only in positive-law titles;
    "T U.S.C. N" -> title T, unless followed by "note".
    "N1–N2" with plain numbers and N2 at least as long as N1 is a range:
    only its endpoints are kept.
    """
    found = set()
    for m in SEC_LIST.finditer(text):
        rest = text[m.end():m.end() + 40]
        if OF_THIS_TITLE.match(rest):
            t = title
        elif t_m := OF_TITLE.match(rest):
            t = int(t_m.group(1))
        elif OF_OTHER.match(rest) or not positive_law:
            continue
        else:
            t = title
        found |= {f"{t} USC {n}" for n in LIST_NUM.findall(m.group(1))}
    for m in USC_CITE.finditer(text):
        if not m.group(4):
            found.add(f"{m.group(1)} USC {m.group(2)}")
    out = set()
    for sid in found:
        t, num = sid.replace("–", "-").split(" USC ")
        r = RANGE.fullmatch(num)
        for n in ((r.group(1), r.group(2)) if r and len(r.group(2)) >= len(r.group(1)) else (num,)):
            if SECTION_ID.match(f"{t} USC {n}"):
                out.add(f"{t} USC {n}")
    return out


def section_row(el, title, unit_id, positive_law):
    uslm_id = el.get("identifier")
    heading = next(("".join(c.itertext()).strip() for c in el
                    if local(c.tag) == "heading"), "")
    r = Renderer()
    r.walk(el, top=True)
    r.flush()
    sid = uslm_to_section_id(uslm_id)
    text = "\n".join(r.lines)
    plain = text_refs(text, title, positive_law) - r.refs - {sid}
    return {
        "section_id": sid,
        "uslm_id": uslm_id,
        "title": title,
        "unit_id": unit_id,
        "heading": heading,
        "status": el.get("status") or "active",
        "is_definition": "definition" in heading.lower(),
        "text": text,
        "refs_out": sorted(r.refs - {sid}),
        "refs_text": sorted(plain),
        "n_chars": len(text),
    }


def parse_file(path):
    rows, chapters, outside = [], [], 0
    title, positive_law = None, False
    for event, el in ET.iterparse(path, events=("start", "end")):
        name = local(el.tag)
        real = el.get("identifier", "").startswith("/us/usc/") and outside == 0
        if event == "start":
            if name in OUTSIDE:
                outside += 1
            elif name == "title" and real and title is None:
                title = int(re.match(r"/us/usc/t(\d+)", el.get("identifier")).group(1))
            elif name == "chapter" and real:
                chapters.append(el.get("identifier"))
            continue
        if name in OUTSIDE:
            outside -= 1
        elif name == "property" and el.get("role") == "is-positive-law":
            positive_law = (el.text or "").strip() == "yes"
        elif name == "chapter" and real and chapters and chapters[-1] == el.get("identifier"):
            chapters.pop()
        elif name == "section" and real:
            rows.append(section_row(el, title, chapters[-1] if chapters else None,
                                    positive_law))
            el.clear()
    return rows


def main(argv):
    drop = "--drop-duplicates" in argv
    argv = [a for a in argv if a != "--drop-duplicates"]
    if len(argv) < 3:
        print(__doc__)
        return 2
    out = Path(argv[1])
    rows = [row for f in argv[2:] for row in parse_file(f)]
    count = Counter(r["section_id"] for r in rows if r["section_id"])
    dup = sorted(i for i, n in count.items() if n > 1)
    if dup and not drop:
        raise SystemExit(f"duplicate section IDs: {dup[:10]}")
    for r in rows:
        if r["section_id"] in dup:
            r["section_id"] = None
    ids = [r["section_id"] for r in rows if r["section_id"]]
    known, parsed = set(ids), {r["title"] for r in rows}
    for r in rows:
        r["refs_text"] = [s for s in r["refs_text"]
                          if int(s.split()[0]) not in parsed or s in known]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    out.write_bytes(data)
    active = [r for r in rows if r["status"] == "active"]
    print(f"# rows: {len(rows)}  active: {len(active)}  "
          f"not addressable: {len(rows) - len(ids)}  "
          f"no unit: {sum(r['unit_id'] is None for r in rows)}  "
          f"empty active text: {sum(not r['text'] for r in active)}", file=sys.stderr)
    print(f"# sha256: {hashlib.sha256(data).hexdigest()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
