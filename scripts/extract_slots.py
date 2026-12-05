#!/usr/bin/env python3
"""M1: extract typed slot values from section text (spec section 6, step 2).

Usage:
    python3 -I scripts/extract_slots.py SECTIONS.jsonl SPLIT.json OUT.jsonl

Scans usable sections line by line, on normalized text. Patterns are narrow on purpose:
a missed value costs one item, a wrong value costs a wrong gold label. Each row has
the value, the matched span, and its line. distinct_in_section counts different
values of that slot in the section: T2 needs 1, or the question cannot name one
answer. Count-only patterns (extra_values) add values that make a section ambiguous
without becoming gold rows: a second fine by offender type, an aggravated prison maximum. OUT.jsonl holds corpus text, so it stays in $PC_DATA, outside the repo.

max_fine_usd is criminal fines only ("fined", "fine"). Civil penalties go to
amount_usd. lead lists the lead-in lines (ending in a dash or colon) that the
value's line sits under, outermost first: "after the earlier of—" belongs to
the question. Deadlines carry anchor (the event the period counts from, or
null), anchor_prep ("after", "before", ...) and fixed_date (the anchor is a calendar date or a date of enactment,
so the deadline has passed).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import normalize  # noqa: E402

N = r"(\d+(?:\.\d+)?)"
USD = rf"\${N}"
LIMIT = r"(?:not more than|not to exceed|not exceeding|of not more than|up to)"
GAP = r"[^.;$]{0,40}?"
UNIT = r"(?:calendar |business |full )?(day|month|year)s?"

DEADLINE = [re.compile(rf"\b(?:not later than|no later than|within) {N}[ -]{UNIT}\b"),
            re.compile(rf"\b(?:the|a) {N}-(?:calendar |business )?(day|month|year) period\b")]
FINE = re.compile(rf"\b(?:fined?){GAP}{LIMIT} {USD}(?![\d])")
CIVIL = re.compile(rf"\b(?:civil penalty|penalty){GAP}{LIMIT} {USD}(?![\d])")
PRISON_MAX = re.compile(rf"\bimprison(?:ed|ment){GAP}not (?:more than|exceeding) {N} years?\b")
PRISON_MIN = re.compile(rf"\bimprison(?:ed|ment){GAP}not less than {N} years?\b")
PRISON_LIFE = re.compile(r"\bimprison(?:ed|ment)[^.;]{0,50}?\bfor life\b")
ANY_USD = re.compile(rf"{USD}(?![\d])")
# Count-only patterns (decisions.md, M1 step 16): values that make a section ambiguous but
# are never used as gold. A second fine by offender type ("$100,000,000 if a corporation,
# or, if any other person, $1,000,000"; "$10,000,000 if an individual, or $20,000,000 if an
# organization") and an aggravated or other-wording prison maximum ("the maximum term of
# imprisonment shall be 10 years"; "a term of no more than 25 years").
FINE_ALT = re.compile(rf"^(?: if [^$.;]{{0,40}}?)?,? or,? (?:if [^$.;]{{0,40}}?,? )?{USD}(?![\d])")
PRISON_EXTRA = [re.compile(rf"\bmaximum term of imprisonment (?:shall be|is|of)(?: not more than)? {N} years?\b"),
                re.compile(rf"\bterm of (?:not|no) more than {N} years?\b")]
# A multiplied maximum ("imprisoned not more than 3 times the longest term"), 18 USC 506(b).
PRISON_TIMES = re.compile(rf"\b{N} times the (?:maximum|longest) term of imprisonment\b")
LABEL = re.compile(r"^((?:\([A-Za-z0-9]+\) ?)+)")
ONE_LABEL = re.compile(r"\(([A-Za-z0-9]+)\)")
LEAD_END = re.compile(r"[—:-]\s*$")
ANCHOR = re.compile(r"^\s*,?\s*(after|from|following|of|before|prior to|preceding)\s+"
                    r"(?:\([A-Za-z]\) )?(.{3,160}?)(?=[,;.:]|\s\(|\s(?:or|and|unless|except)\s|$)")
MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
          "november|december")
FIXED_DATE = re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}\b|\b(?:19|20)\d\d\b|\benactment\b"
                        r"|\beffective date of\b")
ROMAN = re.compile(r"^(?:x{0,3})(?:ix|iv|v?i{0,3})$")


def number(text):
    x = float(text)
    return int(x) if x.is_integer() else x


def anchor(line, end):
    """(preposition, event, fixed_date) for a deadline ending at end."""
    m = ANCHOR.match(line[end:])
    if not m:
        return None, None, False
    text = m.group(2).strip()
    return m.group(1), text, bool(FIXED_DATE.search(text))


def scan_line(line):
    """Yield (slot, value, span) found in one normalized line."""
    taken = []
    for pat in DEADLINE:
        for m in pat.finditer(line):
            n = number(m.group(1))
            if n > 0:
                yield "deadline", {"number": n, "unit": m.group(2) + "s"}, m.group()
    for m in FINE.finditer(line):
        taken.append(m.span(1))
        yield "max_fine_usd", number(m.group(1)), m.group()
    for m in CIVIL.finditer(line):
        if m.span(1) not in taken and number(m.group(1)) > 0:
            taken.append(m.span(1))
            yield "amount_usd", number(m.group(1)), m.group()
    for m in PRISON_MAX.finditer(line):
        yield "max_prison_years", number(m.group(1)), m.group()
    for m in PRISON_MIN.finditer(line):
        yield "min_prison_years", number(m.group(1)), m.group()
    for m in PRISON_LIFE.finditer(line):
        yield "max_prison_years", "life", m.group()
    for m in ANY_USD.finditer(line):
        if m.span(1) not in taken and number(m.group(1)) > 0:
            yield "amount_usd", number(m.group(1)), line[max(0, m.start() - 40):m.end() + 20]


def extra_values(line):
    """Yield (slot, value) that only count toward distinct_in_section."""
    for m in FINE.finditer(line):
        alt = FINE_ALT.match(line[m.end():])
        if alt:
            yield "max_fine_usd", number(alt.group(1))
    for pat in PRISON_EXTRA:
        for m in pat.finditer(line):
            yield "max_prison_years", number(m.group(1))
    for m in PRISON_TIMES.finditer(line):
        yield "max_prison_years", f"x{m.group(1)}"    # symbolic: only makes the section ambiguous


def level(label, last):
    """Nesting level of one label: (a) 1, (1) 2, (A) 3, (i) 4, (I) 5, else 6.
    last maps level -> previous label at that level; it settles (i) vs the
    letter after (h), and (I) vs the letter after (H)."""
    if label.isdigit():
        return 2
    if len(label) == 1 and label.isalpha():
        lower = label.islower()
        prev = last.get(1 if lower else 3)
        roman_ok = label.lower() in "ivx"
        follows = prev is not None and len(prev) == 1 and ord(label) == ord(prev) + 1
        if roman_ok and not follows:
            return 4 if lower else 5
        return 1 if lower else 3
    if ROMAN.match(label.lower()):
        return 4 if label.islower() else 5
    return 6


def lead_ins(lines):
    """For each line, the lead-in lines it sits under (outermost first)."""
    stack, last, out = [], {}, []
    for raw in lines:
        m = LABEL.match(raw)
        if m:
            labels = ONE_LABEL.findall(m.group(1))
            levels = [level(x, last) for x in labels]
            for x, lv in zip(labels, levels):
                last[lv] = x
            stack = [(lv, t) for lv, t in stack if lv < levels[0]]
            mine = levels[-1]
        else:
            mine = 99 if stack else 0
        out.append([t for lv, t in stack if lv < mine])
        if LEAD_END.search(raw):
            stack = [(lv, t) for lv, t in stack if lv < mine] + [(mine if m else 0, raw)]
    return out


def extract(rows, units):
    out = []
    for r in rows:
        if r["status"] != "active" or not r["text"] or not r["section_id"]:
            continue
        found, extra = [], []
        label = ""
        lines = r["text"].splitlines()
        leads = lead_ins(lines)
        for i, raw in enumerate(lines):
            m = LABEL.match(raw)
            label = m.group(1).strip() if m else label
            line = normalize(raw)
            for slot, value, span in scan_line(line):
                row = {"section_id": r["section_id"], "title": r["title"], "unit_id": r["unit_id"],
                       "split": units[r["unit_id"]], "heading": r["heading"], "slot": slot,
                       "value": value, "label": label, "line": i, "span": span,
                       "context": raw[:400], "lead": [x[:400] for x in leads[i]]}
                if slot == "deadline":
                    row["anchor_prep"], row["anchor"], row["fixed_date"] = anchor(line, line.index(span) + len(span))
                found.append(row)
            extra += list(extra_values(line))
        distinct = defaultdict(set)
        for f in found:
            distinct[f["slot"]].add(json.dumps(f["value"], sort_keys=True))
        for slot, value in extra:
            if slot in distinct:          # only makes an extracted slot ambiguous
                distinct[slot].add(json.dumps(value, sort_keys=True))
        for f in found:
            f["distinct_in_section"] = len(distinct[f["slot"]])
        out += found
    return out


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    rows = [json.loads(line) for line in open(argv[1], encoding="utf-8")]
    units = json.load(open(argv[2]))["units"]
    slots = extract(rows, units)
    with open(argv[3], "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in slots)
    print("slot                 rows  sections  one-value sections")
    for name in sorted({s["slot"] for s in slots}):
        mine = [s for s in slots if s["slot"] == name]
        one = {s["section_id"] for s in mine if s["distinct_in_section"] == 1}
        print(f"{name:<20} {len(mine):>5}  {len({s['section_id'] for s in mine}):>8}  {len(one):>8}")
    c = Counter((s["split"], s["slot"]) for s in slots if s["distinct_in_section"] == 1)
    print("\none-value rows by split:", sorted(c.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
