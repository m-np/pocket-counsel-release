#!/usr/bin/env python3
"""T04 hand-check: draw a fixed random sample of section rows to compare
with uscode.house.gov.

Usage:
    python3 -I scripts/sample_sections.py SECTIONS.jsonl OUT.md [SEED] [--refs]

Default sample: 6 active sections with text from each title, plus 2
addressable inactive sections (20 rows for Titles 15, 18, 29).
--refs: 20 plain-text refs (refs_text), one per sampled section, about a
third per title, each shown with its context, to measure precision.
Same seed, same sample. OUT.md holds corpus text excerpts, so keep it
outside the repo.
"""
import json
import random
import re
import sys
from pathlib import Path

PER_TITLE, INACTIVE, N_REFS = 6, 2, 20
OLRC = "https://uscode.house.gov/view.xhtml?req=%28title:{t}%20section:{s}%20edition:prelim%29"
LII = "https://www.law.cornell.edu/uscode/text/{t}/{s}"
LABEL = re.compile(r"^((?:\([A-Za-z0-9]+\) ?)+)")


def skeleton(text):
    """Leading level labels of each line, e.g. '(a) (1) (2) (b)'."""
    labels = [m.group(1).strip() for line in text.splitlines()
              if (m := LABEL.match(line))]
    return " ".join(labels) or "(no labels)"


def sample(rows, seed):
    rng = random.Random(seed)
    picked = []
    for t in sorted({r["title"] for r in rows}):
        pool = [r for r in rows if r["title"] == t and r["status"] == "active" and r["text"]]
        picked += rng.sample(pool, PER_TITLE)
    pool = [r for r in rows if r["status"] != "active" and r["section_id"]]
    return picked + rng.sample(pool, INACTIVE)


def sample_refs(rows, seed):
    """[(row, ref)] pairs: sections with refs_text, spread across titles."""
    rng = random.Random(seed)
    titles = sorted({r["title"] for r in rows})
    out = []
    for k, t in enumerate(titles):
        n = N_REFS // len(titles) + (k < N_REFS % len(titles))
        pool = [r for r in rows if r["title"] == t and r["refs_text"]]
        out += [(r, rng.choice(r["refs_text"])) for r in rng.sample(pool, n)]
    return out


def context(text, ref, width=160):
    """Text around the first mention of the ref's section number."""
    num = re.escape(ref.split(" USC ")[1]).replace("\\-", "[-–]")
    m = re.search(rf"(?<![\w–-]){num}(?![\w–-])", text)
    if not m:
        return "(number not found in text)"
    a, b = max(0, m.start() - width), m.end() + width
    return ("..." if a else "") + text[a:m.start()] + "**" + m.group() + "**" + text[m.end():b] + "..."


def render_ref(i, r, ref):
    t, num = ref.split(" USC ")
    return f"""## {i}. {r['section_id']} cites {ref}

- Source: [OLRC]({OLRC.format(t=r['title'], s=r['section_id'].split(' USC ')[1])}) · Target: [LII]({LII.format(t=t, s=num)})

> {context(r['text'], ref).replace(chr(10), ' / ')}

Is this a real citation of {ref}? YES / NO — note:
"""


def render(i, r):
    num = r["section_id"].split(" USC ")[1]
    text = r["text"]
    excerpt = text if len(text) <= 900 else text[:600] + "\n[...]\n" + text[-300:]
    return f"""## {i}. {r['section_id']} — {r['heading']}

- Links: [OLRC]({OLRC.format(t=r['title'], s=num)}) · [LII]({LII.format(t=r['title'], s=num)})
- Status: {r['status']} | Unit: {r['unit_id']} | Definition: {r['is_definition']}
- Size: {r['n_chars']} chars, {len(text.splitlines())} lines
- Structure: {skeleton(text)}
- refs_out: {', '.join(r['refs_out']) or '(none)'}

```
{excerpt or '(empty)'}
```

Check: [ ] ID+heading  [ ] status  [ ] text start/end match  [ ] no subsection missing
       [ ] no notes or source credit in text  [ ] refs_out = linked sections in body
Result: PASS / FAIL — note:
"""


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    refs = "--refs" in argv
    argv = [a for a in argv if a != "--refs"]
    if Path(argv[2]).exists():
        raise SystemExit(f"{argv[2]} exists; it may hold hand-check results. Remove it first.")
    seed = int(argv[3]) if len(argv) > 3 else 20261102
    rows = [json.loads(line) for line in open(argv[1], encoding="utf-8")]
    if refs:
        pairs = sample_refs(rows, seed)
        head = (f"# T04 plain-text refs check (seed {seed})\n\n{len(pairs)} refs from refs_text. "
                "The cited number is in **bold**.\n\n")
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(head + "\n".join(render_ref(i, r, ref) for i, (r, ref) in enumerate(pairs, 1)))
        for r, ref in pairs:
            print(r["section_id"], "->", ref)
        return 0
    picked = sample(rows, seed)
    head = (f"# T04 hand-check sample (seed {seed})\n\n"
            f"{len(picked)} rows. Compare each with the official page (OLRC).\n"
            f"LII (Cornell) is a mirror; if it differs from OLRC, OLRC wins.\n\n")
    with open(argv[2], "w", encoding="utf-8") as f:
        f.write(head + "\n".join(render(i, r) for i, r in enumerate(picked, 1)))
    for r in picked:
        print(r["section_id"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
