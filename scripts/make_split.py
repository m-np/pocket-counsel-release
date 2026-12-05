#!/usr/bin/env python3
"""M1: assign each chapter (split unit) to train, dev, or test.

Usage:
    python3 -I scripts/make_split.py SECTIONS.jsonl OUT.json [SEED]

Split 70/10/20 within each title, so no title can land mostly in one split. Within
a title, chapters are placed largest first, each into the split furthest below its
target share of sections, so one big chapter cannot tilt a split. The seed breaks ties
through a shuffle. Only chapters with usable sections (active, with text, addressable)
are assigned. OUT.json holds chapter IDs only, no corpus text.
"""
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

RATIOS = {"train": 0.7, "dev": 0.1, "test": 0.2}
SEED = 20261106


def usable(rows):
    return [r for r in rows if r["status"] == "active" and r["text"] and r["section_id"]]


def split_title(sizes, seed):
    """sizes: {unit_id: n_sections}. Returns {unit_id: split}."""
    units = sorted(sizes)
    random.Random(seed).shuffle(units)
    units.sort(key=lambda u: -sizes[u])   # stable, so ties keep the shuffled order
    total = sum(sizes.values())
    placed = dict.fromkeys(RATIOS, 0)
    out = {}
    for u in units:
        s = max(RATIOS, key=lambda k: (RATIOS[k] * total - placed[k]) / RATIOS[k])
        out[u] = s
        placed[s] += sizes[u]
    return out


def make_split(rows, seed=SEED):
    sizes = defaultdict(lambda: defaultdict(int))
    for r in usable(rows):
        sizes[r["title"]][r["unit_id"]] += 1
    units = {}
    for t in sorted(sizes):
        units.update(split_title(sizes[t], seed + t))
    return dict(sorted(units.items()))


def edge_report(rows, units):
    """In-corpus reference edges: same split (a T3 chain can use them) or crossing."""
    docs = usable(rows)
    where = {r["section_id"]: units[r["unit_id"]] for r in docs}
    same, cross = defaultdict(int), 0
    for r in docs:
        for ref in set(r["refs_out"]) | set(r["refs_text"]):
            if ref in where:
                if where[ref] == where[r["section_id"]]:
                    same[where[ref]] += 1
                else:
                    cross += 1
    return dict(same), cross


def report(rows, units):
    lines = ["title  split   chapters  sections   share"]
    docs = usable(rows)
    for t in sorted({r["title"] for r in docs}):
        mine = [r for r in docs if r["title"] == t]
        for s in RATIOS:
            n = sum(units[r["unit_id"]] == s for r in mine)
            c = len({r["unit_id"] for r in mine if units[r["unit_id"]] == s})
            lines.append(f"{t:<6} {s:<7} {c:>8}  {n:>8}  {n / len(mine):>6.1%}")
    same, cross = edge_report(rows, units)
    lines.append(f"\nreference edges inside a split: {same}; crossing splits (dropped): {cross}")
    return lines


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    seed = int(argv[3]) if len(argv) > 3 else SEED
    data = Path(argv[1]).read_bytes()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    units = make_split(rows, seed)
    Path(argv[2]).write_text(json.dumps({
        "seed": seed, "ratios": RATIOS, "sections_sha256": hashlib.sha256(data).hexdigest(),
        "units": units}, indent=1) + "\n")
    print("\n".join(report(rows, units)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
