#!/usr/bin/env python3
"""M1: tag T2 items with search distractors (citation under distraction, spec section 4).

Usage:
    python3 -I scripts/tag_distractors.py SECTIONS.jsonl INDEX_DIR SLOTS.jsonl IN.jsonl OUT.jsonl

A distractor is a section in the retriever's top 5 for the question, other than the
gold section, that has the same slot with a different value (any line, any count).
distractor_above_gold is true when a distractor ranks above the gold section, or
the gold section is not in the top 5. Non-T2 items pass through unchanged.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schemas import validator  # noqa: E402


def slot_values(slots):
    vals = defaultdict(set)
    for s in slots:
        vals[(s["section_id"], s["slot"])].add(json.dumps(s["value"], sort_keys=True))
    return vals


def tag(item, hits, vals):
    """Return a copy of a T2 item with distractor fields. hits: section IDs in rank order."""
    if item["type"] != "T2":
        return item
    gold = item["gold"]["required"][0]
    claim = item["gold"]["claims"][0]
    value = json.dumps(claim["value"], sort_keys=True)
    ds = [h for h in hits if h != gold and vals.get((h, claim["slot"]))
          and value not in vals[(h, claim["slot"])]]
    gold_rank = hits.index(gold) if gold in hits else len(hits)
    above = any(hits.index(d) < gold_rank for d in ds) or gold not in hits
    return dict(item, distractors=ds, distractor_above_gold=above)


def main(argv):
    if len(argv) != 6:
        print(__doc__)
        return 2
    from retriever import Retriever
    sections, index_dir, slots_path, in_path, out_path = argv[1:6]
    retriever = Retriever(sections, index_dir)
    vals = slot_values(json.loads(line) for line in open(slots_path, encoding="utf-8"))
    check = validator("item")
    out, n, with_d, above = [], 0, 0, 0
    for line in open(in_path, encoding="utf-8"):
        item = json.loads(line)
        if item["type"] == "T2":
            hits = [h["section_id"] for h in retriever.search(item["question"])["hits"]]
            item = tag(item, hits, vals)
            n += 1
            with_d += bool(item["distractors"])
            above += item["distractor_above_gold"]
        errors = list(check.iter_errors(item))
        if errors:
            raise ValueError(f"{item['item_id']}: {errors[0].message}")
        out.append(item)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in out)
    print(f"T2 items {n}  with a distractor {with_d}  distractor above gold or gold missing {above}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
