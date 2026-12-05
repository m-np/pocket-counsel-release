#!/usr/bin/env python3
"""M1: check drafted T4 items and write them as task items.

Usage:
    python3 -I scripts/check_t4_hand.py SECTIONS.jsonl SPLIT.json DRAFT.jsonl GENERATED.jsonl OUT.jsonl

DRAFT.jsonl has one object per line: section_id, question, slot, value, quote. An item
fails if its quote is not in its section, if the quote is in any other section (the
question could then point to two places), if it is a train section, if the question
says "section" or "chapter", or if a question repeats. OUT.jsonl is GENERATED plus the
drafted items. The check proves the quote exists, not that the gold reads it correctly:
a person samples the items. Corpus-derived, so all these files stay in $PC_DATA.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schemas import validator  # noqa: E402
from scoring import normalize  # noqa: E402

BANNED = re.compile(r"\b(?:section|chapter)\b", re.I)


def problems(d, texts, split):
    sid = d["section_id"]
    if sid not in texts:
        return ["unknown section"]
    out = []
    q = normalize(d["quote"])
    if q not in texts[sid]:
        out.append("quote not in section")
    elif any(q in t for s, t in texts.items() if s != sid):
        out.append("quote also in another section")
    if split[sid] == "train":
        out.append("train section")
    if BANNED.search(d["question"]):
        out.append("banned word")
    return out


def to_item(d, unit, split):
    s = split[d["section_id"]]
    return {"item_id": "t4-" + hashlib.sha1(("hand|" + d["section_id"] + "|" + d["question"]).encode()).hexdigest()[:12],
            "type": "T4", "split": s, "unit_id": unit[d["section_id"]], "template_id": "t4.hand",
            "held_out_template": s == "test", "question": d["question"],
            "gold": {"action": "answer", "claims": [{"slot": d["slot"], "value": d["value"]}],
                     "required": [d["section_id"]], "optional": []},
            "source_text": "hand: " + d["quote"]}


def main(argv):
    if len(argv) != 6:
        print(__doc__)
        return 2
    rows = [json.loads(line) for line in open(argv[1], encoding="utf-8")]
    units = json.load(open(argv[2]))["units"]
    rows = [r for r in rows if r["unit_id"] in units and r["text"]]
    texts = {r["section_id"]: normalize(r["text"]) for r in rows}
    unit = {r["section_id"]: r["unit_id"] for r in rows}
    split = {r["section_id"]: units[r["unit_id"]] for r in rows}
    drafts = [json.loads(line) for line in open(argv[3], encoding="utf-8")]
    check = validator("item")
    bad = 0
    for d in drafts:
        for p in problems(d, texts, split):
            bad += 1
            print("FAIL", d["section_id"], p, "|", d["quote"][:70])
    repeats = [q for q, n in Counter(d["question"] for d in drafts).items() if n > 1]
    for q in repeats:
        bad += 1
        print("FAIL repeated question", q)
    if bad:
        return 1
    items = [to_item(d, unit, split) for d in drafts]
    for it in items:
        errors = list(check.iter_errors(it))
        if errors:
            raise ValueError(f"{it['item_id']}: {errors[0].message}")
    from gen_items import drop_listed
    generated = drop_listed([json.loads(line) for line in open(argv[4], encoding="utf-8")])
    with open(argv[5], "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in generated + drop_listed(items))
    c = Counter((it["split"], str(it["gold"]["claims"][0]["value"]) if it["gold"]["claims"][0]["slot"] == "applies" else "value")
                for it in items)
    print(f"drafted {len(items)} sections {len({d['section_id'] for d in drafts})}", sorted(c.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
