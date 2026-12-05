#!/usr/bin/env python3
"""Title 42 transfer items (docs/preregistration-t42-v1.md).

Usage:
    python3 -I scripts/gen_t42.py SECTIONS_ALL.jsonl UNITS_ALL.json SLOTS_ALL.jsonl SPLIT_T42.json \
        T5_ITEMS.jsonl OUTSIDE_SECTIONS.jsonl OUT_DIR
    python3 -I scripts/gen_t42.py t5a SECTIONS_ALL.jsonl INDEX_DIR T5_ITEMS.jsonl OUTSIDE_SECTIONS.jsonl OUT_DIR

t5a: the main-test T5 A items, re-checked against the four-title index with the registered
gen_t5a rule: an item is dropped if a top-5 hit for its question has a heading similar to
its source section's heading (word Jaccard >= 0.5). Writes OUT_DIR/t5a.jsonl and
t5a_dropped.json.

Runs the frozen generators (gen_items.py, seed 20261106) on the four-title corpus, where
every Title 42 chapter is a test unit, and keeps only Title 42 test items:
- T2: gen_t2.
- T3: gen_t3_compare with scope "title" (cross-chapter pairs, use cap 3) and gen_t3_ref.
- T4: gen_t4 (the generated part; drafted items are added by check_t4_hand.py).
- T5 B: gen_t5b, no test cap (the dry run gave 19).
An item is kept only if every section it needs (required, optional, read_first) is in
Title 42. Exclusions: items that touch a section behind a dev T5 A item of Title 42
(dev_t5a_sections), and drop_v0.json. T5 A items are the main-test ones (checked later
with the four-title index). OUT_DIR gets t2.jsonl, t3.jsonl, t4_gen.jsonl, t5b.jsonl,
excluded_sections.json. Items hold corpus text: keep OUT_DIR in $PC_DATA.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_items as G  # noqa: E402

TITLE = "42"
EVAL = Path(__file__).resolve().parents[1] / "eval"
SLOT_NAMES = ("deadline", "max_fine_usd", "max_prison_years", "amount_usd", "min_prison_years")


def dev_t5a_sections(t5_items, outside_sections, title=TITLE, split="dev"):
    """Section IDs of a title behind T5 A items of one split. A T5 A item ID is
    item_id("T5A", section_id, slot), so recomputing the IDs finds the source section."""
    by_id = {}
    for s in outside_sections:
        if s.get("section_id") and str(s["title"]) == title:
            for slot in SLOT_NAMES:
                by_id[G.item_id("T5A", s["section_id"], slot)] = s["section_id"]
    return sorted({by_id[it["item_id"]] for it in t5_items
                   if it.get("t5_kind") == "A" and it["split"] == split and it["item_id"] in by_id})


def t5a_recheck(items, outside_sections, hits_of, heading):
    """(kept, dropped IDs): test T5 A items whose search shows no similar heading."""
    src = {}
    for sec in outside_sections:
        if sec.get("section_id"):
            for slot in SLOT_NAMES:
                src[G.item_id("T5A", sec["section_id"], slot)] = sec
    kept, dropped = [], []
    for it in items:
        if it.get("t5_kind") != "A" or it["split"] != "test":
            continue
        source = src[it["item_id"]]
        if any(G.similar(source["heading"], heading[h]) for h in hits_of(it["question"])):
            dropped.append(it["item_id"])
        else:
            kept.append(it)
    return kept, dropped


def main_t5a(argv):
    from retriever import Retriever
    sections_path, index_dir, t5_path, outside_path, out_dir = argv[2:7]
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    heading = {r["section_id"]: r["heading"] for r in G.usable(load(sections_path))}
    retriever = Retriever(sections_path, index_dir)
    kept, dropped = t5a_recheck(load(t5_path), load(outside_path),
                                lambda q: [h["section_id"] for h in retriever.search(q)["hits"]], heading)
    out = Path(out_dir)
    with open(out / "t5a.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in kept)
    json.dump(dropped, open(out / "t5a_dropped.json", "w"), indent=1)
    print(f"T5 A test items kept {len(kept)}, dropped {len(dropped)}: {dropped}")
    return 0


def needed(item):
    g = item["gold"]
    return set(g.get("required", [])) | set(g.get("optional", [])) | set(g.get("read_first", []))


def keep(items, excluded, title=TITLE):
    """Test items whose needed sections are all in the title and none excluded."""
    pre = f"{title} USC "
    return [it for it in items if it["split"] == "test" and needed(it)
            and all(s.startswith(pre) for s in needed(it)) and not needed(it) & excluded]


def build(sections, units, slots, split_units, excluded, templates):
    t2, t3, t4, t5 = (templates[k] for k in ("t2", "t3", "t4", "t5"))
    out = {
        "t2": G.gen_t2(sections, units, slots, t2),
        "t3": (G.gen_t3_compare(sections, units, slots, t3, scope="title")
               + G.gen_t3_ref(sections, units, slots, t2, split_units)),
        "t4_gen": G.gen_t4(sections, units, slots, t4, split_units),
        "t5b": G.gen_t5b(sections, units, slots, t5),
    }
    return {k: G.check_items(G.drop_listed(keep(v, set(excluded)))) for k, v in out.items()}


def main(argv):
    if len(argv) == 7 and argv[1] == "t5a":
        return main_t5a(argv)
    if len(argv) != 8:
        print(__doc__)
        return 2
    sections_path, units_path, slots_path, split_path, t5_path, outside_path, out_dir = argv[1:]
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    sections = G.usable(load(sections_path))
    units = json.load(open(units_path))
    slots = load(slots_path)
    split_units = json.load(open(split_path))["units"]
    if any(split_units[r["unit_id"]] != r["split"] for r in slots):
        raise SystemExit("slot rows disagree with the split file; re-run extract_slots.py")
    excluded = dev_t5a_sections(load(t5_path), load(outside_path))
    templates = {k: json.load(open(EVAL / f"templates_{k}_v0.json"))["templates"]
                 for k in ("t2", "t3", "t4", "t5")}
    items = build(sections, units, slots, split_units, excluded, templates)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in items.items():
        with open(out / f"{k}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in v)
    json.dump(excluded, open(out / "excluded_sections.json", "w"), indent=1)
    print(f"excluded sections (dev T5 A, Title {TITLE}): {len(excluded)}")
    for k, v in items.items():
        held = sum(it["held_out_template"] for it in v)
        slots_c = Counter(c["slot"] for it in v for c in it["gold"].get("claims", []))
        chapters = len({it["unit_id"] for it in v if it["unit_id"]})
        print(f"{k:7} {len(v):4}  chapters {chapters:3}  held-out {held:3}  {dict(slots_c)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
