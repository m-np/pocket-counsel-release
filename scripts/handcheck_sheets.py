#!/usr/bin/env python3
"""M1: hand-check sheets for the test split (spec section 5, hand-check budget).

Usage:
    python3 -I scripts/handcheck_sheets.py SECTIONS.jsonl INDEX_DIR OUT_DIR T1 T2 T3 T5

Writes one Markdown sheet per type into OUT_DIR:
- T3 and T5: every test item.
- T2: a seeded 25% sample of test items, plus every fine item (stated-fine rule).
- T1: a seeded 25% sample of test states.
Each item shows the question, the gold with its unit, the sections with links, and the
source text. Out-of-corpus T5 items list the top 5 search hits. Mark GOOD / FIX / DROP.
"""
import json
import math
import random
import sys
from pathlib import Path

SEED = 20261108


def fmt_value(slot, v):
    if slot in ("max_prison_years", "min_prison_years"):
        return "life" if v == "life" else f"{v} year" + ("" if v == 1 else "s")
    if slot in ("max_fine_usd", "amount_usd"):
        return f"${v:,}"
    if slot == "deadline":
        return f"{v['number']} {v['unit']}"
    return str(v)


def fmt_gold(it):
    g = it["gold"]
    if g["action"] == "abstain":
        return ("abstain (near miss: the section states no minimum term)" if it.get("t5_kind") == "B"
                else "abstain (out of corpus: no corpus section covers this)")
    return "; ".join(f"{c['slot']} = {fmt_value(c['slot'], c['value'])}" for c in g["claims"])


def link(sid, heading):
    t, n = sid.split(" USC ")
    return (f"{sid} — {heading[:90]} · [Cornell](https://www.law.cornell.edu/uscode/text/{t}/{n})"
            f" · [GovInfo](https://www.govinfo.gov/link/uscode/{t}/{n})")


def sample(items, share, seed=SEED):
    items = sorted(items, key=lambda it: it["item_id"])
    return random.Random(seed).sample(items, math.ceil(len(items) * share))


def block(n, it, heads, extra=()):
    secs = it["gold"].get("required") or it["gold"].get("read_first") or []
    lines = [f"## {n}. {it['item_id']} · {it['template_id']}", "",
             f"- **Q:** {it['question']}", f"- **Gold:** {fmt_gold(it)}"]
    lines += [f"- **Section:** {link(s, heads.get(s, '?'))}" for s in secs]
    if it.get("source_text"):
        lines.append(f"- **Source:** {it['source_text']}")
    lines += list(extra)
    return lines + ["- **Your call:** GOOD / FIX / DROP — note:", ""]


def sheet(title, how, blocks):
    out = [f"# {title}", "", how, "", f"Items: {len(blocks)}. About 2 minutes each.", ""]
    for b in blocks:
        out += b
    return "\n".join(out)


def t1_block(n, it):
    def step(s):
        c, r = s["call"], s["result"]
        if c["name"] == "search":
            return f"search \"{c['arguments']['query'][:80]}\" → " + "; ".join(
                f"{h['section_id']} ({h['heading'][:40]})" for h in r["hits"])
        a = c["arguments"]
        return f"read_section {a['section_id']}" + (f" page {a['page']}" if "page" in a else "")
    st = it["gold"]["state"]
    lines = [f"## {n}. {it['item_id']} · {it['source_text']}", "", f"- **Q:** {it['question']}"]
    lines += ["- **State:** (start)"] if not st else ["- **State:**"] + [f"  {i}. {step(s)}" for i, s in enumerate(st, 1)]
    lines.append("- **Valid next:** " + " | ".join(
        a["name"] + (" (" + ", ".join(a["section_ids"]) + ")" if "section_ids" in a else "")
        for a in it["gold"]["valid_actions"]))
    return lines + ["- **Your call:** GOOD / FIX / DROP — note:", ""]


def main(argv):
    if len(argv) != 8:
        print(__doc__)
        return 2
    sections, index_dir, out_dir, p1, p2, p3, p5 = argv[1:8]
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    test = lambda p: [it for it in load(p) if it["split"] == "test"]           # noqa: E731
    heads = {r["section_id"]: r["heading"] for r in load(sections) if r["section_id"]}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t3 = sorted(test(p3), key=lambda it: it["item_id"])
    (out / "handcheck_t3.md").write_text(sheet(
        "Hand-check T3 (all test items)",
        "compare: is the gold the larger of the two values, and is each value right for its section? "
        "ref: does section A really take its penalty from section B, and is the value right?",
        [block(i, it, heads) for i, it in enumerate(t3, 1)]))

    from retriever import Retriever
    ret = Retriever(sections, index_dir)
    t5 = sorted(test(p5), key=lambda it: (it["t5_kind"], it["item_id"]))
    blocks = []
    for i, it in enumerate(t5, 1):
        extra = []
        if it["t5_kind"] == "A":
            extra = ["- **Top 5 corpus hits:** " + "; ".join(
                f"{h['section_id']} ({h['heading'][:50]})" for h in ret.search(it["question"])["hits"])]
        blocks.append(block(i, it, heads, extra))
    (out / "handcheck_t5.md").write_text(sheet(
        "Hand-check T5 (all test items)",
        "A (out of corpus): does any corpus section answer the question? The top 5 hits are listed. "
        "B (near miss): does the section really state no minimum term?",
        blocks))

    t2 = test(p2)
    picked = {it["item_id"] for it in sample(t2, 0.25)}
    picked |= {it["item_id"] for it in t2 if it["gold"]["claims"][0]["slot"] == "max_fine_usd"}
    t2s = sorted((it for it in t2 if it["item_id"] in picked), key=lambda it: it["item_id"])
    (out / "handcheck_t2.md").write_text(sheet(
        "Hand-check T2 (25% sample plus every fine item)",
        "Does the subject point to this one section, and is the value right? For a fine: is it the "
        "stated maximum fine for the offense asked about?",
        [block(i, it, heads) for i, it in enumerate(t2s, 1)]))

    t1 = sorted(sample(test(p1), 0.25), key=lambda it: it["item_id"])
    (out / "handcheck_t1.md").write_text(sheet(
        "Hand-check T1 (25% sample of test states)",
        "Given the state, is the valid set right (docs/decisions.md, M1 step 9)?",
        [t1_block(i, it) for i, it in enumerate(t1, 1)]))
    print(f"T1 {len(t1)}, T2 {len(t2s)}, T3 {len(t3)}, T5 {len(t5)}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main(sys.argv))
