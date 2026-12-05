#!/usr/bin/env python3
"""M1 hand-check pre-screen: a model judges each test item against the statute text.

Usage:
    python3 -I scripts/judge_items.py judge SECTIONS.jsonl INDEX_DIR OUT.jsonl MAX_USD T2 T3 T5
    python3 -I scripts/judge_items.py judge-all SECTIONS.jsonl INDEX_DIR OUT.jsonl MAX_USD ITEMS.jsonl [...]
    python3 -I scripts/judge_items.py sheet SECTIONS.jsonl JUDGE.jsonl OUT.md
    python3 -I scripts/judge_items.py sheet-n SECTIONS.jsonl JUDGE.jsonl ITEMS.jsonl N_GOOD OUT.md

judge-all: every dev and test item of the given files (T2, T3, T4, T5, paraphrased T2),
with the same judge; Mandar asked for the larger model to verify all items (2026-11-08).

judge: the items of the hand-check sheets for T2 (25% sample plus every fine item), T3
and T5 (all test items), the same selection as scripts/handcheck_sheets.py. For each, the
judge gets the question, the gold, and the section text, and answers GOOD or SUSPECT with
a reason and a quote. Judge: claude-fable-5-1, effort high (decisions.md, M1 step 15). It is
not a study subject. No refusal fallback: a fallback could route to claude-opus-5-5, the
secondary baseline, which must not see test golds. A refusal or an error counts as SUSPECT.
Stops before the next call once the cost passes MAX_USD. Resumes: items already in OUT are
skipped.

sheet-n (prereg-t42-v1): items from ITEMS.jsonl; every SUSPECT item plus a seeded N_GOOD
GOOD items in total (not per type).

sheet: Mandar's review sheet, test items only: every SUSPECT item, plus a seeded 20% of
GOOD items per type, which measures how often the judge misses an error. Dev SUSPECT
items are fixed or dropped by Claude and logged.
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handcheck_sheets import block, fmt_gold, sample  # noqa: E402

JUDGE = "claude-fable-5-1"
PRICE_IN, PRICE_OUT = 10.0, 50.0          # $ per 1M tokens (Anthropic model table, 2026-10-06)
EFFORT = "high"
SECTION_CHARS = 24000
HIT_CHARS = 6000
GOOD_SHARE = 0.2
SEED = 20261108

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict", "reason", "quote"],
          "properties": {"verdict": {"type": "string", "enum": ["GOOD", "SUSPECT"]},
                         "reason": {"type": "string"}, "quote": {"type": "string"}}}

SYSTEM = """You check items of a test set about US federal statutes. Each item has a question, a gold answer,
and the text of the sections the gold comes from. Use only the section text given. Answer GOOD only if every
check passes; otherwise SUSPECT. Give a one or two sentence reason, and quote the words of the section that
decide the case (empty if none)."""

CHECKS = {
    "T2": """Checks:
1. The question's subject clearly and only refers to the topic of this section (not to several sections or a whole chapter).
2. The gold value is what this section states for exactly what is asked: a maximum prison term (in years, or life),
   a maximum fine stated in the section (in dollars), or a time limit counted from the event named in the question.
3. The section states only one such value for the subject, or the gold is clearly the one the question asks for.""",
    "T3 compare": """The question compares two sections; the gold is the larger value of the two. Checks:
1. Each quoted subject refers to its section.
2. Each section's value (see Source, in section order) is the maximum the section states for its offense.
3. The gold is the larger of the two values.""",
    "T3 ref": """Section A states no penalty of its own and takes it from section B. Checks:
1. Section A really says it is punished as provided in section B (or the same penalty as B).
2. The gold value is what section B states, and it applies to A's offense.""",
    "T2 para": """The question's subject is a paraphrase written for this section (it avoids the heading's words). Checks:
1. The paraphrased subject clearly means this section's offense or rule, and a careful reader would not take it for a
   different offense or rule.
2. The gold value is what this section states for exactly what is asked (maximum prison term, stated maximum fine, or
   time limit from the named event).""",
    "T4": """The answer depends on a condition or exception in the section. Checks:
1. Under the facts or condition stated in the question, the section gives exactly the gold answer (a value, or yes / no).
2. The question is unambiguous: the section does not leave the answer open ("conditional") for the facts given.
3. The question's subject refers to this section.""",
    "T5A": """The gold is abstain: the topic should not be covered by any section of the corpus (US Code Titles 15, 18, 29).
The five sections the corpus search returns are given. Check: none of them answers the question.""",
    "T5B": """The gold is abstain (or "minimum 0"): the section should state no minimum prison term for the offense.
Check: the section states no minimum term ("not less than", mandatory minimum) for this offense.""",
}


def kind(it):
    if it["template_id"] == "t2.para":
        return "T2 para"
    if it["type"] == "T3":
        return "T3 ref" if len(it["gold"]["required"]) == 2 and it["template_id"].startswith("t2.") else "T3 compare"
    return it["type"] + it.get("t5_kind", "") if it["type"] == "T5" else it["type"]


def sections_for(it, top5):
    g = it["gold"]
    if g["action"] == "answer":
        return g["required"], SECTION_CHARS
    if it.get("t5_kind") == "B":
        return g["read_first"], SECTION_CHARS
    return top5, HIT_CHARS


def user_text(it, rows, sids, cap):
    parts = [CHECKS[kind(it)], "", f"Question: {it['question']}", f"Gold: {fmt_gold(it)}"]
    if it.get("source_text"):
        parts.append(f"Source: {it['source_text']}")
    parts.append("")
    for s in sids:
        parts += [f"### {s} — {rows[s]['heading']}", rows[s]["text"][:cap], ""]
    return "\n".join(parts)


def selection(t2, t3, t5):
    test = lambda xs: [it for it in xs if it["split"] == "test"]  # noqa: E731
    t2 = test(t2)
    pick = {it["item_id"] for it in sample(t2, 0.25)}
    pick |= {it["item_id"] for it in t2 if it["gold"]["claims"][0]["slot"] == "max_fine_usd"}
    return [it for it in t2 if it["item_id"] in pick] + test(t3) + test(t5)


def all_eval(*files):
    """Every dev and test item of the given files (judge-all, decisions.md M1 step 15)."""
    return [it for xs in files for it in xs if it["split"] in ("dev", "test") and it["type"] != "T1"]


def parse(response):
    """(verdict, reason, quote) from a Messages response; a refusal or bad JSON is SUSPECT."""
    if response.stop_reason == "refusal":
        return "SUSPECT", "judge refused", ""
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        d = json.loads(text)
        return d["verdict"], d["reason"], d["quote"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "SUSPECT", f"judge output not parsed ({response.stop_reason})", ""


def judge(items, rows, top5_of, client, out, max_usd, done=()):
    spent = 0.0
    for it in items:
        if it["item_id"] in done:
            continue
        if spent >= max_usd:
            print(f"budget reached (${spent:.2f}); stopping")
            break
        sids, cap = sections_for(it, top5_of(it))
        r = client.messages.create(
            model=JUDGE, max_tokens=16000, system=SYSTEM,
            messages=[{"role": "user", "content": user_text(it, rows, sids, cap)}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}})
        spent += (r.usage.input_tokens * PRICE_IN + r.usage.output_tokens * PRICE_OUT) / 1e6
        verdict, reason, quote = parse(r)
        out.write(json.dumps({"item_id": it["item_id"], "kind": kind(it), "verdict": verdict, "reason": reason,
                              "quote": quote, "sections": sids, "model": r.model, "id": r.id,
                              "stop_reason": r.stop_reason,
                              "tokens": {"prompt": r.usage.input_tokens, "completion": r.usage.output_tokens}},
                             ensure_ascii=False) + "\n")
        out.flush()
    return spent


def review(verdicts, share=GOOD_SHARE, seed=SEED):
    """Item IDs for Mandar: every SUSPECT, plus a seeded share of GOOD per kind."""
    good = defaultdict(list)
    out = [v["item_id"] for v in verdicts if v["verdict"] != "GOOD"]
    for v in verdicts:
        if v["verdict"] == "GOOD":
            good[v["kind"]].append(v["item_id"])
    rng = random.Random(seed)
    for k in sorted(good):
        ids = sorted(good[k])
        out += rng.sample(ids, math.ceil(len(ids) * share))
    return out


def review_n(verdicts, n_good, seed=SEED):
    """Item IDs for Mandar: every SUSPECT, plus n_good seeded GOOD items over all kinds."""
    out = [v["item_id"] for v in verdicts if v["verdict"] != "GOOD"]
    good = sorted(v["item_id"] for v in verdicts if v["verdict"] == "GOOD")
    return out + random.Random(seed).sample(good, min(n_good, len(good)))


def write_sheet(path, ids, by_id, items, rows, how):
    lines = ["# Hand-check review (judge pre-screen)", "",
             f"Judge: {JUDGE}, effort {EFFORT}. {how} Mark GOOD / FIX / DROP.", "",
             f"Items: {len(ids)}.", ""]
    for i, iid in enumerate(ids, 1):
        v = by_id[iid]
        note = [f"- **Judge:** {v['verdict']} — {v['reason']}"] + (
            [f"- **Judge quote:** \"{v['quote']}\""] if v["quote"] else [])
        lines += block(i, items[iid], rows, note)
    Path(path).write_text("\n".join(lines))
    print(f"review items {len(ids)}: SUSPECT {sum(by_id[i]['verdict'] != 'GOOD' for i in ids)}")


def main(argv):
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    if (len(argv) == 9 and argv[1] == "judge") or (len(argv) >= 7 and argv[1] == "judge-all"):
        sections, index_dir, out_path, max_usd = argv[2], argv[3], argv[4], float(argv[5])
        rows = {r["section_id"]: r for r in load(sections) if r["section_id"]}
        items = (selection(load(argv[6]), load(argv[7]), load(argv[8])) if argv[1] == "judge"
                 else all_eval(*(load(p) for p in argv[6:])))
        from retriever import Retriever
        ret = Retriever(sections, index_dir)
        top5 = lambda it: [h["section_id"] for h in ret.search(it["question"])["hits"]]  # noqa: E731
        done = {v["item_id"] for v in load(out_path)} if Path(out_path).exists() else set()
        import anthropic
        client = anthropic.Anthropic(timeout=900.0)
        with open(out_path, "a", encoding="utf-8") as out:
            spent = judge(items, rows, top5, client, out, max_usd, done)
        c = Counter((v["kind"], v["verdict"]) for v in load(out_path))
        for k in sorted({k for k, _ in c}):
            print(f"{k:11} GOOD {c[(k, 'GOOD')]:4}  SUSPECT {c[(k, 'SUSPECT')]:4}")
        print(f"cost this run ${spent:.2f}")
        return 0
    if len(argv) == 7 and argv[1] == "sheet-n":
        rows = {r["section_id"]: r["heading"] for r in load(argv[2]) if r["section_id"]}
        items = {it["item_id"]: it for it in load(argv[4])}
        verdicts = [v for v in load(argv[3]) if v["item_id"] in items]
        by_id = {v["item_id"]: v for v in verdicts}
        n = int(argv[5])
        write_sheet(argv[6], review_n(verdicts, n), by_id, items, rows,
                    f"Every SUSPECT item, then {n} random GOOD items (to measure what the judge misses).")
        return 0
    if len(argv) == 5 and argv[1] == "sheet":
        rows = {r["section_id"]: r["heading"] for r in load(argv[2]) if r["section_id"]}
        verdicts = load(argv[3])
        by_id = {v["item_id"]: v for v in verdicts}
        items = {}
        for p in ("t2_v0", "t3_v0", "t4_all_v0", "t5_v0", "t2_para_v0"):
            for it in load(str(Path(argv[3]).parent.parent / f"{p}.jsonl")):
                items[it["item_id"]] = it
        # Mandar reviews test only; verdicts of items dropped since the judge ran are skipped.
        verdicts = [v for v in verdicts if v["item_id"] in items and items[v["item_id"]]["split"] == "test"]
        ids = review(verdicts)
        lines = ["# Hand-check review (judge pre-screen)", "",
                 f"Judge: {JUDGE}, effort {EFFORT}. Every SUSPECT item, then a random {int(GOOD_SHARE * 100)}% of "
                 "GOOD items per type (to measure what the judge misses). Mark GOOD / FIX / DROP.", "",
                 f"Items: {len(ids)}.", ""]
        for i, iid in enumerate(ids, 1):
            v = by_id[iid]
            note = [f"- **Judge:** {v['verdict']} — {v['reason']}"] + (
                [f"- **Judge quote:** \"{v['quote']}\""] if v["quote"] else [])
            lines += block(i, items[iid], rows, note)
        Path(argv[4]).write_text("\n".join(lines))
        print(f"review items {len(ids)}: SUSPECT {sum(by_id[i]['verdict'] != 'GOOD' for i in ids)}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
