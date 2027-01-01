#!/usr/bin/env python3
"""Leakage rule 4, gold-span part: is an answer's context repeated in the training text?

Usage:
    python3 -I scripts/leak_gold_check.py SECTIONS.jsonl SPLIT.json TRAIN_STEPS.jsonl TRAIN_ITEMS.jsonl \
        TEST_ITEMS.jsonl OUT.json

Train text is the same as in leak_check.py: the train questions and every tool result in the
train trajectories. For each answerable test item and each required section, the gold span
(item "source_text"; T3 items list one span per required section, joined by " | ") is located
in the section text, widened by 12 words on each side, and searched for as a word sequence in
the train text. An item counts as repeated if any of its windows occurs. Spans that cannot be
located in the section (after mapping number words to digits) are counted separately.
Paraphrase items (T2 "para of ID") use the gold span of the item they paraphrase. First run in M1 (2026-11-07, by hand; 5 of 365
on the test set of that day); this script reruns it on the final test set (2026-12-06).
"""
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from leak_check import result_texts, words  # noqa: E402

CONTEXT = 12
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90"})


def norm(ws):
    """Item spans write numbers as digits; the statute often spells them out."""
    return [NUMBER_WORDS.get(w, w) for w in ws]


def span_words(span):
    """Tokens of a gold span, with "1000" split as the statute's "1,000" is (["1", "000"])."""
    out = []
    for w in words(span):
        if w.isdigit() and len(w) > 3:
            head = len(w) % 3 or 3
            out += [w[:head]] + [w[i:i + 3] for i in range(head, len(w), 3)]
        else:
            out.append(w)
    return out


def spans(item, by_id):
    """Gold spans of an item. A paraphrase item ("para of ID: ...") uses its parent's spans."""
    src = item.get("source_text", "")
    if src.startswith("para of "):
        return spans(by_id[src[len("para of "):].split(":", 1)[0]], by_id)
    parts = [p.strip() for p in src.split(" | ")]
    out = []
    for p in parts:
        out.append(p.split(": ", 1)[1] if ": " in p and p.split(": ", 1)[0].isidentifier() else p)
    return out


def window(section_words, span_words):
    n = len(span_words)
    sec_n, span_n = norm(section_words), norm(span_words)
    for i in range(len(section_words) - n + 1):
        if sec_n[i:i + n] == span_n:
            return section_words[max(0, i - CONTEXT):i + n + CONTEXT]
    return None


def check(sections, train_text, items):
    by_id = {it["item_id"]: it for it in items}
    res = {"answerable": 0, "repeated": [], "unlocated": []}
    for it in items:
        if it["gold"]["action"] != "answer":
            continue
        res["answerable"] += 1
        req = it["gold"]["required"]
        sp = spans(it, by_id)
        pairs = list(zip(req, sp)) if len(sp) == len(req) else [(s, p) for s in req for p in sp]
        found_any, located = False, False
        for sid, span in pairs:
            w = window(words(sections.get(sid, "")), span_words(span))
            if w is None:
                continue
            located = True
            if " " + " ".join(w) + " " in train_text:
                found_any = True
        if not located:
            res["unlocated"].append(it["item_id"])
        elif found_any:
            res["repeated"].append(it["item_id"])
    return res


def main(argv):
    if len(argv) != 7:
        print(__doc__)
        return 2
    sections_path, _split, steps_path, train_path, test_path, out_path = argv[1:]
    sections = {}
    for line in open(sections_path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("section_id"):
            sections[r["section_id"]] = r["heading"] + " " + (r.get("text") or "")
    docs = [" ".join(words(json.loads(line)["question"])) for line in open(train_path, encoding="utf-8")]
    for line in open(steps_path, encoding="utf-8"):
        docs += [" ".join(words(t)) for _, t in result_texts(json.loads(line)["tool_result"])]
    train_text = " | " + " | ".join(docs) + " | "
    items = [json.loads(line) for line in open(test_path, encoding="utf-8")]
    res = check(sections, train_text, items)
    summary = {"answerable": res["answerable"], "repeated": len(res["repeated"]),
               "unlocated": len(res["unlocated"]), "repeated_items": res["repeated"],
               "unlocated_items": res["unlocated"], "context_words": CONTEXT}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    print(f"answerable {res['answerable']}, repeated {len(res['repeated'])}, unlocated {len(res['unlocated'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
