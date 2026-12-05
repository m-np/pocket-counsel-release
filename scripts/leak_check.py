#!/usr/bin/env python3
"""M1: leakage checks (spec section 7, rules 3 and 4).

Usage:
    python3 -I scripts/leak_check.py SECTIONS.jsonl SPLIT.json TRAIN_STEPS.jsonl TRAIN_ITEMS.jsonl \
        EVAL_ITEMS.jsonl [EVAL_ITEMS.jsonl ...]

Train text is what a training prompt can hold: the train questions and every tool result
in the train trajectories (TRAIN_STEPS, an oracle step log). For dev and test it reports:

- rule 3: tool results in the train trajectories that come from a dev or test section
  (search hits and reads). Must be 0.
- rule 4: 13-gram overlap (lowercase words) with the train text, for the eval questions
  and for the text of every section in a dev or test chapter. Reported: how many share
  any 13-gram, the largest share of a document's 13-grams found in train, and the
  longest shared run of words, with examples. Statutes reuse stock phrases ("shall be
  fined under this title or imprisoned not more than"), so section text overlap is
  expected; read the examples to see whether it is boilerplate or copied text.
"""
import json
import re
import sys
from collections import defaultdict

N = 13


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(ws, n=N):
    return {hash(tuple(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def result_texts(result):
    """Text a tool result shows the model, with the section it came from."""
    if result.get("tool") == "search":
        return [(h["section_id"], h["heading"] + " " + h["snippet"]) for h in result.get("hits", [])]
    if result.get("tool") == "read_section":
        return [(result["section_id"], result["heading"] + " " + result["text"])]
    return []


def overlap(ws, train, n=N):
    """(share of the document's n-grams in train, longest run of words covered by shared n-grams, its start)."""
    hits = [hash(tuple(ws[i:i + n])) in train for i in range(len(ws) - n + 1)]
    if not hits:
        return 0.0, 0, 0
    best, best_start, run_start = 0, 0, None
    for i, h in enumerate(hits + [False]):
        if h and run_start is None:
            run_start = i
        elif not h and run_start is not None:
            length = i - run_start + n - 1          # k shared n-grams in a row cover k + n - 1 words
            if length > best:
                best, best_start = length, run_start
            run_start = None
    return sum(hits) / len(hits), best, best_start


def report(name, docs, train, examples=3):
    """docs: (id, text). Lines for one group."""
    rows = []
    for doc_id, text in docs:
        ws = words(text)
        share, run, start = overlap(ws, train)
        rows.append((doc_id, share, run, " ".join(ws[start:start + run])))
    hit = [r for r in rows if r[1] > 0]
    lines = [f"{name}: {len(rows)} documents, {len(hit)} share a {N}-gram with train"]
    if hit:
        top_share = max(hit, key=lambda r: r[1])
        top_run = max(hit, key=lambda r: r[2])
        lines.append(f"  largest share of 13-grams in train: {top_share[1]:.2f} ({top_share[0]})")
        lines.append(f"  longest shared run: {top_run[2]} words ({top_run[0]})")
        for doc_id, share, run, text in sorted(hit, key=lambda r: -r[2])[:examples]:
            lines.append(f"    {doc_id}: {run} words: \"{text[:160]}\"")
    return lines, rows


def main(argv):
    if len(argv) < 6:
        print(__doc__)
        return 2
    sections_path, split_path, steps_path, train_path = argv[1:5]
    units = json.load(open(split_path))["units"]
    rows = [json.loads(line) for line in open(sections_path, encoding="utf-8")]
    split_of = {r["section_id"]: units.get(r["unit_id"]) for r in rows if r["section_id"]}

    train = set()
    leaked = defaultdict(set)
    for line in open(train_path, encoding="utf-8"):
        train |= grams(words(json.loads(line)["question"]))
    for line in open(steps_path, encoding="utf-8"):
        for sid, text in result_texts(json.loads(line)["tool_result"]):
            if split_of.get(sid) in ("dev", "test"):
                leaked[split_of[sid]].add(sid)
            train |= grams(words(text))

    evals = [json.loads(line) for p in argv[5:] for line in open(p, encoding="utf-8")]
    out = [f"rule 3: train tool results from test sections: {len(leaked['test'])}, "
           f"from dev sections: {len(leaked['dev'])}"]
    for split in ("dev", "test"):
        qs = [(it["item_id"], it["question"]) for it in evals if it["split"] == split]
        secs = [(r["section_id"], r["heading"] + " " + r["text"]) for r in rows
                if r["section_id"] and units.get(r["unit_id"]) == split and r.get("text")]
        out += report(f"{split} questions", qs, train)[0]
        out += report(f"{split} section text", secs, train)[0]
    print("\n".join(out))
    return 1 if leaked["test"] or leaked["dev"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
