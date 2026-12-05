#!/usr/bin/env python3
"""M1 gate: floor (a), a BM25 top-1 baseline with no model (spec section 9, item 3).

Usage:
    python3 -I scripts/floor.py SECTIONS.jsonl INDEX_DIR OUT_DIR ITEMS.jsonl [ITEMS.jsonl ...]

For each item: search the question with BM25 only, read the top hit, and answer with
the first value of the asked slot that the slot extractor finds in that section,
citing that section alone. With no such value, abstain. The baseline is told the
asked slot (gold slot, or the template's slot for abstain items), so it is the best case for this kind of
heuristic. It runs through the real tools, logger, and scorer. T1 items are skipped.
The floor must score low; if not, the items are too easy.
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import ScriptedPolicy, parse_output  # noqa: E402
from agent import Corpus, Env, StepLogger, run_item  # noqa: E402
from oracle import search  # noqa: E402
from scoring import support_texts, success_recovered, success_strict  # noqa: E402

ABSTAIN = {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}


class BM25Only:
    def __init__(self, retriever):
        self.retriever = retriever

    def search(self, query):
        return self.retriever.search(query, mode="bm25")


def first_values(slot_rows):
    """(section_id, slot) -> the value on the earliest line."""
    out = {}
    for r in sorted(slot_rows, key=lambda r: (r["section_id"], r["slot"], r["line"])):
        out.setdefault((r["section_id"], r["slot"]), r["value"])
    return out


ASKED = (("t5b.", "min_prison_years"), ("t2.prison", "max_prison_years"), ("t2.train.prison", "max_prison_years"),
         ("t2.fine", "max_fine_usd"), ("t2.train.fine", "max_fine_usd"),
         ("t2.deadline", "deadline"), ("t2.train.deadline", "deadline"))


def asked_slot(item):
    """The slot the question asks for: the gold slot, or for an abstain item the slot of
    its template (a keyword rule on the wording gives the same)."""
    if item["gold"]["action"] == "answer":
        return item["gold"]["claims"][0]["slot"]
    return next(slot for prefix, slot in ASKED if item["template_id"].startswith(prefix))


def floor_plan(item, top_id, values):
    """Calls for one item, given the BM25 top-1 section ID (or None)."""
    plan = [search(item["question"])]
    if top_id is None:
        return plan + [ABSTAIN]
    plan.append({"name": "read_section", "arguments": {"section_id": top_id}})
    slot = asked_slot(item)
    value = values.get((top_id, slot))
    if value is None:
        return plan + [ABSTAIN]
    return plan + [{"name": "answer_with_citations",
                    "arguments": {"claims": [{"slot": slot, "value": value}], "citations": [top_id]}}]


def group(item):
    g = item["type"] + item.get("t5_kind", "")
    if "distractor_above_gold" in item:
        g += " hard" if item["distractor_above_gold"] else " easy"
    return g


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    from extract_slots import extract
    from retriever import Retriever
    sections, index_dir, out_dir = argv[1:4]
    items = [json.loads(line) for p in argv[4:] for line in open(p, encoding="utf-8")]
    items = [it for it in items if it["type"] != "T1" and it["split"] == "test"]
    corpus = Corpus(sections)
    ret = Retriever(sections, index_dir)
    env = Env(corpus, BM25Only(ret))
    values = first_values(extract(list(corpus.rows.values()), defaultdict(lambda: "none")))
    texts = support_texts(corpus.rows.values())
    run_id = f"floor-bm25-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    logger = StepLogger(out_dir, run_id)
    run = {"run_id": run_id, "model_id": "floor-bm25-top1", "model_revision": "v0",
           "adapter_id": None, "seed": 0}
    n, rec, strict = Counter(), Counter(), Counter()
    pos = 0
    for it in items:
        hits = ret.search(it["question"], mode="bm25")["hits"]
        plan = floor_plan(it, hits[0]["section_id"] if hits else None, values)
        run_item(env, ScriptedPolicy(plan), it, logger, run, parse_output)
        with open(logger.steps_path, encoding="utf-8") as f:
            f.seek(pos)
            traj = [json.loads(line) for line in f]
            pos = f.tell()
        g = group(it)
        n[g] += 1
        rec[g] += success_recovered(traj, it["gold"], texts)
        strict[g] += success_strict(traj, it["gold"], texts)
    print(f"{'type':8} {'n':>4}  recovered  strict")
    for g in sorted(n):
        print(f"{g:8} {n[g]:4}  {rec[g] / n[g]:9.2f}  {strict[g] / n[g]:6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
