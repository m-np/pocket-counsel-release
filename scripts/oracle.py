#!/usr/bin/env python3
"""M1 gate: the oracle policy must score 100% (spec section 6).

Usage:
    python3 -I scripts/oracle.py SECTIONS.jsonl INDEX_DIR OUT_DIR ITEMS.jsonl [--train SPLIT.json]

--train: search only sections of train chapters, as for training trajectories (spec
section 7, rule 3). Every item must then be a train item.

The oracle knows the gold. For a one-section item it searches with the question,
reads the page of the section that holds the gold value, and answers with the gold
claims and citations. For a multi-section item (T3) it searches once per required
section with that section's heading, then reads it. For an abstain item it searches,
reads the near-miss section if the gold names one (read_first, T5 kind B), then abstains. Queries are cut to the tool's 300-character limit.
It runs through the real environment, tools, logger, and scorer, so a failure points
to a broken item, tool, or checker. Exit code 1 if any item fails.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import ScriptedPolicy, parse_output  # noqa: E402
from agent import Corpus, Env, StepLogger, run_item  # noqa: E402
from scoring import support_texts, normalize, search_bypass, success_recovered, success_strict, value_in_text  # noqa: E402


def value_page(corpus, section_id, claims):
    """1-based page that holds every gold value (page 1 if none does)."""
    for i, page in enumerate(corpus.pages(section_id), 1):
        text = normalize(page)
        if all(value_in_text(c["slot"], c["value"], text) for c in claims):
            return i
    return 1


def span_page(corpus, section_id, span):
    """1-based page whose text holds the span (page 1 if none does)."""
    want = normalize(span)
    for i, page in enumerate(corpus.pages(section_id), 1):
        if want and want in normalize(page):
            return i
    return 1


def train_sections(corpus, split_units):
    return [sid for sid, r in corpus.rows.items() if split_units.get(r["unit_id"]) == "train"]


QUERY_MAX = 300


def search(query):
    return {"name": "search", "arguments": {"query": query[:QUERY_MAX]}}


def oracle_plan(item, corpus):
    gold = item["gold"]
    if gold["action"] == "abstain":
        # Near miss (T5 kind B): read the section first, so the abstain rests on its text.
        reads = []
        for sid in gold.get("read_first", []):
            page = span_page(corpus, sid, item.get("source_text", ""))
            reads.append({"name": "read_section",
                          "arguments": {"section_id": sid} if page == 1 else {"section_id": sid, "page": page}})
        reason = "detail_absent" if reads else "not_in_corpus"
        return [search(item["question"])] + reads + [{"name": "abstain", "arguments": {"reason": reason}}]
    multi = len(gold["required"]) > 1
    plan = [] if multi else [search(item["question"])]
    for sid in gold["required"]:
        if multi:
            plan.append(search(corpus.rows[sid]["heading"]))
        page = value_page(corpus, sid, gold["claims"])
        if all(c["slot"] == "applies" for c in gold["claims"]):
            page = span_page(corpus, sid, item.get("source_text", ""))   # applies has no text form
        args = {"section_id": sid} if page == 1 else {"section_id": sid, "page": page}
        plan.append({"name": "read_section", "arguments": args})
    plan.append({"name": "answer_with_citations",
                 "arguments": {"claims": gold["claims"], "citations": gold["required"]}})
    return plan


def run_oracle(env, items, out_dir, run_id):
    """Run every item; return (results, failures). results: one dict per item."""
    run = {"run_id": run_id, "model_id": "oracle", "model_revision": "v0",
           "adapter_id": None, "seed": 0}
    logger = StepLogger(out_dir, run_id)
    texts = support_texts(env.corpus.rows.values())
    results, failures, pos = [], [], 0
    for item in items:
        run_item(env, ScriptedPolicy(oracle_plan(item, env.corpus)), item, logger, run, parse_output)
        with open(logger.steps_path, encoding="utf-8") as f:
            f.seek(pos)
            traj = [json.loads(line) for line in f]
            pos = f.tell()
        res = {"item_id": item["item_id"],
               "recovered": success_recovered(traj, item["gold"], texts),
               "strict": success_strict(traj, item["gold"], texts),
               "bypass": (search_bypass(traj, item["gold"])
                          if item["gold"]["action"] == "answer" else 0.0)}
        results.append(res)
        if not (res["recovered"] and res["strict"]):
            failures.append(item["item_id"])
    return results, failures


def main(argv):
    if len(argv) not in (5, 7) or (len(argv) == 7 and argv[5] != "--train"):
        print(__doc__)
        return 2
    from retriever import Retriever
    sections, index_dir, out_dir, items_path = argv[1:5]
    items = [json.loads(line) for line in open(items_path, encoding="utf-8") if line.strip()]
    env = Env(Corpus(sections), Retriever(sections, index_dir))
    if len(argv) == 7:
        if any(it["split"] != "train" for it in items):
            raise SystemExit("--train needs train items only")
        env.retriever.restrict(train_sections(env.corpus, json.load(open(argv[6]))["units"]))
    run_id = f"oracle-{Path(items_path).stem}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    results, failures = run_oracle(env, items, out_dir, run_id)
    n = len(results)
    print(f"items {n}  success_recovered {sum(r['recovered'] for r in results)}/{n}  "
          f"success_strict {sum(r['strict'] for r in results)}/{n}")
    print(f"gold section not shown by search (oracle bypass): "
          f"{sum(r['bypass'] > 0 for r in results)}/{n}")
    for f in failures[:20]:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
