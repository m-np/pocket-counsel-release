#!/usr/bin/env python3
"""Score an agent run (agent.py run) per item group.

Usage:
    python3 -I scripts/score_run.py SECTIONS.jsonl ITEMS.jsonl RUN.steps.jsonl RUN.items.jsonl

Per group (T2, T2 para, T3, T4, T5A, T5B): items, success_recovered, success_strict,
mean steps, runs that hit the step limit, and the API cost ($2 / $10 per 1M tokens).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontier_probe import PRICE_IN, PRICE_OUT, group  # noqa: E402
from scoring import success_recovered, success_strict, support_texts  # noqa: E402


def summarize(items, steps, ends, texts):
    by_item = defaultdict(list)
    for s in steps:
        by_item[s["item_id"]].append(s)
    rows = defaultdict(lambda: {"n": 0, "rec": 0, "strict": 0, "steps": 0, "limit": 0, "cost": 0.0})
    for it in items:
        if it["item_id"] not in ends:
            continue
        traj = sorted(by_item[it["item_id"]], key=lambda s: s["step"])
        r = rows[group(it)]
        r["n"] += 1
        r["rec"] += success_recovered(traj, it["gold"], texts)
        r["strict"] += success_strict(traj, it["gold"], texts)
        r["steps"] += len(traj)
        r["limit"] += ends[it["item_id"]]["status"] == "step_limit"
        r["cost"] += sum(s["tokens"]["prompt"] * PRICE_IN + s["tokens"]["completion"] * PRICE_OUT
                         for s in traj) / 1e6
    return dict(rows)


def main(argv):
    if len(argv) != 5:
        print(__doc__)
        return 2
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    texts = support_texts(load(argv[1]))
    rows = summarize(load(argv[2]), load(argv[3]), {r["item_id"]: r for r in load(argv[4])}, texts)
    print(f"{'group':9} {'n':>3}  recovered  strict  steps  limit  cost")
    for g in sorted(rows):
        r = rows[g]
        print(f"{g:9} {r['n']:3}  {r['rec'] / r['n']:9.2f}  {r['strict'] / r['n']:6.2f}  "
              f"{r['steps'] / r['n']:5.1f}  {r['limit']:5}  ${r['cost']:.2f}")
    print(f"total cost ${sum(r['cost'] for r in rows.values()):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
