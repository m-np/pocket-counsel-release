#!/usr/bin/env python3
"""T08: temporary pass/fail check for the frontier smoke test.

Usage:
    python3 -I scripts/smoke_check.py ITEMS.jsonl RUN.steps.jsonl RUN.items.jsonl

An item passes if the run ended the expected way and, for an answer, every gold
claim matches exactly and every gold citation is cited. Extra citations are allowed.
This is not the study metric: success_strict and its checkers come with M1.
"""
import json
import sys

PRICE_IN, PRICE_OUT = 2.0, 10.0   # gpt-6.1-sol, $ per 1M tokens, checked 2026-11-06


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def check_item(item, status, final):
    """(passed, reason). final is the last canonical call, or None."""
    gold = item["gold"]
    if gold["action"] == "abstain":
        return (status == "abstained", f"expected abstain, got {status}")
    if status != "answered":
        return False, f"expected an answer, got {status}"
    args = final["arguments"]
    got = {c["slot"]: c["value"] for c in args["claims"]}
    wrong = [c["slot"] for c in gold["claims"] if got.get(c["slot"]) != c["value"]]
    if wrong:
        return False, f"wrong {wrong}: got {[got.get(s) for s in wrong]}"
    missing = sorted(set(gold["citations"]) - set(args["citations"]))
    if missing:
        return False, f"not cited: {missing}"
    return True, "ok"


def cost(steps):
    return sum(s["tokens"]["prompt"] * PRICE_IN + s["tokens"]["completion"] * PRICE_OUT
               for s in steps) / 1e6


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    items, steps, ends = read(argv[1]), read(argv[2]), {r["item_id"]: r for r in read(argv[3])}
    passed = 0
    for item in items:
        mine = [s for s in steps if s["item_id"] == item["item_id"]]
        end = ends.get(item["item_id"])
        if end is None:
            print(f"{item['item_id']}  FAIL  not run")
            continue
        final = mine[-1]["parsed_call"] if mine else None
        ok, why = check_item(item, end["status"], final)
        passed += ok
        invalid = sum(not s["valid"] for s in mine)
        print(f"{item['item_id']}  {'PASS' if ok else 'FAIL'}  {item['type']}  steps={len(mine)} invalid={invalid}  {why}")
    print(f"\n{passed} of {len(items)} passed (T08 needs at least 8). Estimated cost ${cost(steps):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
