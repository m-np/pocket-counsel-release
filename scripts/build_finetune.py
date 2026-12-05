#!/usr/bin/env python3
"""M2 (T20): chat examples for fine-tuning, from the oracle's train-only trajectories.

Usage:
    python3 -I scripts/build_finetune.py STEPS.jsonl ITEMS.jsonl SPLIT.json SECTIONS.jsonl OUT.jsonl [--dev]

STEPS.jsonl is the step log of `oracle.py ... --train SPLIT.json` on ITEMS.jsonl. Each
example holds the messages an agent run would have: system prompt, question, then one
assistant turn (the call as JSON, the only target format) and one tool turn per step. The
tool result of the final call is left out, because the conversation ends there.

The build stops with an error if any of these fail:
- every item has a trajectory, and every item is a train item;
- every step is valid, and the last call is answer_with_citations or abstain;
- every assistant turn parses back to the logged call (adapters.parse_output);
- rule 3: every section in a tool result belongs to a train chapter.

--dev: build dev examples, for the dev loss in early stopping only (never trained on). Dev
runs use the full search index, as at eval, so rule 3 does not apply to them.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import SYSTEM_PROMPT, parse_output  # noqa: E402

TERMINAL = ("answer_with_citations", "abstain")


def sections_in(result):
    """Section IDs shown in one tool result."""
    found = [h["section_id"] for h in result.get("hits", [])]
    if result.get("tool") == "read_section":
        found.append(result["section_id"])
    return found


def example(item, steps, allowed_ids, split="train"):
    """One example. steps: this item's step records, in order; allowed_ids: sections it may show."""
    iid = item["item_id"]
    if item["split"] != split:
        raise ValueError(f"{iid}: not a {split} item")
    if not steps:
        raise ValueError(f"{iid}: no trajectory")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["question"]}]
    for pos, s in enumerate(steps):
        last = pos == len(steps) - 1
        call = s["parsed_call"]
        if not s["valid"] or call is None:
            raise ValueError(f"{iid}: invalid step {s['step']}")
        if parse_output(s["raw_output"]) != call:
            raise ValueError(f"{iid}: step {s['step']} does not parse back to the logged call")
        if (call["name"] in TERMINAL) != last:
            raise ValueError(f"{iid}: a final call must end the trajectory")
        leaked = [sid for sid in sections_in(s["tool_result"]) if sid not in allowed_ids]
        if leaked:
            raise ValueError(f"{iid}: rule 3, non-train sections in a tool result: {leaked}")
        messages.append({"role": "assistant", "content": s["raw_output"]})
        if not last:
            messages.append({"role": "tool", "content": json.dumps(s["tool_result"], ensure_ascii=False)})
    return {"item_id": iid, "type": item["type"], "messages": messages}


def build(items, step_rows, allowed_ids, split="train"):
    by_item = defaultdict(list)
    for s in step_rows:
        by_item[s["item_id"]].append(s)
    return [example(it, sorted(by_item[it["item_id"]], key=lambda s: s["step"]), allowed_ids, split)
            for it in items]


def train_section_ids(section_rows, units):
    return {r["section_id"] for r in section_rows if r["section_id"] and units.get(r["unit_id"]) == "train"}


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main(argv):
    dev = "--dev" in argv
    args = [a for a in argv[1:] if a != "--dev"]
    if len(args) != 5:
        print(__doc__)
        return 2
    steps_path, items_path, split_path, sections_path, out_path = args
    units = json.load(open(split_path))["units"]
    rows = read_jsonl(sections_path)
    allowed = {r["section_id"] for r in rows if r["section_id"]} if dev else train_section_ids(rows, units)
    out = build(read_jsonl(items_path), read_jsonl(steps_path), allowed, "dev" if dev else "train")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(ex, ensure_ascii=False) + "\n" for ex in out)
    print(f"wrote {len(out)} examples")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
