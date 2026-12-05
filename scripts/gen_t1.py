#!/usr/bin/env python3
"""M1: T1 states (tool format and routing), spec section 6 step 6.

Usage:
    python3 -I scripts/gen_t1.py SECTIONS.jsonl INDEX_DIR OUT.jsonl ITEMS.jsonl [ITEMS.jsonl ...]

Runs the oracle plan of every dev and test item in ITEMS through the real tools, cuts the
run after each step, and labels the state with its valid next calls (docs/decisions.md,
M1 step 9):

    S0 start                                  search
    S1 answerable, last search shows a needed
       section, nothing read yet              search; read any section shown so far
    S2 same, but no needed section shown      search; read any section shown so far
    S3 every needed section read              answer_with_citations
    S4 multi-section, one read, one needed    search; read a needed, unread section shown so far
    S5 out of corpus (T5 A), after the search abstain; search; read any section shown so far
    S6 near miss (T5 B), section not yet read search; read any section shown so far
    S7 near miss, section read                abstain; answer_with_citations ("minimum 0")

Then it samples test 200 and dev 50 states with a fixed mix, at most one per source item.
Every kept state must accept the oracle's own next call (the T1 oracle gate). When the
oracle's next call reads a section that no search showed (search bypass: all of S2, and a
few S4), the gate checks that a search passes instead.
OUT.jsonl holds corpus text inside the states: keep it in $PC_DATA.
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import oracle_plan  # noqa: E402
from schemas import validator  # noqa: E402
from scoring import check_route  # noqa: E402

SEED = 20261107
SIZES = {"test": 200, "dev": 50}
MIX = {"S0": 0.15, "S1": 0.20, "S2": 0.10, "S3": 0.20, "S4": 0.10, "S5": 0.10, "S6": 0.05, "S7": 0.10}


def shown(steps):
    """Section IDs in the hits of every search so far, in first-seen order."""
    out = []
    for s in steps:
        for h in s["result"].get("hits", []):
            if h["section_id"] not in out:
                out.append(h["section_id"])
    return out


def label(gold, steps):
    """(state kind, valid actions) after the given steps, or None if no rule fits."""
    if not steps:
        return "S0", [{"name": "search"}]
    seen = shown(steps)
    reads = [{"name": "read_section", "section_ids": seen}] if seen else []
    read = {s["call"]["arguments"]["section_id"] for s in steps if s["call"]["name"] == "read_section"}
    if gold["action"] == "abstain":
        first = gold.get("read_first", [])
        if not first:
            return "S5", [{"name": "abstain"}, {"name": "search"}] + reads
        if any(sid not in read for sid in first):
            return "S6", [{"name": "search"}] + reads
        return "S7", [{"name": "abstain"}, {"name": "answer_with_citations"}]   # "minimum 0" (M1 step 14)
    needed = [sid for sid in gold["required"] if sid not in read]
    if not needed:
        return "S3", [{"name": "answer_with_citations"}]
    if not read:
        last = steps[-1]["result"].get("hits", [])
        kind = "S1" if any(h["section_id"] in needed for h in last) else "S2"
        return kind, [{"name": "search"}] + reads
    can_read = [sid for sid in needed if sid in seen]
    return "S4", [{"name": "search"}] + ([{"name": "read_section", "section_ids": can_read}] if can_read else [])


def states(item, steps):
    """One T1 item per prefix of the oracle run (the terminal call is never a prefix end)."""
    out = []
    for k in range(len(steps)):
        kind, valid = label(item["gold"], steps[:k])
        out.append({
            "item_id": "t1-" + hashlib.sha1(f"{item['item_id']}|{k}".encode()).hexdigest()[:12],
            "type": "T1", "split": item["split"], "unit_id": item["unit_id"],
            "template_id": item["template_id"], "held_out_template": item["held_out_template"],
            "question": item["question"],
            "gold": {"action": "next_action", "state": steps[:k], "valid_actions": valid},
            "source_text": f"{kind} from {item['item_id']}",
            "_kind": kind, "_next": steps[k]["call"]})
    return out


def run_plan(env, item):
    steps = []
    for call in oracle_plan(item, env.corpus):
        result, _ = env.execute(call)
        if "error" in result:
            raise ValueError(f"{item['item_id']}: oracle call failed: {result}")
        steps.append({"call": call, "result": result})
    return steps


def sample(candidates, sizes=SIZES, mix=MIX, seed=SEED):
    """At most one state per source item; per split, fill each kind to its share."""
    rng = random.Random(seed)
    out = []
    for split, n in sizes.items():
        pool = defaultdict(list)
        for c in candidates:
            if c["split"] == split:
                pool[c["_kind"]].append(c)
        want = {k: round(n * v) for k, v in mix.items()}
        used, picked = set(), []
        # Scarce kinds first, so they are not lost to items already used by common kinds.
        for kind in sorted(want, key=lambda k: len(pool[k])):
            cands = sorted(pool[kind], key=lambda c: c["item_id"])
            rng.shuffle(cands)
            got = [c for c in cands if c["source_text"].split(" from ")[1] not in used][: want[kind]]
            if len(got) < want[kind]:
                if kind != "S2" or "S1" not in want:
                    raise ValueError(f"{split} {kind}: {len(got)} states, want {want[kind]}")
                # Few searches miss the needed section; S1 (search shows it) takes the gap.
                print(f"note: {split} S2 has {len(got)} states, want {want[kind]}; S1 takes the rest")
                want["S1"] += want[kind] - len(got)
            used.update(c["source_text"].split(" from ")[1] for c in got)
            picked += got
        out += picked
    return out


def gate_call(c):
    nxt = c["_next"]
    if nxt["name"] == "read_section" and nxt["arguments"]["section_id"] not in shown(c["gold"]["state"]):
        return {"name": "search", "arguments": {"query": c["question"]}}
    return c["_next"]


def finish(picked, known_ids):
    """Oracle gate and schema check; drop the private fields."""
    check = validator("item")
    items = []
    for c in picked:
        if not check_route(gate_call(c), c["gold"], known_ids):
            raise ValueError(f"{c['item_id']}: the oracle's next call is not valid")
        it = {k: v for k, v in c.items() if not k.startswith("_")}
        errors = list(check.iter_errors(it))
        if errors:
            raise ValueError(f"{it['item_id']}: {errors[0].message}")
        items.append(it)
    return sorted(items, key=lambda it: it["item_id"])


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    from agent import Corpus, Env
    from retriever import Retriever
    sections, index_dir, out_path = argv[1:4]
    env = Env(Corpus(sections), Retriever(sections, index_dir))
    candidates = []
    for path in argv[4:]:
        for line in open(path, encoding="utf-8"):
            item = json.loads(line)
            if item["split"] in SIZES:
                candidates += states(item, run_plan(env, item))
    gate = sum(check_route(gate_call(c), c["gold"], env.corpus.ids) for c in candidates)
    print(f"candidate states {len(candidates)}; gate passes {gate}")
    print("available:", dict(sorted(Counter((c["split"], c["_kind"]) for c in candidates).items())))
    items = finish(sample(candidates), env.corpus.ids)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    c = Counter((it["split"], it["source_text"].split(" ")[0]) for it in items)
    for sp in SIZES:
        print(sp, {k: c[(sp, k)] for k in MIX}, sum(c[(sp, k)] for k in MIX))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
