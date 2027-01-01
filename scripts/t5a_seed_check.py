#!/usr/bin/env python3
"""Review item A9 (2026-12-06): why do some seeds fail T5 kind A (out-of-corpus questions)?

Usage:
    python3 -I scripts/t5a_seed_check.py TEST_ITEMS.jsonl RUNS_DIR OUT.json JOB_PREFIX [JOB_PREFIX ...]

For each seed of each job prefix (e.g. gemma-3-270m-it), reads RUNS_DIR/m3-<prefix>-s<k>-test.steps.jsonl
and reports, over T5A items: the final action, the most common tool sequences, and how many
non-abstaining items each pair of seeds and all three seeds share.
"""
import collections
import json
import sys


def trajectories(path, keep):
    tr = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["item_id"] in keep:
            tr[r["item_id"]].append(r)
    out = {}
    for iid, steps in tr.items():
        steps.sort(key=lambda s: s["step"])
        out[iid] = [(s.get("parsed_call") or {}).get("name", "invalid") for s in steps]
    return out


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    items_path, runs, out_path, prefixes = argv[1], argv[2], argv[3], argv[4:]
    t5a = set()
    for line in open(items_path, encoding="utf-8"):
        i = json.loads(line)
        if i["type"] == "T5" and i.get("t5_kind") == "A":
            t5a.add(i["item_id"])
    report = {"n_t5a": len(t5a)}
    for p in prefixes:
        fails, fam = [], {}
        for s in range(3):
            seqs = trajectories(f"{runs}/m3-{p}-s{s}-test.steps.jsonl", t5a)
            final = collections.Counter(q[-1] for q in seqs.values())
            fam[f"s{s}"] = {"final_action": dict(final),
                            "sequences": collections.Counter(">".join(q) for q in seqs.values()).most_common(4)}
            fails.append({i for i, q in seqs.items() if q[-1] != "abstain"})
        fam["not_abstained"] = [len(f) for f in fails]
        fam["shared"] = {"s0&s1": len(fails[0] & fails[1]), "s0&s2": len(fails[0] & fails[2]),
                         "s1&s2": len(fails[1] & fails[2]), "all": len(fails[0] & fails[1] & fails[2])}
        report[p] = fam
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    print(json.dumps({p: (report[p]["not_abstained"], report[p]["shared"]) for p in prefixes}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
