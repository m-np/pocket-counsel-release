#!/usr/bin/env python3
"""P2 (docs/preregistration-abl-v2.md): training trajectories that read pages in order.

Usage (local, no GPU):
    python3 -I scripts/build_paging.py SECTIONS.jsonl INDEX_DIR SPLIT.json ITEMS.jsonl TRAIN.jsonl SUBSETS.json \
        OUT_TRAIN.jsonl OUT_SUBSETS.json [--repeat 3]

The oracle (oracle.py) knows where the gold value is, so when it sits on page k > 1 it reads
page k directly. A model cannot know that; the training data never shows "read page 1, the
value is not there, read page 2". P2 changes only those trajectories: every read of page k > 1
becomes reads of pages 1, 2, ..., k in order (page 1 without a page argument, as the oracle
calls it). A rewritten plan longer than the step limit keeps the direct read (counted).

Each rewritten trajectory runs through the real environment with train-only search (spec
section 7, rule 3), the logger, and the scorer; it must pass success_recovered and
success_strict, as the oracle gate asks. Examples come from build_finetune.example, so the same
checks apply. Every other example is copied unchanged from TRAIN.jsonl.

--repeat R adds R more copies of each rewritten example (item ID "<id>#p<r>"), so the habit is
not 3% of the data. OUT_SUBSETS: the nested subsets of SUBSETS.json, each with the copies of its
rewritten items added.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import ScriptedPolicy, parse_output  # noqa: E402
from agent import STEP_LIMIT, Corpus, Env, StepLogger, run_item  # noqa: E402
from build_finetune import example, train_section_ids  # noqa: E402
from oracle import oracle_plan, train_sections  # noqa: E402
from scoring import success_recovered, success_strict, support_texts  # noqa: E402


def page_of(call):
    return call["arguments"].get("page", 1) if call["name"] == "read_section" else None


def sequential_plan(plan, step_limit=STEP_LIMIT):
    """(plan with every later-page read preceded by the earlier pages, changed?). A plan that
    would pass the step limit is returned unchanged."""
    out, changed = [], False
    for call in plan:
        p = page_of(call)
        if p and p > 1:
            sid = call["arguments"]["section_id"]
            out.append({"name": "read_section", "arguments": {"section_id": sid}})
            out += [{"name": "read_section", "arguments": {"section_id": sid, "page": q}} for q in range(2, p)]
            changed = True
        out.append(call)
    if not changed or len(out) > step_limit:
        return plan, False
    return out, True


def repeat_id(item_id, r):
    return f"{item_id}#p{r}"


def add_repeats(subsets, rewritten, repeat):
    """Each subset (a list of IDs) gains the copies of the rewritten items it holds."""
    out = {}
    for k, ids in subsets.items():
        if not isinstance(ids, list):
            out[k] = ids
            continue
        extra = [repeat_id(i, r) for i in ids if i in rewritten for r in range(1, repeat + 1)]
        out[k] = ids + extra
    return out


def rewrite(env, items, texts, out_dir):
    """{item_id: example} for the rewritten items, and (kept_direct, failures)."""
    run = {"run_id": "paging", "model_id": "oracle", "model_revision": "p2", "adapter_id": None, "seed": 0}
    logger = StepLogger(out_dir, "paging")
    allowed = train_section_ids(env.corpus.rows.values(), env.split_units)
    examples, kept, failures, pos = {}, [], [], 0
    for item in items:
        plan, changed = sequential_plan(oracle_plan(item, env.corpus))
        if not changed:
            if any((page_of(c) or 1) > 1 for c in oracle_plan(item, env.corpus)):
                kept.append(item["item_id"])
            continue
        run_item(env, ScriptedPolicy(plan), item, logger, run, parse_output)
        with open(logger.steps_path, encoding="utf-8") as f:
            f.seek(pos)
            traj = [json.loads(line) for line in f]
            pos = f.tell()
        if not (success_recovered(traj, item["gold"], texts) and success_strict(traj, item["gold"], texts)):
            failures.append(item["item_id"])
            continue
        examples[item["item_id"]] = example(item, traj, allowed)
    return examples, kept, failures


def main(argv):
    repeat = int(argv[argv.index("--repeat") + 1]) if "--repeat" in argv else 3
    args = [a for i, a in enumerate(argv[1:], 1) if a != "--repeat" and argv[i - 1] != "--repeat"]
    if len(args) != 8:
        print(__doc__)
        return 2
    from retriever import Retriever
    sections, index_dir, split_path, items_path, train_path, subsets_path, out_train, out_subsets = args
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]  # noqa: E731
    items = load(items_path)
    if any(it["split"] != "train" for it in items):
        raise SystemExit("train items only")
    env = Env(Corpus(sections), Retriever(sections, index_dir))
    env.split_units = json.load(open(split_path))["units"]
    env.retriever.restrict(train_sections(env.corpus, env.split_units))
    texts = support_texts(env.corpus.rows.values())
    with tempfile.TemporaryDirectory() as tmp:
        new, kept, failures = rewrite(env, items, texts, tmp)
    if failures:
        print("FAIL", failures[:20])
        return 1
    train = load(train_path)
    if {ex["item_id"] for ex in train} != {it["item_id"] for it in items}:
        raise SystemExit("TRAIN.jsonl and ITEMS.jsonl hold different items")
    out = [new.get(ex["item_id"], ex) for ex in train]
    for iid in sorted(new):
        out += [{**new[iid], "item_id": repeat_id(iid, r)} for r in range(1, repeat + 1)]
    with open(out_train, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(ex, ensure_ascii=False) + "\n" for ex in out)
    subsets = add_repeats(json.load(open(subsets_path)), set(new), repeat)
    Path(out_subsets).write_text(json.dumps(subsets, indent=1))
    print(f"rewritten {len(new)} (read pages in order), kept direct over the step limit {len(kept)}, "
          f"copies {repeat} each; examples {len(train)} -> {len(out)}")
    for k, ids in subsets.items():
        if isinstance(ids, list):
            print(f"subset {k}: {len(ids)} examples, {sum('#p' in i for i in ids)} copies")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
