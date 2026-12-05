#!/usr/bin/env python3
"""T1 (format and routing): from a logged state, the model makes one call; it passes if the
call is well-formed and in the item's set of valid next calls (scoring.check_route).

Usage (GPU instance):
    python -I scripts/eval_t1.py MODEL_ID ADAPTER_DIR SECTIONS.jsonl OUT_DIR SPLIT ITEMS.jsonl \\
        --run-id ID [--resume]

ADAPTER_DIR "none" runs the base model. The state (earlier calls and results) is replayed
into the policy's history as in training: each call as its JSON text, each result through
observe(). Greedy decoding; no tool is run. Falcon-H1 uses the naive path (decision A).
Out-of-memory: up to 3 retries, then infra_failed (pre-registration, section 8). A state
too long for the context budget is a failed item.
Writes OUT_DIR/ID.t1.jsonl, one record per item; --resume skips items already there.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lora import MAX_RETRIES, is_infra_failure, split_flags  # noqa: E402


def route(gold):
    """Group of a T1 state, from its valid next calls (the state kind is not stored)."""
    names = {a["name"] for a in gold["valid_actions"]}
    if names == {"search"}:
        return "start"
    if names == {"answer_with_citations"}:
        return "answer now"
    if names == {"abstain", "answer_with_citations"}:
        return "near miss read"
    if "abstain" in names:
        return "abstain allowed"
    return "search or read"


def replay(policy, item):
    """Put the item's logged state into the policy's history."""
    policy.start(item)
    for s in item["gold"]["state"]:
        policy.messages.append({"role": "assistant", "content": json.dumps(s["call"])})
        policy.observe(s["result"])


def run_t1_item(policy, item, known_ids, parse, run_id):
    from agent import ContextExceeded
    from scoring import check_route
    replay(policy, item)
    rec = {"run_id": run_id, "item_id": item["item_id"], "split": item["split"], "route": route(item["gold"])}
    try:
        out = policy.act()
    except ContextExceeded:
        return {**rec, "status": "context_exceeded", "ok": False, "raw_output": None, "parsed_call": None}
    call = parse(out["raw_output"])
    return {**rec, "status": "done", "ok": bool(check_route(call, item["gold"], known_ids)),
            "raw_output": out["raw_output"], "parsed_call": call, "tokens": out["tokens"]}


def run_with_retries(run_one, item, run_id, on_retry=lambda: None):
    for _ in range(MAX_RETRIES + 1):
        try:
            return run_one(item)
        except Exception as exc:
            if not is_infra_failure(exc):
                raise
            on_retry()
    return {"run_id": run_id, "item_id": item["item_id"], "split": item["split"], "route": route(item["gold"]),
            "status": "infra_failed", "ok": False, "raw_output": None, "parsed_call": None}


def summarize(records):
    """{"n", "correct", "accuracy", "by_route": {route: {"n", "accuracy"}}, "infra_failed"}."""
    by = defaultdict(lambda: [0, 0])
    for r in records:
        by[r["route"]][0] += 1
        by[r["route"]][1] += r["ok"]
    n, ok = len(records), sum(r["ok"] for r in records)
    return {"n": n, "correct": ok, "accuracy": ok / n if n else 0.0,
            "by_route": {k: {"n": v[0], "accuracy": v[1] / v[0]} for k, v in sorted(by.items())},
            "infra_failed": sum(r["status"] == "infra_failed" for r in records)}


def done_ids(path):
    if not Path(path).exists():
        return set()
    return {json.loads(line)["item_id"] for line in open(path, encoding="utf-8") if line.strip()}


def main(argv):
    argv, run_id, resume = split_flags(argv)
    if len(argv) != 7 or argv[5] not in ("dev", "test") or not run_id:
        print(__doc__)
        return 2
    import torch
    from transformers.models.falcon_h1 import modeling_falcon_h1
    modeling_falcon_h1.is_fast_path_available = False   # reference path for every scored run
    from adapters import MODEL_REVISIONS, HFPolicy, parse_output
    from agent import Corpus
    model_id, adapter, sections, out_dir, split, items_path = argv[1:7]
    items = [it for it in (json.loads(line) for line in open(items_path, encoding="utf-8") if line.strip())
             if it["type"] == "T1" and it["split"] == split]
    out = Path(out_dir) / f"{run_id}.t1.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not resume:
        raise SystemExit(f"{out} exists; use --resume or a new run ID")
    done = done_ids(out) if resume else set()
    known = Corpus(sections).ids
    policy = HFPolicy(model_id, MODEL_REVISIONS[model_id], adapter_path=None if adapter == "none" else adapter)
    for n, item in enumerate(items, 1):
        if item["item_id"] in done:
            continue
        rec = run_with_retries(lambda it: run_t1_item(policy, it, known, parse_output, run_id), item, run_id,
                               on_retry=torch.cuda.empty_cache)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{n}/{len(items)} {rec['route']}: {'ok' if rec['ok'] else rec['status']}", flush=True)
    records = [json.loads(line) for line in open(out, encoding="utf-8") if line.strip()]
    print(json.dumps(summarize(records)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
