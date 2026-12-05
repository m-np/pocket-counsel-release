#!/usr/bin/env python3
"""M2: Falcon-H1 Mamba fast path vs the naive path (decisions.md, M1 step 18, item 4).

Usage (GPU instance, after installing mamba-ssm and causal-conv1d):
    python -I scripts/fastpath_check.py MODEL_ID SECTIONS.jsonl INDEX_DIR OUT_DIR PILOT.jsonl [ADAPTER_DIR]

Runs 20 dev pilot items (the first 5 by item_id of each of T2 to T5) through the frozen agent
loop twice with the same loaded weights, greedy: once with the CUDA kernels, once with the
naive PyTorch path. Accept the fast path only if the parsed calls match on all 20 items.
Prints both speeds. Exit code 0 = accept, 1 = mismatch, 3 = kernels not available.

ADAPTER_DIR: run with a fine-tuned adapter (the gate adapter). A base model rarely stops
before the 1,024-token limit, so the naive half would take hours; a tuned model writes a
short call and stops. Eval runs tuned models, so this is also the case that matters.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
TYPES = ("T2", "T3", "T4", "T5")
PER_TYPE = 5


def pick(items):
    """Dev items only: the first PER_TYPE by item_id of each type."""
    out = []
    for t in TYPES:
        dev = (it for it in items if it["type"] == t and it["split"] == "dev")
        out += sorted(dev, key=lambda it: it["item_id"])[:PER_TYPE]
    return out


def calls_by_item(step_rows):
    out = defaultdict(list)
    for s in sorted(step_rows, key=lambda s: (s["item_id"], s["step"])):
        out[s["item_id"]].append(s["parsed_call"])
    return dict(out)


def mismatches(a, b):
    """Item IDs whose parsed-call lists differ (an item missing on one side counts)."""
    return sorted(i for i in set(a) | set(b) if a.get(i) != b.get(i))


def speed(step_rows):
    tokens = sum(s["tokens"]["completion"] for s in step_rows)
    seconds = sum(s["latency_ms"] for s in step_rows) / 1000
    return round(tokens / seconds, 1) if seconds else None


def main(argv):
    if len(argv) not in (6, 7):
        print(__doc__)
        return 2
    from transformers.models.falcon_h1 import modeling_falcon_h1 as fh
    if not fh.is_fast_path_available:
        print("kernels not available: the fast path cannot run")
        return 3
    from adapters import MODEL_REVISIONS, HFPolicy, parse_output
    from agent import Corpus, Env, StepLogger, run_item
    from retriever import Retriever
    model_id, sections, index_dir, out_dir, pilot = argv[1:6]
    adapter = argv[6] if len(argv) == 7 else None
    items = pick([json.loads(line) for line in open(pilot, encoding="utf-8") if line.strip()])
    rev = MODEL_REVISIONS[model_id]
    env = Env(Corpus(sections), Retriever(sections, index_dir))
    policy = HFPolicy(model_id, rev, adapter_path=adapter)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    rows, seconds = {}, {}
    for mode in ("fast", "naive"):
        fh.is_fast_path_available = mode == "fast"
        run = {"run_id": f"fastpath-{mode}-{model_id.split('/')[-1]}-{stamp}", "model_id": model_id,
               "model_revision": rev, "adapter_id": Path(adapter).parent.name if adapter else None, "seed": 0}
        logger = StepLogger(out_dir, run["run_id"])
        t = time.perf_counter()
        for it in items:
            run_item(env, policy, it, logger, run, parse_output)
        seconds[mode] = round(time.perf_counter() - t, 1)
        rows[mode] = [json.loads(line) for line in open(logger.steps_path, encoding="utf-8")]
    bad = mismatches(calls_by_item(rows["fast"]), calls_by_item(rows["naive"]))
    report = {"model_id": model_id, "revision": rev, "adapter": adapter, "items": len(items), "matching": len(items) - len(bad),
              "mismatched": bad, "tokens_per_s": {m: speed(r) for m, r in rows.items()}, "seconds": seconds,
              "accept_fast_path": not bad}
    print(json.dumps(report, indent=1))
    Path(out_dir, f"fastpath-{model_id.split('/')[-1]}-{stamp}.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
