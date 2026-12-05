#!/usr/bin/env python3
"""Frontier agent run for H4 and X: gpt-6.1-sol with the same four tools, environment, prompt,
and step limit as the small models, on the frozen main test (T2 to T5).

Usage (laptop, OPENAI_API_KEY and PC_DATA set; paid API, ask Mandar first):
    python3 -I scripts/frontier_agent.py OUT_DIR --run-id ID [--resume] [--limit N]

Items come from the source files, each checked against eval/test_manifest_v0.json
(m3_runner.test_items). --limit N runs only the first N items (a pilot to measure cost);
the same --run-id with --resume then continues to the full set without paying for those again.
An API error retries the item up to 3 times, 30 s apart, discarding the failed attempt's
steps; after that the run stops, and --resume continues it. Reasoning effort is fixed
(adapters.FRONTIER_EFFORT). At the end: items done, tokens, and cost at $2 / $10 per million
input / output tokens.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lora import ItemBuffer, open_logger, resume_logs  # noqa: E402

MODEL = "gpt-6.1-sol"
API_RETRIES = 3
PRICE_IN, PRICE_OUT = 2e-6, 10e-6


def cost(steps):
    tin = sum(s["tokens"]["prompt"] for s in steps)
    tout = sum(s["tokens"]["completion"] for s in steps)
    return tin, tout, tin * PRICE_IN + tout * PRICE_OUT


def run_one_with_api_retries(run_one, item, logger, sleep=time.sleep):
    """run_one(item, buffer) -> record. Retries any exception API_RETRIES times."""
    for attempt in range(API_RETRIES + 1):
        buf = ItemBuffer()
        try:
            record = run_one(item, buf)
        except Exception as exc:      # noqa: BLE001  (API and network errors)
            if attempt == API_RETRIES:
                raise
            print(f"{item['item_id']}: {type(exc).__name__}: {str(exc)[:200]}; retry in 30 s", flush=True)
            sleep(30)
            continue
        buf.flush_to(logger)
        return record


def main(argv):
    args = argv[1:]
    if not args or "--run-id" not in args:
        print(__doc__)
        return 2
    out_dir, run_id = args[0], args[args.index("--run-id") + 1]
    resume = "--resume" in args
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    pc = os.environ.get("PC_DATA")
    if not pc:
        raise SystemExit("export PC_DATA first")
    from datetime import datetime, timezone
    import m3_runner as M
    from adapters import OpenAIPolicy, parse_output
    from agent import Corpus, Env, run_item
    from retriever import Retriever
    items = M.test_items(Path(pc) / "items", json.load(open(M.MANIFEST)))
    items = items[:limit] if limit else items
    sections, index = Path(pc) / "sections" / "sections_v0.jsonl", Path(pc) / "index" / "bge-base-v0"
    env = Env(Corpus(sections), Retriever(sections, index))
    policy = OpenAIPolicy(MODEL)
    run = {"run_id": run_id, "model_id": MODEL, "model_revision": f"api-{datetime.now(timezone.utc):%Y-%m-%d}",
           "adapter_id": None, "seed": 0}
    done = resume_logs(Path(out_dir) / f"{run_id}.steps.jsonl", Path(out_dir) / f"{run_id}.items.jsonl") \
        if resume else set()
    logger = open_logger(out_dir, run_id, resume)
    print(f"{len(items)} items, {len(done)} done before", flush=True)
    for n, item in enumerate(items, 1):
        if item["item_id"] in done:
            continue
        record = run_one_with_api_retries(lambda it, buf: run_item(env, policy, it, buf, run, parse_output),
                                          item, logger)
        print(f"{n}/{len(items)} {json.dumps(record)}", flush=True)
    steps = [json.loads(line) for line in open(logger.steps_path, encoding="utf-8") if line.strip()]
    n_done = len({s["item_id"] for s in steps})
    tin, tout, usd = cost(steps)
    print(f"items with steps {n_done}; tokens in {tin}, out {tout}; cost ${usd:.2f} "
          f"(${usd / max(n_done, 1):.4f} per item; 479 items about ${usd / max(n_done, 1) * 479:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
