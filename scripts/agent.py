#!/usr/bin/env python3
"""T06: agent environment and run loop with step logging.

Usage:
    python3 -I scripts/agent.py demo SECTIONS.jsonl INDEX_DIR OUT_DIR
    python3 -I scripts/agent.py run  SECTIONS.jsonl INDEX_DIR OUT_DIR ITEMS.jsonl MODEL_ID [REVISION]

demo runs one scripted trajectory (no model needed). run drives an HF model, or
the OpenAI API when MODEL_ID starts with gpt-. REVISION defaults to the pin in
adapters.MODEL_REVISIONS.
ITEMS.jsonl lines: {"item_id": ..., "question": ...}.
Each step is one line in OUT_DIR/<run_id>.steps.jsonl (schemas/v0.1/step_log.json);
each item ends with one line in OUT_DIR/<run_id>.items.jsonl (status, steps).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import chunk_text  # noqa: E402
from schemas import error, validate_call, validator  # noqa: E402

SCHEMA_VERSION = "0.1"
STEP_LIMIT = 8          # pilot may change it (T08)
PAGE_CHARS = 4000       # provisional (D3); frozen after the T08 pilot


class Corpus:
    """Addressable sections (active and inactive), split into pages for read_section."""

    def __init__(self, sections_path, page_chars=PAGE_CHARS):
        rows = (json.loads(line) for line in open(sections_path, encoding="utf-8"))
        self.rows = {r["section_id"]: r for r in rows if r["section_id"]}
        self.ids = set(self.rows)
        self.page_chars = page_chars    # P1 (prereg-abl-v1) changes it; registered: PAGE_CHARS

    def pages(self, section_id):
        return chunk_text(self.rows[section_id]["text"], self.page_chars) or [""]


class Env:
    """search_mode: "fused" (registered), or for ablation A3 "bm25" or "gold" (the item's
    required gold sections first in every search result; set Env.gold before each item)."""

    def __init__(self, corpus, retriever, search_mode="fused"):
        self.corpus, self.retriever, self.search_mode = corpus, retriever, search_mode
        self.gold = []

    def execute(self, call):
        """(tool result, terminal?) for one parsed call. Invalid calls return errors (D8)."""
        err = validate_call(call, known_ids=self.corpus.ids)
        if err:
            return err, False
        name, args = call["name"], call["arguments"]
        if name == "search":
            if self.search_mode == "gold":
                return self.retriever.search(args["query"], first=self.gold), False
            if self.search_mode == "bm25":
                return self.retriever.search(args["query"], mode="bm25"), False
            return self.retriever.search(args["query"]), False
        if name == "read_section":
            sid, page = args["section_id"], args.get("page", 1)
            pages = self.corpus.pages(sid)
            if page > len(pages):
                return error(name, "page_out_of_range", f"page {page} of {len(pages)}"), False
            row = self.corpus.rows[sid]
            return {"tool": name, "section_id": sid, "heading": row["heading"],
                    "status": row["status"], "page": page, "n_pages": len(pages),
                    "text": pages[page - 1]}, False
        return {"tool": name, "accepted": True}, True


class StepLogger:
    """Writes step and item records; every step record is checked against the schema."""

    def __init__(self, out_dir, run_id):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.steps_path = out_dir / f"{run_id}.steps.jsonl"
        self.items_path = out_dir / f"{run_id}.items.jsonl"
        if self.steps_path.exists() or self.items_path.exists():
            raise SystemExit(f"run {run_id} already has logs in {out_dir}; use a new run_id")
        self.check = validator("step_log")

    def step(self, record):
        errors = list(self.check.iter_errors(record))
        if errors:
            raise ValueError(f"step record breaks step_log schema: {errors[0].message}")
        with open(self.steps_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def item(self, record):
        with open(self.items_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class ContextExceeded(Exception):
    """The next prompt would not fit in the context budget."""


def run_item(env, policy, item, logger, run, parse, step_limit=STEP_LIMIT):
    """Run one item to a terminal call, the step limit, or the context budget.

    run: dict with run_id, model_id, model_revision, adapter_id, seed.
    parse: raw model output -> canonical call or None.
    Returns the item record: status in answered / abstained / step_limit / context_exceeded.
    """
    policy.start(item)
    status, steps = "step_limit", 0
    for step in range(1, step_limit + 1):
        try:
            out = policy.act()
        except ContextExceeded:
            status = "context_exceeded"
            break
        call = parse(out["raw_output"])
        if call is None:
            result, terminal = error(None, "parse_error", "no tool call found in output"), False
        else:
            result, terminal = env.execute(call)
        steps = step
        logger.step({
            "schema_version": SCHEMA_VERSION, **run, "item_id": item["item_id"], "step": step,
            "prompt_sha256": out["prompt_sha256"], "raw_output": out["raw_output"],
            "parsed_call": call if call is not None and validator("tools").is_valid(call) else None,
            "valid": "error" not in result, "tool_result": result,
            "tokens": out["tokens"], "latency_ms": out["latency_ms"],
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **({"response": out["response"]} if "response" in out else {}),
        })
        policy.observe(result)
        if terminal:
            status = "answered" if call["name"] == "answer_with_citations" else "abstained"
            break
    record = {"run_id": run["run_id"], "item_id": item["item_id"], "status": status, "steps": steps}
    logger.item(record)
    return record


def demo(sections, index_dir, out_dir):
    """One scripted trajectory: search, read the section, answer with a citation."""
    from adapters import ScriptedPolicy, parse_output
    from retriever import Retriever
    corpus = Corpus(sections)
    env = Env(corpus, Retriever(sections, index_dir))
    item = {"item_id": "demo-0001",
            "question": "A debt collector contacted me. How many days do I have to dispute the debt?"}
    plan = [
        {"name": "search", "arguments": {"query": item["question"]}},
        {"name": "read_section", "arguments": {"section_id": "15 USC 1692g"}},
        {"name": "answer_with_citations", "arguments": {
            "claims": [{"slot": "deadline", "value": {"number": 30, "unit": "days"}}],
            "citations": ["15 USC 1692g"]}},
    ]
    run = {"run_id": "demo-scripted", "model_id": "scripted", "model_revision": "v0",
           "adapter_id": None, "seed": 0}
    logger = StepLogger(out_dir, run["run_id"])
    record = run_item(env, ScriptedPolicy(plan), item, logger, run, parse_output)
    print(json.dumps(record))
    print(f"steps: {logger.steps_path}")


def main(argv):
    if len(argv) < 5 or argv[1] not in ("demo", "run"):
        print(__doc__)
        return 2
    if argv[1] == "demo":
        demo(*argv[2:5])
        return 0
    from adapters import MODEL_REVISIONS, HFPolicy, OpenAIPolicy, parse_output
    from retriever import Retriever
    sections, index_dir, out_dir, items_path, model_id = argv[2:7]
    env = Env(Corpus(sections), Retriever(sections, index_dir))
    if model_id.startswith("gpt-"):
        revision = f"api-{datetime.now(timezone.utc):%Y-%m-%d}"   # no dated snapshot exists
        policy = OpenAIPolicy(model_id)
    else:
        revision = argv[7] if len(argv) > 7 else MODEL_REVISIONS[model_id]
        policy = HFPolicy(model_id, revision)
    run = {"run_id": f"{model_id.split('/')[-1]}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}",
           "model_id": model_id, "model_revision": revision, "adapter_id": None, "seed": 0}
    logger = StepLogger(out_dir, run["run_id"])
    for line in open(items_path, encoding="utf-8"):
        if line.strip():
            print(json.dumps(run_item(env, policy, json.loads(line), logger, run, parse_output)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
