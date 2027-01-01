#!/usr/bin/env python3
"""M2 (T22): run the agent with a fine-tuned LoRA adapter on dev or test items.

Usage (GPU instance):
    python -I scripts/eval_lora.py MODEL_ID ADAPTER_DIR SECTIONS.jsonl INDEX_DIR OUT_DIR SEED SPLIT ITEMS.jsonl [...] \
        [--run-id ID [--resume]] [--corpus t42] [--search bm25|gold] [--step-limit N] [--page-chars N] \
        [--constrained] [--tools-in-prompt]

--tools-in-prompt (review item C2, untrained models only): if the chat template drops the tool
definitions (SmolLM2), add them to the system prompt. Registered runs do not use it.

Ablation settings (docs/preregistration-abl-v1.md); each default is the registered value:
--search bm25 (A3a) ranks by BM25 only; --search gold (A3b) puts the item's required gold
sections first in every search result. --step-limit (A6, default 8). --page-chars (P1,
default 4000). --constrained (A5) decodes each step under adapters.call_schema(). The
settings of a run are written to OUT_DIR/<run_id>.settings.json (the step log keeps only
the registered run fields).

--corpus t42 (prereg-t42-v1): the system prompt names Titles 15, 18, 29 and 42; pass the
four-title SECTIONS and INDEX_DIR. Default v0 is the registered prompt, unchanged.

--run-id fixes the run ID (default: model, split, seed, and the start time). With --resume,
a run whose logs exist continues: items with an item record are kept and not run again,
and steps of an item without one (cut off mid-item) are dropped first.

SPLIT is dev or test. T2 to T5 items only; T1 is not an agent run. ADAPTER_DIR "none" runs
the base model. Uses the frozen agent loop and HFPolicy, with greedy decoding and the full
search index. Score the logs with score_run.py.

Pre-registration, section 8: an out-of-memory error is retried up to 3 more times, from the
first step of the item, and the steps of a failed attempt are not kept. After that the item is logged
with status infra_failed and counts as failed. A context_exceeded item also counts as failed.
No item is left out.

Falcon-H1 always runs the naive (reference) Mamba path here: the fast path failed the
fast-path check (18 of 20 dev pilot items matched, 2026-11-09), so scored outputs never
come from the CUDA kernels, even when they are installed for training.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MAX_RETRIES = 3
TYPES = ("T2", "T3", "T4", "T5")


class ItemBuffer:
    """Holds one item's records, so a failed attempt writes nothing."""

    def __init__(self):
        self.steps, self.items = [], []

    def step(self, record):
        self.steps.append(record)

    def item(self, record):
        self.items.append(record)

    def flush_to(self, logger):
        for s in self.steps:
            logger.step(s)
        for r in self.items:
            logger.item(r)


def is_infra_failure(exc):
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def run_with_retries(run_one, item, logger, run, on_retry=lambda: None):
    """Run one item. run_one(item, buffer) -> item record. Returns the logged record."""
    for attempt in range(MAX_RETRIES + 1):
        buf = ItemBuffer()
        try:
            record = run_one(item, buf)
        except Exception as exc:
            if not is_infra_failure(exc):
                raise
            on_retry()
            continue
        buf.flush_to(logger)
        return record
    record = {"run_id": run["run_id"], "item_id": item["item_id"], "status": "infra_failed", "steps": 0}
    logger.item(record)
    return record


def resume_logs(steps_path, items_path):
    """IDs of finished items. Rewrites the steps file without steps of unfinished items."""
    steps_path, items_path = Path(steps_path), Path(items_path)
    done = set()
    if items_path.exists():
        done = {json.loads(line)["item_id"] for line in open(items_path, encoding="utf-8") if line.strip()}
    if steps_path.exists():
        keep = [line for line in open(steps_path, encoding="utf-8")
                if line.strip() and json.loads(line)["item_id"] in done]
        tmp = steps_path.with_suffix(".tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        tmp.replace(steps_path)
    return done


def open_logger(out_dir, run_id, resume):
    """agent.StepLogger; with resume, the same logger without its "logs must not exist" check
    (agent.py is frozen, so the check is skipped here, not changed there)."""
    from agent import StepLogger
    if not resume:
        return StepLogger(out_dir, run_id)
    from schemas import validator
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    logger = StepLogger.__new__(StepLogger)
    logger.steps_path = Path(out_dir) / f"{run_id}.steps.jsonl"
    logger.items_path = Path(out_dir) / f"{run_id}.items.jsonl"
    logger.check = validator("step_log")
    return logger


def split_flags(argv):
    """(positional args, run_id or None, resume)."""
    args, run_id, resume, i = [], None, False, 0
    while i < len(argv):
        if argv[i] == "--run-id":
            run_id, i = argv[i + 1], i + 2
        elif argv[i] == "--resume":
            resume, i = True, i + 1
        else:
            args, i = args + [argv[i]], i + 1
    if resume and not run_id:
        raise SystemExit("--resume needs --run-id")
    return args, run_id, resume


def select_items(items, split):
    return [it for it in items if it["split"] == split and it["type"] in TYPES]


def corpus_flag(argv):
    """(argv without --corpus NAME, NAME or "v0"). prereg-t42-v1: --corpus t42."""
    if "--corpus" not in argv:
        return argv, "v0"
    i = argv.index("--corpus")
    return argv[:i] + argv[i + 2:], argv[i + 1]


ABL_FLAGS = {"--search": str, "--step-limit": int, "--page-chars": int}
ABL_DEFAULTS = {"search": "fused", "step_limit": 8, "page_chars": 4000, "constrained": False}


def abl_flags(argv):
    """(argv without the ablation flags, settings dict with the registered defaults filled in)."""
    out, settings, i = [], dict(ABL_DEFAULTS), 0
    while i < len(argv):
        if argv[i] in ABL_FLAGS:
            settings[argv[i][2:].replace("-", "_")] = ABL_FLAGS[argv[i]](argv[i + 1])
            i += 2
        elif argv[i] == "--constrained":
            settings["constrained"], i = True, i + 1
        else:
            out, i = out + [argv[i]], i + 1
    if settings["search"] not in ("fused", "bm25", "gold"):
        raise SystemExit("--search must be bm25 or gold")
    return out, settings


def gold_sections(item):
    """Required gold sections of an item ([] if it has none, e.g. T5)."""
    return list(item.get("gold", {}).get("required", []))


def run_fields(model_id, rev, adapter_path, seed, run_id):
    """The run fields copied into every step record. Only step_log schema fields: the corpus
    is not one, so a --corpus t42 run is named by its run ID (t42_runner.py) instead."""
    return {"run_id": run_id, "model_id": model_id, "model_revision": rev,
            "adapter_id": Path(adapter_path).parent.name if adapter_path else None, "seed": int(seed)}


def main(argv):
    tools_in_prompt = "--tools-in-prompt" in argv
    argv = [a for a in argv if a != "--tools-in-prompt"]
    argv, corpus = corpus_flag(argv)
    argv, settings = abl_flags(argv)
    argv, run_id, resume = split_flags(argv)
    if len(argv) < 9 or argv[7] not in ("dev", "test"):
        print(__doc__)
        return 2
    import torch
    from transformers.models.falcon_h1 import modeling_falcon_h1
    modeling_falcon_h1.is_fast_path_available = False   # reference path for every scored run
    from adapters import CORPUS_TITLES, MODEL_REVISIONS, HFPolicy, parse_output, system_prompt
    from agent import Corpus, Env, run_item
    from retriever import Retriever
    model_id, adapter, sections, index_dir, out_dir, seed, split = argv[1:8]
    items = select_items([json.loads(line) for p in argv[8:] for line in open(p, encoding="utf-8") if line.strip()], split)
    adapter_path = None if adapter == "none" else adapter
    rev = MODEL_REVISIONS[model_id]
    env = Env(Corpus(sections, page_chars=settings["page_chars"]), Retriever(sections, index_dir),
              search_mode=settings["search"])
    if corpus not in CORPUS_TITLES:
        raise SystemExit(f"--corpus must be one of {sorted(CORPUS_TITLES)}")
    policy = HFPolicy(model_id, rev, adapter_path=adapter_path, prompt=system_prompt(corpus),
                      constrained=settings["constrained"])
    if tools_in_prompt:
        from adapters import TOOL_SPECS
        from rtr_eval import tools_text
        policy.system_prompt += tools_text(policy.tok, TOOL_SPECS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run = run_fields(model_id, rev, adapter_path, seed, run_id or f"{model_id.split('/')[-1]}-{split}-s{seed}-{stamp}")
    print(f"corpus {corpus}: {CORPUS_TITLES[corpus]}; settings {json.dumps(settings)}", flush=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{run['run_id']}.settings.json").write_text(json.dumps({"corpus": corpus, **settings}))
    done = set()
    if resume:
        done = resume_logs(Path(out_dir) / f"{run['run_id']}.steps.jsonl", Path(out_dir) / f"{run['run_id']}.items.jsonl")
        print(f"resume {run['run_id']}: {len(done)} items done before", flush=True)
    logger = open_logger(out_dir, run["run_id"], resume)
    for n, item in enumerate(items, 1):
        if item["item_id"] in done:
            continue
        env.gold = gold_sections(item)
        record = run_with_retries(lambda it, buf: run_item(env, policy, it, buf, run, parse_output,
                                                           step_limit=settings["step_limit"]),
                                  item, logger, run, on_retry=torch.cuda.empty_cache)
        print(f"{n}/{len(items)} {json.dumps(record)}", flush=True)
    print("logs:", logger.steps_path, logger.items_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
