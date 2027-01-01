#!/usr/bin/env python3
"""Review item C2 (b): retrieve-then-read baseline. No agent: one retrieval, one model call.

Usage (GPU instance):
    python -I scripts/rtr_eval.py MODEL_ID SECTIONS.jsonl INDEX_DIR OUT_DIR SPLIT ITEMS.jsonl --run-id ID [--resume]

The untrained model gets the question and the top 5 sections of the frozen retriever (query =
the question, word for word). Each section is shown as one 4,000-character page: the page that
holds the retriever's snippet (page 1 if the snippet is not found). The model then makes one
call, answer_with_citations or abstain, greedy, at most 1,024 new tokens.

The retrieval and the five page reads are done by the script and logged as normal steps, so
the frozen scorer applies unchanged: a shown section counts as read. Only the last step of an
item is model output. An item whose one call is invalid ends as step_limit and fails.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import TOOL_SPECS, HFPolicy, sha256  # noqa: E402
from retriever import TOP_K  # noqa: E402

STEPS = 1 + TOP_K + 1       # scripted search, scripted reads, one model call
FINAL_TOOLS = [t for t in TOOL_SPECS if t["function"]["name"] in ("answer_with_citations", "abstain")]
RTR_PROMPT = """You answer questions about US federal statutes (Titles 15, 18 and 29 of the United States Code).
The user message gives a question and the text of 5 sections found by a search.
Call exactly one tool. Reply with only the tool call, as JSON: {"name": "<tool>", "arguments": {...}}.
Answer only from the section text given, and cite every section you used.
If the sections do not answer the question, call abstain.
Section IDs look like "15 USC 1681c-1"."""


def tools_text(tok, specs):
    """Text that adds the tool definitions to the system prompt, or "" if the chat template shows them.
    SmolLM2's template drops the tools argument; an untrained model then never sees the answer slots."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    text = tok.apply_chat_template(msgs, tools=specs, add_generation_prompt=True, tokenize=False)
    if specs[-1]["function"]["name"] in text:
        return ""
    return "\n\nTools:\n" + "\n".join(json.dumps(t["function"], ensure_ascii=False) for t in specs)


def page_of(snippet, pages):
    """1-based page that holds the start of a search snippet; 1 if none does."""
    lines = [x for x in snippet.splitlines() if x.strip()]
    key = lines[0].strip()[:80] if lines else ""
    return next((i for i, p in enumerate(pages, 1) if key and key in p), 1)


def user_message(question, reads):
    parts = [f"Question: {question}", "Sections:"]
    parts += [f"[{r['section_id']}] {r['heading']} (page {r['page']} of {r['n_pages']})\n{r['text']}" for r in reads]
    return "\n\n".join(parts)


class RTRMixin:
    """Scripted search and reads, then one call of the model below it (super().act())."""
    extra = ""      # tools_text() for this model

    def start(self, item):
        self.question, self.plan, self.reads = item["question"], None, []

    def act(self):
        if self.plan is None:
            return self.scripted({"name": "search", "arguments": {"query": self.question}})
        if self.plan:
            return self.scripted(self.plan.pop(0))
        self.messages = [{"role": "system", "content": RTR_PROMPT + self.extra},
                         {"role": "user", "content": user_message(self.question, self.reads)}]
        return super().act()

    @staticmethod
    def scripted(call):
        raw = json.dumps(call, ensure_ascii=False)
        return {"raw_output": raw, "prompt_sha256": sha256("scripted"),
                "tokens": {"prompt": 0, "completion": 0}, "latency_ms": 0.0}

    def observe(self, result):
        if "error" in result:
            return
        if result["tool"] == "search" and self.plan is None:
            self.plan = [{"name": "read_section", "arguments": {
                "section_id": h["section_id"], "page": page_of(h["snippet"], self.corpus.pages(h["section_id"]))}}
                for h in result["hits"]]
        elif result["tool"] == "read_section":
            self.reads.append(result)


class RTRPolicy(RTRMixin, HFPolicy):
    def __init__(self, model_id, revision, corpus):
        super().__init__(model_id, revision)
        self.corpus, self.extra = corpus, tools_text(self.tok, FINAL_TOOLS)

    def render(self):
        return self.tok.apply_chat_template(self.messages, tools=FINAL_TOOLS, add_generation_prompt=True, tokenize=False)


def main(argv):
    from eval_lora import open_logger, resume_logs, run_fields, run_with_retries, select_items, split_flags
    argv, run_id, resume = split_flags(argv)
    if len(argv) != 7 or argv[5] not in ("dev", "test") or not run_id:
        print(__doc__)
        return 2
    import torch
    from transformers.models.falcon_h1 import modeling_falcon_h1
    modeling_falcon_h1.is_fast_path_available = False   # reference path, as in eval_lora.py
    from adapters import MODEL_REVISIONS, parse_output
    from agent import Corpus, Env, run_item
    from retriever import Retriever
    model_id, sections, index_dir, out_dir, split, items_path = argv[1:7]
    items = select_items([json.loads(x) for x in open(items_path, encoding="utf-8") if x.strip()], split)
    corpus = Corpus(sections)
    env = Env(corpus, Retriever(sections, index_dir))
    policy = RTRPolicy(model_id, MODEL_REVISIONS[model_id], corpus)
    run = run_fields(model_id, MODEL_REVISIONS[model_id], None, 0, run_id)
    out = Path(out_dir)
    done = resume_logs(out / f"{run_id}.steps.jsonl", out / f"{run_id}.items.jsonl") if resume else set()
    logger = open_logger(out_dir, run_id, resume)
    for n, item in enumerate(items, 1):
        if item["item_id"] in done:
            continue
        record = run_with_retries(lambda it, buf: run_item(env, policy, it, buf, run, parse_output, step_limit=STEPS),
                                  item, logger, run, on_retry=torch.cuda.empty_cache)
        print(f"{n}/{len(items)} {json.dumps(record)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
