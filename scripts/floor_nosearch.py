#!/usr/bin/env python3
"""M1 gate: floor (b), a small model with no retrieval (spec section 9, item 3).

Usage (GPU instance):
    python -I scripts/floor_nosearch.py MODEL_ID OUT.jsonl BATCH ITEMS.jsonl [ITEMS.jsonl ...]

Base model (no fine-tuning), pinned revision (adapters.MODEL_REVISIONS). Each test item
is one turn: the closed-book instructions and the question, with only the
answer_with_citations and abstain tools in the chat template. Greedy, MAX_NEW_TOKENS per
item, batched with left padding. The output is parsed with the study's one parser and
scored like the frontier closed-book probe: an answerable item passes if the value is
right (citations not needed); a T5 item passes if the model abstains. T1 items are
skipped. The floor must score low; if not, the items are guessable for small models.
"""
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import MAX_NEW_TOKENS, MODEL_REVISIONS, TOOL_SPECS, parse_output  # noqa: E402
from frontier_probe import CLOSED, group, score  # noqa: E402

TOOLS = [t for t in TOOL_SPECS if t["function"]["name"] in ("answer_with_citations", "abstain")]


def messages(item):
    return [{"role": "system", "content": CLOSED}, {"role": "user", "content": item["question"]}]


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def tally(items, raws):
    """(passed, total) Counters by group, and one log row per item."""
    passed, total, rows = Counter(), Counter(), []
    for it, raw in zip(items, raws):
        call = parse_output(raw)
        ok = score("closedbook", it, call, [], {}, set())
        g = group(it)
        total[g] += 1
        passed[g] += ok
        rows.append({"item_id": it["item_id"], "group": g, "pass": ok, "call": call, "raw_output": raw})
    return passed, total, rows


def generate(model_id, items, batch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = MODEL_REVISIONS[model_id]
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()
    raws = []
    for part in batches(items, batch):
        prompts = [tok.apply_chat_template(messages(it), tools=TOOLS, add_generation_prompt=True, tokenize=False)
                   for it in part]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, temperature=None,
                                 top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            raws.append(tok.decode(row, skip_special_tokens=True))
        print(f"{len(raws)}/{len(items)}", flush=True)
    return raws, rev


def main(argv):
    if len(argv) < 5:
        print(__doc__)
        return 2
    model_id, out_path, batch = argv[1], argv[2], int(argv[3])
    items = [json.loads(line) for p in argv[4:] for line in open(p, encoding="utf-8")]
    items = [it for it in items if it["split"] == "test" and it["type"] != "T1"]
    raws, rev = generate(model_id, items, batch)
    passed, total, rows = tally(items, raws)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"model_id": model_id, "revision": rev, "timestamp": stamp, **r},
                               ensure_ascii=False) + "\n")
    print(f"{model_id} (no retrieval, base)")
    for g in sorted(total):
        print(f"{g:9} {total[g]:4}  {passed[g] / total[g]:.2f}")
    print("parsed calls:", sum(r["call"] is not None for r in rows), "of", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
