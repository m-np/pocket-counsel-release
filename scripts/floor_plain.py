#!/usr/bin/env python3
"""M1 gate: floor (b), plain-answer version: what a small base model knows with no retrieval.

Usage (GPU instance):
    python -I scripts/floor_plain.py [--no-unknown] MODEL_ID OUT.jsonl BATCH MAX_NEW ITEMS.jsonl [...]

No tools and no tool format: the model replies with only the value, or "unknown". The
tool-format run (floor_nosearch.py) showed that an untrained MobileLLM-R1 rarely finishes
a valid call, so it could not measure knowledge. For MobileLLM-R1 the prompt ends with a
closed <think> block, so the tokens go to the answer. Test items only; T1 is skipped.
An answerable item passes if the value in the first line of the reply matches the gold
(numbers compare as numbers). A T5 item passes if the reply is "unknown". Rows are
written after each batch, so a crash keeps what is done.

--no-unknown (knowledge rerun, decisions 2026-11-09): the prompt drops the "unknown" option
and asks for a best guess, so a model that refuses everything cannot hide its knowledge.
T5 items are skipped (they need abstention); the refusal rate on T2 to T4 is still reported.
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import MODEL_REVISIONS  # noqa: E402
from floor_nosearch import batches  # noqa: E402
from frontier_probe import group  # noqa: E402
from scoring import PRISON_SLOTS, USD_SLOTS, check_answer, normalize  # noqa: E402

SYSTEM = ("You answer questions about US federal statutes from memory. You have no tools and no documents. "
          "Reply with only the answer and nothing else: for a prison term, the number of years or life; for a fine "
          "or amount, the dollars; for a time limit, the number and its unit (days, months or years); for a "
          "yes-or-no question, yes or no. If you do not know, reply: unknown")
SYSTEM_NO_UNKNOWN = ("You answer questions about US federal statutes from memory. You have no tools and no "
                     "documents. Reply with only the answer and nothing else: for a prison term, the number of "
                     "years or life; for a fine or amount, the dollars; for a time limit, the number and its unit "
                     "(days, months or years); for a yes-or-no question, yes or no. If you are not sure, give your "
                     "best guess.")
EMPTY_THINK = "<think>\n\n</think>\n\n"
NUM = r"(\d+(?:\.\d+)?)"


def number(text):
    x = float(text)
    return int(x) if x.is_integer() else x


def first_line(raw):
    """The first reply line with content; a bare "**Answer:**" label moves on to the next line."""
    for line in raw.split("</think>")[-1].splitlines():
        clean = re.sub(r"^answer\s*:\s*", "", line.replace("*", "").strip(), flags=re.I).strip()
        if clean:
            return normalize(clean)
    return ""


def is_unknown(line):
    return bool(re.search(r"\bunknown\b|\bdo not know\b|\bdon't know\b", line))


def parse_plain(slot, line):
    """The typed value of one reply line for this slot, or None."""
    if slot in PRISON_SLOTS:
        if re.search(r"\blife\b", line):
            return "life"
        m = re.search(rf"(?<![\d.$]){NUM}[ -]years?\b", line) or re.fullmatch(rf"{NUM}\.?", line)
        return number(m.group(1)) if m else None
    if slot in USD_SLOTS:
        m = re.search(rf"\$?{NUM}", line)
        return number(m.group(1)) if m else None
    if slot == "deadline":
        m = re.search(rf"{NUM}[ -](?:calendar |business )?(day|month|year)s?\b", line)
        return {"number": number(m.group(1)), "unit": m.group(2) + "s"} if m else None
    if slot == "applies":
        m = re.match(r"(yes|no)\b", line)
        return m.group(1) if m else None
    return None


def judge_reply(item, raw):
    """(pass, line) for one reply."""
    gold, line = item["gold"], first_line(raw)
    if gold["action"] == "abstain":
        return is_unknown(line), line
    if is_unknown(line):
        return False, line
    pred = [{"slot": c["slot"], "value": v} for c in gold["claims"]
            if (v := parse_plain(c["slot"], line)) is not None]
    return check_answer(pred, gold), line


def messages(item, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": item["question"]}]


def select(items, no_unknown=False):
    """Test items, no T1; with no_unknown, also no T5 (only answerable items)."""
    keep = [it for it in items if it["split"] == "test" and it["type"] != "T1"]
    return [it for it in keep if it["type"] != "T5"] if no_unknown else keep


def prompt_text(tok, item, model_id, system=SYSTEM):
    p = tok.apply_chat_template(messages(item, system), add_generation_prompt=True, tokenize=False)
    return p + EMPTY_THINK if "MobileLLM-R1" in model_id else p


def main(argv):
    no_unknown = "--no-unknown" in argv
    argv = [a for a in argv if a != "--no-unknown"]
    system = SYSTEM_NO_UNKNOWN if no_unknown else SYSTEM
    if len(argv) < 6:
        print(__doc__)
        return 2
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.falcon_h1 import modeling_falcon_h1
    modeling_falcon_h1.is_fast_path_available = False   # naive path, as in every scored run (decision A)
    model_id, out_path, batch, max_new = argv[1], argv[2], int(argv[3]), int(argv[4])
    items = [json.loads(line) for p in argv[5:] for line in open(p, encoding="utf-8")]
    items = select(items, no_unknown)
    rev = MODEL_REVISIONS[model_id]
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()
    passed, total, unknown, done = Counter(), Counter(), Counter(), 0
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(out_path, "w", encoding="utf-8") as f:
        for part in batches(items, batch):
            enc = tok([prompt_text(tok, it, model_id, system) for it in part], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, max_new_tokens=max_new, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for it, row in zip(part, out[:, enc["input_ids"].shape[1]:]):
                raw = tok.decode(row, skip_special_tokens=True)
                ok, line = judge_reply(it, raw)
                g = group(it)
                total[g] += 1
                passed[g] += ok
                unknown[g] += is_unknown(line)
                f.write(json.dumps({"model_id": model_id, "revision": rev, "timestamp": stamp, "item_id": it["item_id"],
                                    "group": g, "no_unknown": no_unknown, "pass": ok, "line": line, "raw_output": raw}, ensure_ascii=False) + "\n")
            f.flush()
            done += len(part)
            print(f"{done}/{len(items)}", flush=True)
    print(f"{model_id} (plain answer, no retrieval, base{', no unknown option' if no_unknown else ''})")
    print(f"{'group':9} {'n':>4}  pass  unknown")
    for g in sorted(total):
        print(f"{g:9} {total[g]:4}  {passed[g] / total[g]:.2f}  {unknown[g] / total[g]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
