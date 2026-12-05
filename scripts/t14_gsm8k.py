#!/usr/bin/env python3
"""T14: reproduce MobileLLM-R1-140M's published GSM8K score (model card: 4.1, 0-shot pass@1).

Usage (GPU instance, in .venv-t14, which has the datasets package):
    python -I scripts/t14_gsm8k.py OUT.jsonl [BATCH] [MAX_NEW]

Setup from the model card: system prompt "Please reason step by step, and put your final
answer within \\boxed{}.", the model's chat template, 0-shot. The card does not give the
decoding or the generation limit; this run uses greedy decoding and MAX_NEW tokens
(default 4,096). A reply passes if the number in its last \\boxed{} equals the gold number
(after "####" in the GSM8K answer). All 1,319 test problems; the dataset revision is
logged. Pass: the published 4.1 is inside the run's 95% interval (Wilson).
Falcon-H1-0.5B-Instruct is reproduced with lm-eval-harness instead (its report: 5-shot,
strict match, lm-eval defaults); see scripts/t14_session.sh.
"""
import json
import math
import re
import sys
from pathlib import Path

MODEL = "facebook/MobileLLM-R1-140M"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
PUBLISHED = 4.1


def boxed(text):
    """Content of the last \\boxed{...}, with nested braces; None if there is none."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def to_number(text):
    """A number from an answer string ("$1,234.00", "\\text{12} apples", "-3"), or None."""
    if text is None:
        return None
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", text).replace(",", "").replace("$", "").replace("\\%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", t)
    if len(m) != 1:
        return None
    return float(m[0])


def gold(answer):
    return float(answer.split("####")[-1].strip().replace(",", ""))


def correct(reply, answer):
    got = to_number(boxed(reply))
    return got is not None and abs(got - gold(answer)) < 1e-6


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    out = Path(argv[1])
    batch = int(argv[2]) if len(argv) > 2 else 32
    max_new = int(argv[3]) if len(argv) > 3 else 4096
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapters import MODEL_REVISIONS
    ds_rev = HfApi().dataset_info("openai/gsm8k").sha
    data = load_dataset("openai/gsm8k", "main", split="test", revision=ds_rev)
    rev = MODEL_REVISIONS[MODEL]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=rev, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    done = {json.loads(line)["i"] for line in open(out)} if out.exists() else set()
    todo = [i for i in range(len(data)) if i not in done]
    for p in range(0, len(todo), batch):
        idx = todo[p:p + batch]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": data[i]["question"]}],
                                           add_generation_prompt=True, tokenize=False) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        with open(out, "a", encoding="utf-8") as f:
            for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                reply = tok.decode(row, skip_special_tokens=True)
                f.write(json.dumps({"i": i, "ok": correct(reply, data[i]["answer"]), "reply": reply[-400:],
                                    "gold": gold(data[i]["answer"])}) + "\n")
        print(f"{min(p + batch, len(todo))}/{len(todo)}", flush=True)
    rows = [json.loads(line) for line in open(out)]
    k, n = sum(r["ok"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    verdict = "PASS" if lo * 100 <= PUBLISHED <= hi * 100 else "FAIL"
    print(json.dumps({"model": MODEL, "revision": rev, "dataset_revision": ds_rev, "n": n, "correct": k,
                      "score": round(100 * k / n, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
                      "published": PUBLISHED, "max_new": max_new, "verdict": verdict}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
