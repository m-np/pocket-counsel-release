#!/usr/bin/env python3
"""T07: check the GPU and each model before any real run.

Usage:
    python -I scripts/gpu_check.py          # smallest model of each family
    python -I scripts/gpu_check.py --all    # all 6 sizes

For each model: load at the pinned revision, generate greedily, attach LoRA,
and run one backward pass. Prints a table and writes $PC_DATA/runs/gpu_check-<time>.json.
A model that fails is reported and the check moves on.
"""
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import LORA_TARGETS, MODEL_REVISIONS, SYSTEM_PROMPT, TOOL_SPECS, tool_message_mode  # noqa: E402

SMOKE = ["facebook/MobileLLM-R1-140M", "tiiuae/Falcon-H1-0.5B-Instruct"]
NEW_TOKENS = 64


def check_model(model_id):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = MODEL_REVISIONS[model_id]
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, device_map={"": 0},
                                                 torch_dtype=torch.bfloat16)
    load_s = time.perf_counter() - t
    model.eval()
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "How many days do I have to dispute a debt?"}]
    prompt = tok.apply_chat_template(msgs, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(0)
    n = enc["input_ids"].shape[1]
    t = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=NEW_TOKENS, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen_s = time.perf_counter() - t
    new = int(out.shape[1] - n)
    model.train()
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS,
                                          task_type="CAUSAL_LM"))
    ids = enc["input_ids"][:, :256]
    pm(input_ids=ids, labels=ids).loss.backward()
    train = [p for p in pm.parameters() if p.requires_grad]
    frozen = sum(p.grad is not None for p in pm.parameters() if not p.requires_grad)
    return {"model_id": model_id, "revision": rev, "ok": frozen == 0, "tool_mode": tool_message_mode(tok),
            "load_s": round(load_s, 1), "prompt_tokens": n, "tokens_per_s": round(new / gen_s, 1),
            "lora_params": sum(p.numel() for p in train),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "sample": tok.decode(out[0, n:], skip_special_tokens=False)[:160]}


def main(argv):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible to torch")
    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)} | "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
    results = []
    for mid in (list(MODEL_REVISIONS) if "--all" in argv else SMOKE):
        try:
            r = check_model(mid)
        except Exception as e:
            r = {"model_id": mid, "ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
        gc.collect()
        torch.cuda.empty_cache()
    out = Path(os.environ["PC_DATA"]) / "runs" / f"gpu_check-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\n{sum(r['ok'] for r in results)} of {len(results)} models ok. Wrote {out}")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
