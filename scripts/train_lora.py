#!/usr/bin/env python3
"""M2 (T21): LoRA fine-tuning, one recipe for every model size (pre-registration, section 5).

Usage (GPU instance):
    python -I scripts/train_lora.py MODEL_ID OUT_DIR TRAIN.jsonl DEV.jsonl SUBSETS.json SUBSET_SIZE \
        --lr 2e-4 --seed 0 [--epochs 5] [--batch 8] [--micro M] [--limit N]

TRAIN and DEV come from build_finetune.py. SUBSETS holds the nested item-ID lists; SUBSET_SIZE
is one of its keys (2000, 4000, 8000). --limit keeps the first N train and dev examples, for
the "loss falls on a 100-example run" check only. --micro splits each batch into pieces of
M examples with gradient accumulation; the loss is weighted by label tokens, so the update
equals one batch of --batch examples (needed when a batch does not fit in GPU memory).

The loss covers only the assistant turns, including the end-of-turn tokens: the model
learns the calls, not the prompts and tool results. Conversations go through each
model's own chat template, with the study's tool definitions, the same as at eval.
After each epoch the script computes the dev loss, and it saves the adapter when the dev
loss is the best so far. It stops after an epoch with no improvement (patience 1).
OUT_DIR/train_log.jsonl has one row per epoch, with seconds and peak GPU memory.

--resume (M3): after each epoch the script also saves OUT_DIR/resume (the adapter, the
optimizer state, the dev losses, and the random state). A rerun with --resume continues
after the last finished epoch, so a stopped instance loses at most one epoch. The batch
order of each epoch depends only on the seed and the epoch, so a resumed run trains on
the same batches as a run that did not stop.

Ablations (docs/preregistration-abl-v1.md): --rank R trains LoRA rank R with alpha 2R (A4;
default 16, alpha 32). --full trains every weight instead (A4): float32 weights, bfloat16
autocast, lr from FULL_LRS; OUT_DIR/adapter then holds a full model in bfloat16 (eval knows
it by its config.json) and the resume point keeps the float32 weights. Base checkpoints (A2)
use their post-trained sibling's tokenizer and template (adapters.tokenizer_source).
"""
import argparse
import contextlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import (CONTEXT_BUDGET, MODEL_REVISIONS, TOOL_SPECS, lora_targets, pad_id_for,  # noqa: E402
                      tokenizer_source, tool_message_mode)

IGNORE = -100
LORA_R, LORA_ALPHA = 16, 32
LORA_LRS = (1e-4, 2e-4, 5e-4)     # pre-registration, section 5
FULL_LRS = (1e-5, 2e-5, 5e-5)     # A4 full fine-tuning (prereg-abl-v1)


def for_template(messages, mode):
    """Messages as this tokenizer's template needs them (see adapters.tool_message_mode)."""
    if mode == "str":
        return messages
    if mode == "user":   # no tool role: the result's JSON string in a user turn (adapters.tool_message)
        return [{"role": "user", "content": m["content"]} if m["role"] == "tool" else m for m in messages]
    return [{**m, "content": json.loads(m["content"])} if m["role"] == "tool" else m for m in messages]


def ids_of(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def encode(tok, messages, mode, max_len=CONTEXT_BUDGET):
    """(input_ids, labels). Labels are IGNORE outside the assistant turns.

    Raises ValueError if the template does not render each turn as a prefix of the next
    render (the labels would then be misplaced) or the example is longer than max_len.
    """
    msgs = for_template(messages, mode)
    render = lambda part, gen: tok.apply_chat_template(part, tools=TOOL_SPECS, add_generation_prompt=gen,  # noqa: E731
                                                       tokenize=False)
    whole = render(msgs, False)
    input_ids = ids_of(tok, whole)
    if len(input_ids) > max_len:
        raise ValueError(f"{len(input_ids)} tokens > {max_len}")
    labels = [IGNORE] * len(input_ids)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt, full = render(msgs[:i], True), render(msgs[:i + 1], False)
        if not full.startswith(prompt) or not whole.startswith(full):
            raise ValueError(f"chat template is not prefix-stable at message {i}")
        start, end = ids_of(tok, prompt), ids_of(tok, full)
        if input_ids[:len(end)] != end or end[:len(start)] != start:
            raise ValueError(f"tokens are not prefix-stable at message {i}")
        labels[len(start):len(end)] = input_ids[len(start):len(end)]
    return input_ids, labels


def pad_batch(rows, pad_id):
    """Right-pad [(input_ids, labels)] -> plain lists for input_ids, attention_mask, labels."""
    n = max(len(ids) for ids, _ in rows)
    return {"input_ids": [ids + [pad_id] * (n - len(ids)) for ids, _ in rows],
            "attention_mask": [[1] * len(ids) + [0] * (n - len(ids)) for ids, _ in rows],
            "labels": [lab + [IGNORE] * (n - len(lab)) for _, lab in rows]}


PROGRESS_EVERY = 25        # optimizer steps between progress lines (stdout only)


def progress_line(epoch, step, total, losses, seconds):
    """One stdout line during an epoch: step, mean batch loss so far, elapsed and ETA in minutes.
    Visibility only: nothing here changes training or train_log.jsonl."""
    eta = seconds / step * (total - step) if step else 0.0
    return (f"epoch {epoch} step {step}/{total} loss {sum(losses) / len(losses):.4f} "
            f"elapsed {seconds / 60:.1f} min eta {eta / 60:.1f} min")


def batches(rows, size, seed=None):
    """Batches in file order, or in a seeded shuffle."""
    order = list(range(len(rows)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    return [[rows[i] for i in order[p:p + size]] for p in range(0, len(order), size)]


def label_tokens(labels):
    """Tokens that count in the loss: labels after the one-token shift, not IGNORE."""
    return sum(y != IGNORE for row in labels for y in row[1:])


def micro_parts(part, micro):
    """[(rows, weight)]: pieces of a batch; weight = share of the batch's label tokens."""
    total = label_tokens([lab for _, lab in part])
    pieces = [part[i:i + micro] for i in range(0, len(part), micro)]
    return [(p, label_tokens([lab for _, lab in p]) / total) for p in pieces]


def should_stop(dev_losses):
    """Patience 1: stop when the latest dev loss is not better than the best before it."""
    return len(dev_losses) >= 2 and dev_losses[-1] >= min(dev_losses[:-1])


def select(examples, ids):
    keep = set(ids)
    out = [ex for ex in examples if ex["item_id"] in keep]
    if len(out) != len(keep):
        raise ValueError(f"subset has {len(keep)} IDs, found {len(out)} examples")
    return out


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def mean_loss(model, rows, batch, pad_id, device, micro=None, amp=contextlib.nullcontext):
    """Mean loss per batch, in eval mode; each batch in pieces of micro, weighted by tokens."""
    import torch
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad(), amp():
        for part in batches(rows, batch):
            for piece, weight in micro_parts(part, micro or batch):
                b = {k: torch.tensor(v, device=device) for k, v in pad_batch(piece, pad_id).items()}
                total += float(model(**b).loss) * weight
            n += 1
    return total / n


def load_model(model_id, gpu, full=False):
    """(tokenizer, base model, revision) at the pinned revision. full: float32 weights (A4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = MODEL_REVISIONS[model_id]
    tok_id, tok_rev = tokenizer_source(model_id)
    tok = AutoTokenizer.from_pretrained(tok_id, revision=tok_rev)
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, device_map={"": 0} if gpu else None,
                                                torch_dtype=torch.bfloat16 if gpu and not full else torch.float32)
    return tok, base, rev


def save_best(model, path, full):
    """The best model so far: the LoRA adapter, or (full) the whole model in bfloat16."""
    import torch
    if not full:
        model.save_pretrained(path)
        return
    model.save_pretrained(path, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})


RESUME = "resume"          # OUT_DIR/resume: last finished epoch (adapter, optimizer, losses, RNG)


def kept_rows(log_path, last_epoch):
    """Log rows up to last_epoch; rows of an epoch that did not finish are dropped."""
    if not Path(log_path).exists():
        return []
    rows = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    return [r for r in rows if r["epoch"] <= last_epoch]


def save_resume(model, opt, out, epoch, dev_losses):
    """Write the resume point for a finished epoch; replace the old one only when complete."""
    import shutil
    import torch
    tmp, final = out / (RESUME + ".tmp"), out / RESUME
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    full = not hasattr(model, "peft_config")
    if not full:
        model.save_pretrained(tmp)
    state = {"epoch": epoch, "dev_losses": dev_losses, "opt": opt.state_dict(), "rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             **({"model": model.state_dict()} if full else {})}
    torch.save(state, tmp / "state.pt")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


def load_resume(model, opt, out):
    """Restore the last finished epoch into model and opt. Returns (epoch, dev_losses), or
    (0, []) if there is no resume point."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    final = out / RESUME
    if not (final / "state.pt").exists():
        return 0, []
    state = torch.load(final / "state.pt", weights_only=False)
    if "model" in state:     # full fine-tuning (A4)
        model.load_state_dict(state["model"])
    else:
        set_peft_model_state_dict(model, load_file(str(final / "adapter_model.safetensors")))
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["epoch"], state["dev_losses"]


def train(args, load=load_model):
    """Train, or with args.resume continue from OUT_DIR/resume. Returns 0."""
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    gpu = torch.cuda.is_available()
    full = getattr(args, "full", False)
    tok, base, rev = load(args.model_id, gpu, full) if full else load(args.model_id, gpu)
    pad_id = pad_id_for(tok, base.get_input_embeddings().num_embeddings)
    mode = tool_message_mode(tok)
    subset = json.load(open(args.subsets))[args.subset_size]
    train_ex, dev_ex = select(read_jsonl(args.train), subset), read_jsonl(args.dev)
    if args.limit:
        train_ex, dev_ex = train_ex[:args.limit], dev_ex[:args.limit]
    train_rows = [encode(tok, ex["messages"], mode) for ex in train_ex]
    dev_rows = [encode(tok, ex["messages"], mode) for ex in dev_ex]
    if getattr(args, "grad_ckpt", False):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    rank = getattr(args, "rank", None) or LORA_R
    model = base if full else get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank,   # 16 -> LORA_ALPHA
                                                              target_modules=lora_targets(base), task_type="CAUSAL_LM"))
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if full and gpu else contextlib.nullcontext
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done, dev_losses = load_resume(model, opt, out) if args.resume else (0, [])
    rows = kept_rows(out / "train_log.jsonl", done)
    if done:
        print(f"resumed after epoch {done}, dev losses {dev_losses}", flush=True)
    with open(out / "train_log.jsonl", "w", encoding="utf-8") as log:
        log.writelines(json.dumps(r) + "\n" for r in rows)
        log.flush()
        if should_stop(dev_losses):
            return 0
        for epoch in range(done + 1, args.epochs + 1):
            t = time.perf_counter()
            model.train()
            losses = []
            parts = batches(train_rows, args.batch, seed=args.seed + epoch)
            for step, part in enumerate(parts, 1):
                batch_loss = 0.0
                for piece, weight in micro_parts(part, args.micro or args.batch):
                    b = {k: torch.tensor(v, device=model.device) for k, v in pad_batch(piece, pad_id).items()}
                    with amp():
                        loss = model(**b).loss * weight
                    loss.backward()
                    batch_loss += float(loss.detach())
                opt.step()
                opt.zero_grad()
                losses.append(batch_loss)
                if step % PROGRESS_EVERY == 0 or step == len(parts):
                    print(progress_line(epoch, step, len(parts), losses, time.perf_counter() - t), flush=True)
            dev_losses.append(mean_loss(model, dev_rows, args.batch, pad_id, model.device, args.micro, amp))
            row = {"model_id": args.model_id, "revision": rev, "seed": args.seed, "lr": args.lr, "subset": args.subset_size,
                   "batch": args.batch, "micro": args.micro or args.batch, "epoch": epoch, "n_train": len(train_rows),
                   "first_loss": losses[0], "train_loss": sum(losses) / len(losses), "dev_loss": dev_losses[-1],
                   "seconds": round(time.perf_counter() - t, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if gpu else None}
            if dev_losses[-1] == min(dev_losses):
                save_best(model, out / "adapter", full)
            log.write(json.dumps(row) + "\n")      # before the resume point: a row without one is dropped
            log.flush()
            print(json.dumps(row), flush=True)
            if args.resume:
                save_resume(model, opt, out, epoch, dev_losses)
            if should_stop(dev_losses):
                break
    return 0


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model_id", "out_dir", "train", "dev", "subsets", "subset_size"):
        p.add_argument(name)
    p.add_argument("--lr", type=float, required=True, help=f"LoRA: one of {LORA_LRS}; --full: one of {FULL_LRS}")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--grad-ckpt", action="store_true",
                   help="gradient checkpointing: less memory, same gradients (extension, for 7B models)")
    p.add_argument("--resume", action="store_true",
                   help="save a resume point after each epoch and continue from OUT_DIR/resume if it exists")
    p.add_argument("--rank", type=int, help="LoRA rank, alpha 2 x rank (A4; default 16, alpha 32)")
    p.add_argument("--full", action="store_true", help="full fine-tuning (A4)")
    args = p.parse_args(argv[1:])
    if args.lr not in (FULL_LRS if args.full else LORA_LRS):
        p.error(f"--lr {args.lr} is not in {FULL_LRS if args.full else LORA_LRS}")
    if args.full and args.rank:
        p.error("--rank is for LoRA; --full trains every weight")
    return train(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
