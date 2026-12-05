#!/usr/bin/env python3
"""Ablation runs (docs/preregistration-abl-v1.md): A1 to A6, A9, and P1 (post hoc, a deviation).

Usage (GPU instance, repo root, inside tmux, venv active, PC_DATA and HF_TOKEN set):
    python -I scripts/abl_runner.py [--only eval|lr|train] [--arm A1 ...] [--v2] [--keep-going] [--list] [--no-sync]

Phases, in the frozen order:
1. eval: arms that reuse the seed 0 M3 adapters (A5 constrained decoding first, so a problem
   with the decoder shows at once; then A3 BM25 only, A3 gold evidence, A6 step limits 4 and 12,
   P1 page size 16,000 on the Title 42 items).
2. lr: the registered learning-rate rule for each new checkpoint (A2 base models, A9 Deep,
   A4 full fine-tuning): 3 rates, 2,000 subset, seed 0, lowest dev loss. No test eval.
3. train: A1 data size, A2 base checkpoints, A4 LoRA rank and full fine-tuning, A9 Deep;
   each job trains, then scores the main test (T2 to T5) and T1.

A job is done when its row is in results/abl/runs.jsonl, so the same command continues
after a stop (training and evals resume). Items are checked against the frozen manifests
before any run. Missing M3 adapters are fetched from HF at their recorded revision.
After each job: adapters (train jobs) and logs to HF, then results/abl to git. A failed
sync does not stop the runner; a failed train or eval does.
--list prints the job plan and exits (no GPU needed).

--v2 (docs/preregistration-abl-v2.md; only after its tag prereg-abl-v2): after the v1 jobs,
in priority order, P2 (multi-page training data, finetune/train_p2.jsonl, scored on the
main test, T1, and Title 42), A1 on Qwen2.5 3B, A4 seeds 1 and 2, then seeds 1 and 2 of the
eval-only arms.
--keep-going (unattended runs): a failed job is written to results/abl/failed.jsonl and
pushed, and the runner moves on; jobs that depend on it fail in turn. A later start retries
every job without a row. After a finished train or lr job, its resume folder is deleted
(the adapter and train log stay), so full fine-tuning cannot fill the disk.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m3_runner as M  # noqa: E402
import t42_runner as T  # noqa: E402

RESULTS = ROOT / "results" / "abl"
M3_ROWS = ROOT / "results" / "m3" / "runs.jsonl"
PHASES = ["eval", "lr", "train"]
V2_FROZEN = True      # frozen: tag prereg-abl-v2
GROUPS = ["T2", "T2 para", "T3", "T4", "T5A", "T5B"]

M140 = "facebook/MobileLLM-R1-140M"
F15 = "tiiuae/Falcon-H1-1.5B-Instruct"
F3 = "tiiuae/Falcon-H1-3B-Instruct"
Q3 = "Qwen/Qwen2.5-3B-Instruct"
M140_BASE = "facebook/MobileLLM-R1-140M-base"
F15_BASE = "tiiuae/Falcon-H1-1.5B-Base"
F15_DEEP = "tiiuae/Falcon-H1-1.5B-Deep-Instruct"
LORA_LRS = [1e-4, 2e-4, 5e-4]
FULL_LRS = [1e-5, 2e-5, 5e-5]
SEEDS = [0, 1, 2]
# micro (gradient-accumulation piece) and gradient checkpointing per new training model;
# the update is always batch 8. Full fine-tuning of Falcon-H1 1.5B keeps float32 weights and
# AdamW state (about 24 GB), so it uses gradient checkpointing (same gradients, less memory).
TRAIN_OPTS = {M140: (2, False), F15: (2, False), M140_BASE: (2, False), F15_BASE: (2, False),
              F15_DEEP: (1, True), ("full", M140): (2, False), ("full", F15): (2, True),
              Q3: (1, False)}   # Qwen2.5 3B: micro 1, as in M3 (results/m3/plan_ext.json)
# Falcon-H1 1.5B Deep (66 layers): micro 2 ran out of the A100's 80 GB on 2026-11-22
# (docs/deviations.md), so micro 1 with gradient checkpointing.
TRAIN_DATA = {"v1": ("train_v1.jsonl", "train_subsets_v1.json"),
              "p2": ("train_p2.jsonl", "train_subsets_p2.json")}   # P2: build_paging.py
P2_SHA256 = {"finetune/train_p2.jsonl": "8a33fae5849e75e26b8c0bacf80f82621ece07b60bec1720862881b8a2afb8ac",
             "items/train_subsets_p2.json": "9278eeee940ca4388eb347b215211e0e39e747cbc44127a1ffd1623028ed44da"}


def check_p2(pc):
    """The P2 files must be the ones frozen in abl-v2 (built by build_paging.py)."""
    import hashlib
    for rel, want in P2_SHA256.items():
        h = hashlib.sha256(Path(pc, rel).read_bytes()).hexdigest()
        if h != want:
            raise ValueError(f"{rel}: sha256 {h[:12]} is not the frozen {want[:12]}")
# The model whose M3 row is the reference for a new checkpoint.
REFERENCE = {M140_BASE: M140, F15_BASE: F15, F15_DEEP: F15}


def short(model_id):
    return model_id.split("/")[-1]


EVAL_ARMS = [("A5", [M140, F15], ["--constrained"], "v0"),
            ("A3-bm25", [M140, F15, F3], ["--search", "bm25"], "v0"),
            ("A3-gold", [M140, F15, F3], ["--search", "gold"], "v0"),
            ("A6-steps4", [M140, F15], ["--step-limit", "4"], "v0"),
            ("A6-steps12", [M140, F15], ["--step-limit", "12"], "v0"),
            ("P1-page16k", [F15, F3, Q3], ["--page-chars", "16000"], "t42")]


def eval_jobs(seeds=(0,)):
    """[(job, arm, model_id, flags, corpus, seed)] for the eval-only arms, in run order."""
    return [(f"{arm}-{short(m)}-s{s}", arm, m, flags, corpus, s)
            for s in seeds for arm, models, flags, corpus in EVAL_ARMS for m in models]


def lr_jobs():
    """[(job, key, model_id, lr, full)]: the learning-rate runs, 2,000 subset, seed 0."""
    out = []
    for key, model, full in [("A2", M140_BASE, False), ("A2", F15_BASE, False), ("A9", F15_DEEP, False),
                             ("A4-full", M140, True), ("A4-full", F15, True)]:
        for lr in (FULL_LRS if full else LORA_LRS):
            out.append((f"lr-{key}-{short(model)}-{lr:.0e}-s0", key, model, lr, full))
    return out


def lr_group(key, model):
    return [j for j in lr_jobs() if j[1] == key and j[2] == model]


def v2_train_jobs(m3_lr):
    """abl-v2 training jobs in priority order: P2, A1 on Qwen2.5 3B, A4 seeds 1 and 2."""
    out = []
    for m in (F15, Q3):
        out += [(f"P2-{short(m)}-s{s}", "P2", m, s, {"subset": "8000", "rank": None, "full": False,
                                                     "lr": m3_lr[m], "data": "p2"}) for s in SEEDS]
    for n in ("2000", "4000"):
        out += [(f"A1-{short(Q3)}-n{n}-s{s}", "A1", Q3, s, {"subset": n, "rank": None, "full": False,
                                                              "lr": m3_lr[Q3]}) for s in SEEDS]
    for s in (1, 2):
        for m in (M140, F15):
            out += [(f"A4-r{r}-{short(m)}-s{s}", "A4", m, s, {"subset": "8000", "rank": r, "full": False,
                                                                "lr": m3_lr[m]}) for r in (4, 64)]
            out.append((f"A4-full-{short(m)}-s{s}", "A4", m, s, {"subset": "8000", "rank": None, "full": True,
                                                                  "lr": ("sweep", "A4-full")}))
    return out


def train_jobs(m3_lr):
    """[(job, arm, model_id, seed, settings)] for the training arms. settings: subset, rank,
    full, and lr (a float, or ("sweep", key) to take from the lr phase)."""
    out = []
    for m in (M140, F15):
        for n in ("2000", "4000"):
            out += [(f"A1-{short(m)}-n{n}-s{s}", "A1", m, s,
                     {"subset": n, "rank": None, "full": False, "lr": m3_lr[m]}) for s in SEEDS]
    for m in (M140_BASE, F15_BASE):
        out += [(f"A2-{short(m)}-s{s}", "A2", m, s, {"subset": "8000", "rank": None, "full": False,
                                                       "lr": ("sweep", "A2")}) for s in SEEDS]
    for m in (M140, F15):
        out += [(f"A4-r{r}-{short(m)}-s0", "A4", m, 0, {"subset": "8000", "rank": r, "full": False, "lr": m3_lr[m]})
                for r in (4, 64)]
        out.append((f"A4-full-{short(m)}-s0", "A4", m, 0, {"subset": "8000", "rank": None, "full": True,
                                                          "lr": ("sweep", "A4-full")}))
    out += [(f"A9-{short(F15_DEEP)}-s{s}", "A9", F15_DEEP, s,
             {"subset": "8000", "rank": None, "full": False, "lr": ("sweep", "A9")}) for s in SEEDS]
    return out


# ---- commands ----

def adapter_dir(pc, job):
    return Path(pc) / "adapters" / "abl" / job


def train_cmd(pc, model, out_dir, subset, lr, seed, full=False, rank=None, data="v1"):
    ft = Path(pc) / "finetune"
    micro, ckpt = TRAIN_OPTS[("full", model)] if full else TRAIN_OPTS[model]
    train_file, subsets_file = TRAIN_DATA[data]
    return [sys.executable, "-I", "scripts/train_lora.py", model, str(out_dir), str(ft / train_file),
            str(ft / "dev_v0.jsonl"), str(Path(pc) / "items" / subsets_file), subset,
            "--lr", str(lr), "--seed", str(seed), "--batch", "8", "--micro", str(micro), "--epochs", "5",
            "--resume"] + (["--grad-ckpt"] if ckpt else []) + (["--full"] if full else []) + \
        (["--rank", str(rank)] if rank else [])


def run_id(job):
    return f"abl-{job}-test"


def t42_job(job):
    """Name of a train job's Title 42 eval run (P2)."""
    return f"{job}-t42"


def eval_cmd(pc, model, adapter, seed, job, items_file, corpus="v0", flags=()):
    p = Path(pc)
    sections, index = (p / T.T42_SECTIONS, p / T.T42_INDEX) if corpus == "t42" else \
        (p / "sections" / "sections_v0.jsonl", p / "index" / "bge-base-v0")
    return [sys.executable, "-I", "scripts/eval_lora.py", model, str(adapter), str(sections), str(index),
            str(p / "runs" / "abl"), str(seed), "test", str(items_file), "--run-id", run_id(job), "--resume",
            *(["--corpus", "t42"] if corpus == "t42" else []), *flags]


def t1_cmd(pc, model, adapter, job, t1_file):
    return [sys.executable, "-I", "scripts/eval_t1.py", model, str(adapter),
            str(Path(pc) / "sections" / "sections_v0.jsonl"), str(Path(pc) / "runs" / "abl"), "test", str(t1_file),
            "--run-id", run_id(job), "--resume"]


# ---- scoring and rows ----

def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def score(pc, items_file, sections, job):
    """Per-group and overall success of one run (score_run.summarize), as in M3."""
    from score_run import summarize
    from scoring import support_texts
    out = Path(pc) / "runs" / "abl"
    ends = {r["item_id"]: r for r in load(out / f"{run_id(job)}.items.jsonl")}
    items = load(items_file)
    if set(ends) != {it["item_id"] for it in items}:
        raise ValueError(f"{job}: run has {len(ends)} of {len(items)} items")
    rows = summarize(items, load(out / f"{run_id(job)}.steps.jsonl"), ends, support_texts(load(sections)))
    groups = {g: {"n": r["n"], "recovered": r["rec"] / r["n"], "strict": r["strict"] / r["n"], "step_limit": r["limit"]}
              for g, r in sorted(rows.items())}
    n = sum(r["n"] for r in rows.values())
    return {"groups": groups, "n": n, "recovered": sum(r["rec"] for r in rows.values()) / n,
            "strict": sum(r["strict"] for r in rows.values()) / n,
            "infra_failed": sum(e["status"] == "infra_failed" for e in ends.values()),
            "context_exceeded": sum(e["status"] == "context_exceeded" for e in ends.values())}


def score_t1(pc, t1_file, job):
    from eval_t1 import summarize as t1_summary
    recs = load(Path(pc) / "runs" / "abl" / f"{run_id(job)}.t1.jsonl")
    want = {it["item_id"] for it in load(t1_file)}
    if {r["item_id"] for r in recs} != want:
        raise ValueError(f"{job}: T1 run has {len(recs)} of {len(want)} items")
    return t1_summary(recs)


def best_lr(pc, key, model):
    """(lr, best dev loss) with the lowest dev loss over the group's lr runs (all must be done)."""
    best = None
    for job, _, _, lr, _ in lr_group(key, model):
        log = adapter_dir(pc, job) / "train_log.jsonl"
        if not log.exists():
            raise ValueError(f"{job}: no train log; run the lr phase first")
        loss = min(r["dev_loss"] for r in load(log))
        if best is None or loss < best[1]:
            best = (lr, loss)
    return best


def done_jobs(path):
    return {r["job"] for r in load(path)} if Path(path).exists() else set()


def append_row(row):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    (RESULTS / "table.md").write_text(table(load(RESULTS / "runs.jsonl")), encoding="utf-8")


def table(rows):
    head = ["Job", "Arm", "Model", "Seed", "Setting"] + GROUPS + ["Overall T2-T5", "T1", "GPU-h"]
    lines = ["# Ablation runs: test success_recovered per job", "",
             "Generated by scripts/abl_runner.py from runs.jsonl (docs/preregistration-abl-v1.md). "
             "lr rows: learning-rate runs (best dev loss, no test eval). P1 rows are Title 42 items.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        setting = json.dumps(r.get("settings", {}), sort_keys=True).replace("|", "/")
        cells = [r["job"], r["arm"], short(r["model_id"]), str(r["seed"]), setting]
        if r["kind"] == "lr":
            cells += ["-"] * len(GROUPS) + [f"dev loss {r['best_dev_loss']:.5f}", "-"]
        else:
            cells += [f"{r['groups'][g]['recovered']:.2f}" if g in r["groups"] else "-" for g in GROUPS]
            cells += [f"{r['recovered']:.3f}", f"{r['t1']['accuracy']:.3f}" if r.get("t1") else "-"]
        cells.append(f"{sum(r['gpu_hours'].values()):.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def add_hours(path, phase, hours):
    h = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    h[phase] = h.get(phase, 0.0) + hours
    Path(path).write_text(json.dumps(h))
    return h


# ---- sync ----

def sync(label, env, adapters=False):
    """Adapters (train jobs) and logs to HF, then results/abl and the manifest to git.
    Returns the adapter revision, or None."""
    rev = None
    if adapters:
        r = M.sh([sys.executable, "-I", "scripts/adapters_hub.py", "push", str(Path(env["PC_DATA"]) / "adapters"),
                  f"Ablations {label}"], env)
        if r.returncode == 0 and "revision" in r.stdout:
            rev = r.stdout.strip().split()[-1]
        else:
            print(f"== sync: adapters FAILED\n{r.stdout[-500:]}{r.stderr[-1500:]}", flush=True)
    r = M.sh([sys.executable, "-I", "scripts/fetch_data.py", "push", f"Ablation logs {label}"], env)
    if r.returncode != 0:
        print(f"== sync: logs FAILED\n{r.stderr[-1500:]}", flush=True)
    return rev


NOTHING_TO_COMMIT = "to commit"   # git: "nothing to commit" or "nothing added to commit" (untracked files)


def git_push(label, env):
    for cmd in [["git", "add", "results/abl", "data_manifest.json"],
                ["git", "commit", "-q", "-m", f"Ablation results: {label}"],
                ["git", "pull", "-q", "--rebase"], ["git", "push", "-q"]]:
        r = M.sh(cmd, env)
        if r.returncode != 0 and not (cmd[1] == "commit" and NOTHING_TO_COMMIT in r.stdout):
            print(f"== sync: git FAILED at {' '.join(cmd)}\n{r.stdout[-500:]}{r.stderr[-1000:]}", flush=True)
            return
    print("== sync: results pushed to git", flush=True)


# ---- phases ----

def m3_adapter(pc, m3, model, seed, env):
    """Path of the M3 adapter of (model, seed), fetched from HF if missing; and its revision."""
    row = m3[(model, seed)]
    path = Path(pc) / "adapters" / "m3" / row["job"] / "adapter"
    if not path.exists():
        print(f"== {row['job']}: fetching adapter at {row['adapter_revision'][:12]}", flush=True)
        r = M.sh(T.fetch_cmd(row["job"], row["adapter_revision"], pc), env)
        if r.returncode != 0:
            raise SystemExit(f"{row['job']}: adapter fetch failed\n{r.stderr[-1500:]}")
    return path, row["adapter_revision"]


def run_eval_job(pc, m3, files, job, arm, model, flags, corpus, env, do_sync, seed=0):
    out = Path(pc) / "runs" / "abl"
    out.mkdir(parents=True, exist_ok=True)
    adapter, rev = m3_adapter(pc, m3, model, seed, env)
    items_file, sections = files[corpus]
    print(f"== {job}: eval ({' '.join(flags)}, corpus {corpus})", flush=True)
    h = add_hours(out / f"{job}.hours.json", "eval",
                  M.timed(eval_cmd(pc, model, adapter, seed, job, items_file, corpus, flags), out / f"{job}.eval.log",
                          env))
    scores = score(pc, items_file, sections, job)
    settings = json.loads((out / f"{run_id(job)}.settings.json").read_text())
    append_row({"job": job, "arm": arm, "kind": "eval", "model_id": model, "seed": seed, "settings": settings,
                "reference_job": m3[(model, seed)]["job"], "adapter_revision": rev,
                "gpu_hours": {k: round(v, 3) for k, v in h.items()}, **scores})
    print(f"== {job}: overall {scores['recovered']:.3f}, " +
          " ".join(f"{g} {v['recovered']:.2f}" for g, v in scores["groups"].items()), flush=True)
    if do_sync:
        sync(job, env)
        git_push(job, env)


def run_lr_job(pc, job, key, model, lr, full, env, do_sync):
    out = Path(pc) / "runs" / "abl"
    out.mkdir(parents=True, exist_ok=True)
    ad = adapter_dir(pc, job)
    print(f"== {job}: lr run ({model}, lr {lr}, {'full' if full else 'LoRA'}, 2,000 subset, seed 0)", flush=True)
    h = add_hours(out / f"{job}.hours.json", "train",
                  M.timed(train_cmd(pc, model, ad, "2000", lr, 0, full=full), out / f"{job}.train.log", env))
    (out / f"{job}.train_log.jsonl").write_text((ad / "train_log.jsonl").read_text())
    tr = M.train_summary(ad / "train_log.jsonl")
    append_row({"job": job, "arm": key.split("-")[0], "kind": "lr", "model_id": model, "seed": 0,
                "settings": {"lr": lr, "full": full, "subset": "2000", "key": key}, **tr,
                "gpu_hours": {k: round(v, 3) for k, v in h.items()}})
    if do_sync:
        sync(job, env)
        git_push(job, env)


def clean_resume(pc, job):
    """Delete a finished job's resume folder (optimizer state; up to ~18 GB for full fine-tuning).
    The adapter and train log stay."""
    import shutil
    d = adapter_dir(pc, job) / "resume"
    if d.exists():
        shutil.rmtree(d)


def resolve_lr(pc, model, settings):
    lr = settings["lr"]
    if isinstance(lr, tuple):
        lr, _ = best_lr(pc, lr[1], model)
    return lr


def run_train_job(pc, m3, files, job, arm, model, seed, settings, env, do_sync):
    out = Path(pc) / "runs" / "abl"
    out.mkdir(parents=True, exist_ok=True)
    ad = adapter_dir(pc, job)
    lr = resolve_lr(pc, model, settings)
    s = {**settings, "lr": lr}
    if s.get("data") == "p2":
        check_p2(pc)
    print(f"== {job}: train ({model}, seed {seed}, {json.dumps(s)})", flush=True)
    hp = out / f"{job}.hours.json"
    add_hours(hp, "train", M.timed(train_cmd(pc, model, ad, s["subset"], lr, seed, full=s["full"], rank=s["rank"],
                                             data=s.get("data", "v1")), out / f"{job}.train.log", env))
    (out / f"{job}.train_log.jsonl").write_text((ad / "train_log.jsonl").read_text())
    items_file, sections = files["v0"]
    print(f"== {job}: test eval", flush=True)
    add_hours(hp, "eval", M.timed(eval_cmd(pc, model, ad / "adapter", seed, job, items_file), out / f"{job}.eval.log",
                                  env))
    print(f"== {job}: T1", flush=True)
    h = add_hours(hp, "t1", M.timed(t1_cmd(pc, model, ad / "adapter", job, files["t1"]), out / f"{job}.t1.log", env))
    scores, t1 = score(pc, items_file, sections, job), score_t1(pc, files["t1"], job)
    t42 = None
    if arm == "P2":       # P2 is also scored on Title 42 (abl-v2)
        print(f"== {job}: Title 42 eval", flush=True)
        t42_file, t42_sections = files["t42"]
        h = add_hours(hp, "t42", M.timed(eval_cmd(pc, model, ad / "adapter", seed, t42_job(job), t42_file, "t42"),
                                         out / f"{job}.t42.log", env))
        t42 = score(pc, t42_file, t42_sections, t42_job(job))
    rev = sync(job, env, adapters=True) if do_sync else None
    ref = REFERENCE.get(model, model)
    append_row({"job": job, "arm": arm, "kind": "train", "model_id": model, "seed": seed, "settings": s,
                "reference_job": m3[(ref, seed)]["job"], **M.train_summary(ad / "train_log.jsonl"),
                "adapter_revision": rev, "gpu_hours": {k: round(v, 3) for k, v in h.items()}, **scores, "t1": t1,
                **({"t42": t42} if t42 else {})})
    print(f"== {job}: overall {scores['recovered']:.3f}, T1 {t1['accuracy']:.3f}, " +
          " ".join(f"{g} {v['recovered']:.2f}" for g, v in scores["groups"].items()), flush=True)
    if do_sync:
        git_push(job, env)


def plan(m3_lr, v2=False):
    """[(phase, job, arm)] for every job, in run order."""
    out = ([("eval", j[0], j[1]) for j in eval_jobs()] + [("lr", j[0], j[1]) for j in lr_jobs()] +
           [("train", j[0], j[1]) for j in train_jobs(m3_lr)])
    if v2:
        out += [("v2-train", j[0], j[1]) for j in v2_train_jobs(m3_lr)]
        out += [("v2-eval", j[0], j[1]) for j in eval_jobs(seeds=(1, 2))]
    return out


def fail_row(job, phase, err):
    """Record a failed job (unattended mode) in results/abl/failed.jsonl."""
    from datetime import datetime, timezone
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "failed.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"job": job, "phase": phase, "error": str(err)[-1500:],
                            "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n")


def attempt(job, phase, fn, keep_going, env, do_sync):
    """Run one job; with keep_going, a failure is logged and pushed instead of stopping."""
    if not keep_going:
        return fn()
    try:
        fn()
    except (Exception, SystemExit) as e:     # noqa: BLE001  (any job failure; KeyboardInterrupt still stops)
        print(f"== {job}: FAILED, moving on: {str(e)[-300:]}", flush=True)
        fail_row(job, phase, e)
        if do_sync:
            git_push(f"failed {job}", env)


def main(argv):
    args = argv[1:]
    phases = PHASES
    if "--only" in args:
        phases = [args[args.index("--only") + 1]]
        if phases[0] not in PHASES:
            raise SystemExit(f"--only must be one of {PHASES}")
    arms = [a for a in args[args.index("--arm") + 1:] if not a.startswith("--")] if "--arm" in args else None
    m3 = {(r["model_id"], r["seed"]): r for r in load(M3_ROWS)}
    m3_lr = {mid: r["lr"] for (mid, _), r in m3.items()}
    v2, keep_going = "--v2" in args, "--keep-going" in args
    if "--list" in args:
        for phase, job, arm in plan(m3_lr, v2):
            print(phase, job)
        return 0
    do_sync = "--no-sync" not in args
    pc = os.environ.get("PC_DATA")
    if not pc:
        raise SystemExit("export PC_DATA first")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    main_file, n_main = M.ensure_test_file(Path(pc) / "items")
    t1_file, n1 = M.ensure_test_file(Path(pc) / "items", t1=True)
    manifest = json.load(open(T.T42_MANIFEST))
    T.check_sections(Path(pc) / T.T42_SECTIONS, manifest)
    t42_file = Path(pc) / T.T42_ITEMS
    n42 = len(T.t42_items(t42_file, manifest))
    print(f"== items match the frozen manifests: main {n_main}, T1 {n1}, Title 42 {n42}", flush=True)
    files = {"v0": (main_file, Path(pc) / "sections" / "sections_v0.jsonl"),
             "t42": (t42_file, Path(pc) / T.T42_SECTIONS), "t1": t1_file}
    done = done_jobs(RESULTS / "runs.jsonl")
    if v2 and not V2_FROZEN:
        raise SystemExit("--v2 needs docs/preregistration-abl-v2.md frozen (V2_FROZEN in this script)")
    keep = lambda arm: arms is None or any(arm == a or arm.startswith(a + "-") for a in arms)  # noqa: E731
    if do_sync and done:
        git_push("rows from an earlier start", env)
    if v2:
        phases = phases + ([] if "--only" in args else ["v2-train", "v2-eval"])
    for phase in phases:
        if phase in ("eval", "v2-eval"):
            todo = [j for j in eval_jobs((0,) if phase == "eval" else (1, 2)) if j[0] not in done and keep(j[1])]
            print(f"== {phase}: {len(todo)} jobs to run", flush=True)
            for job, arm, model, flags, corpus, seed in todo:
                attempt(job, phase, lambda: run_eval_job(pc, m3, files, job, arm, model, flags, corpus, env, do_sync,
                                                         seed), keep_going, env, do_sync)
        elif phase == "lr":
            todo = [j for j in lr_jobs() if j[0] not in done and keep(j[1])]
            print(f"== lr: {len(todo)} jobs to run", flush=True)
            for job, key, model, lr, full in todo:
                attempt(job, phase, lambda: run_lr_job(pc, job, key, model, lr, full, env, do_sync),
                        keep_going, env, do_sync)
                if keep_going and job in done_jobs(RESULTS / "runs.jsonl"):
                    clean_resume(pc, job)
        else:
            jobs_ = train_jobs(m3_lr) if phase == "train" else v2_train_jobs(m3_lr)
            todo = [j for j in jobs_ if j[0] not in done and keep(j[1])]
            print(f"== {phase}: {len(todo)} jobs to run", flush=True)
            for job, arm, model, seed, settings in todo:
                attempt(job, phase, lambda: run_train_job(pc, m3, files, job, arm, model, seed, settings, env,
                                                          do_sync), keep_going, env, do_sync)
                if keep_going and job in done_jobs(RESULTS / "runs.jsonl"):
                    clean_resume(pc, job)
    print("== ablation runner: all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
