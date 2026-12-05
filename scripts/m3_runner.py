#!/usr/bin/env python3
"""M3 sweep runner: one job per (model, seed). Train on the fixed subset, score the frozen
test set (T2 to T5 as agent runs, T1 as single next calls), then sync. Every step can stop
and restart.

Usage (GPU instance, repo root, inside tmux, venv active, kernels installed):
    python -I scripts/m3_runner.py results/m3/plan.json [--only MODEL_ID ...] [--no-sync]

A job is done when its row is in results/m3/runs.jsonl (in git). The runner skips done
jobs, so after a stopped instance the same command continues:
- training continues after the last finished epoch (train_lora.py --resume);
- the test evals continue after the last finished item (eval_lora.py and eval_t1.py
  --resume).
After each job it syncs: adapters and logs to HF, then the job's row, results/m3/table.md,
and data_manifest.json committed and pushed to git (Mandar, 2026-11-11: every number goes
to git). A failed sync does not stop the sweep; the next sync sends everything again.
A failed training or eval stops the runner, so the failure is seen.

Paths: $PC_DATA/adapters/m3/<job>, $PC_DATA/runs/m3/<job>.*. The test items are written to
$PC_DATA/items/test_t2_t5_v0.jsonl and test_t1_v0.jsonl, and every item's SHA-256 is checked
against eval/test_manifest_v0.json before any test run.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

TEST_SOURCES = ["t2_v0.jsonl", "t2_para_v0.jsonl", "t3_v0.jsonl", "t4_all_v0.jsonl", "t5_v0.jsonl"]
T1_SOURCES = ["t1_v0.jsonl"]
TEST_FILE = "test_t2_t5_v0.jsonl"
T1_FILE = "test_t1_v0.jsonl"
MANIFEST = ROOT / "eval" / "test_manifest_v0.json"
RESULTS = ROOT / "results" / "m3"
GROUPS = ["T2", "T2 para", "T3", "T4", "T5A", "T5B"]


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short(model_id):
    return model_id.split("/")[-1]


def load_plan(path, only=None):
    """The plan, checked: one lr from the pre-registered set and a micro size for each model
    that will run (all, or those in only)."""
    plan = json.load(open(path))
    for m in plan["models"]:
        if only and m["id"] not in only:
            continue
        if m["lr"] not in (1e-4, 2e-4, 5e-4):
            raise ValueError(f"{m['id']}: lr {m['lr']} is not chosen yet (or not 1e-4, 2e-4, 5e-4)")
        if not isinstance(m["micro"], int) or not 1 <= m["micro"] <= plan["batch"]:
            raise ValueError(f"{m['id']}: micro must be 1..{plan['batch']}")
    if plan["seeds"] != [0, 1, 2]:
        raise ValueError("pre-registration: seeds 0, 1, 2")
    return plan


def jobs(plan, only=None):
    """[(job name, model entry, seed)] in plan order: each model's seeds, then the next model."""
    out = []
    for m in plan["models"]:
        if only and m["id"] not in only:
            continue
        out += [(f"{short(m['id'])}-s{s}", m, s) for s in plan["seeds"]]
    return out


def done_jobs(runs_path):
    if not Path(runs_path).exists():
        return set()
    return {json.loads(line)["job"] for line in open(runs_path, encoding="utf-8") if line.strip()}


def test_items(item_dir, manifest, t1=False):
    """The frozen test items (T2 to T5, or T1), each checked against its manifest hash."""
    want = {k: v for k, v in manifest["items"].items() if v["split"] == "test" and v["type"].startswith("T1") == t1}
    found = {}
    for name in (T1_SOURCES if t1 else TEST_SOURCES):
        for line in open(Path(item_dir) / name, encoding="utf-8"):
            it = json.loads(line)
            if it.get("item_id") in want:
                if sha(canon(it)) != want[it["item_id"]]["sha256"]:
                    raise ValueError(f"{it['item_id']}: does not match the frozen manifest")
                found[it["item_id"]] = it
    if set(found) != set(want):
        raise ValueError(f"test items: found {len(found)} of {len(want)}")
    return [found[k] for k in sorted(found)]


def ensure_test_file(item_dir, t1=False):
    items = test_items(item_dir, json.load(open(MANIFEST)), t1)
    path = Path(item_dir) / (T1_FILE if t1 else TEST_FILE)
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path, len(items)


def train_cmd(plan, m, seed, job, pc):
    ft, tv = Path(pc) / "finetune", plan["train_version"]
    return [sys.executable, "-I", "scripts/train_lora.py", m["id"], str(Path(pc) / "adapters" / "m3" / job),
            str(ft / f"train_{tv}.jsonl"), str(ft / "dev_v0.jsonl"), str(Path(pc) / "items" / f"train_subsets_{tv}.json"),
            plan["subset"], "--lr", str(m["lr"]), "--seed", str(seed), "--batch", str(plan["batch"]),
            "--micro", str(m["micro"]), "--epochs", str(plan["max_epochs"]), "--resume"] + \
        (["--grad-ckpt"] if m.get("grad_ckpt") else [])


def run_id(job):
    return f"m3-{job}-test"


def t1_cmd(m, job, pc, t1_file):
    return [sys.executable, "-I", "scripts/eval_t1.py", m["id"], str(Path(pc) / "adapters" / "m3" / job / "adapter"),
            str(Path(pc) / "sections" / "sections_v0.jsonl"), str(Path(pc) / "runs" / "m3"), "test", str(t1_file),
            "--run-id", run_id(job), "--resume"]


def score_t1(pc, t1_file, job):
    from eval_t1 import summarize as t1_summary
    recs = [json.loads(line) for line in open(Path(pc) / "runs" / "m3" / f"{run_id(job)}.t1.jsonl", encoding="utf-8")]
    want = {json.loads(line)["item_id"] for line in open(t1_file, encoding="utf-8")}
    if {r["item_id"] for r in recs} != want:
        raise ValueError(f"{job}: T1 run has {len(recs)} of {len(want)} items")
    return t1_summary(recs)


def eval_cmd(m, seed, job, pc, test_file):
    return [sys.executable, "-I", "scripts/eval_lora.py", m["id"], str(Path(pc) / "adapters" / "m3" / job / "adapter"),
            str(Path(pc) / "sections" / "sections_v0.jsonl"), str(Path(pc) / "index" / "bge-base-v0"),
            str(Path(pc) / "runs" / "m3"), str(seed), "test", str(test_file), "--run-id", run_id(job), "--resume"]


def score(pc, test_file, job):
    """Per-group and overall scores of the job's test run (score_run.summarize)."""
    from score_run import summarize
    from scoring import support_texts
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    out = Path(pc) / "runs" / "m3"
    ends = {r["item_id"]: r for r in load(out / f"{run_id(job)}.items.jsonl")}
    items = load(test_file)
    if set(ends) != {it["item_id"] for it in items}:
        raise ValueError(f"{job}: test run has {len(ends)} of {len(items)} items")
    rows = summarize(items, load(out / f"{run_id(job)}.steps.jsonl"), ends,
                     support_texts(load(Path(pc) / "sections" / "sections_v0.jsonl")))
    groups = {g: {"n": r["n"], "recovered": r["rec"] / r["n"], "strict": r["strict"] / r["n"], "step_limit": r["limit"]}
              for g, r in sorted(rows.items())}
    n = sum(r["n"] for r in rows.values())
    return {"groups": groups, "n": n,
            "recovered": sum(r["rec"] for r in rows.values()) / n,
            "strict": sum(r["strict"] for r in rows.values()) / n,
            "infra_failed": sum(e["status"] == "infra_failed" for e in ends.values())}


def train_summary(log_path):
    rows = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    best = min(rows, key=lambda r: r["dev_loss"])
    return {"epochs": len(rows), "best_epoch": best["epoch"], "best_dev_loss": best["dev_loss"],
            "peak_gb": max(r["peak_gb"] or 0 for r in rows), "revision": rows[0]["revision"]}


def make_row(job, m, seed, plan, train, scores, t1, hours, adapter_rev):
    return {"job": job, "model_id": m["id"], "seed": seed, "lr": m["lr"], "micro": m["micro"],
            "subset": plan["subset"], "train_version": plan["train_version"], **train,
            "gpu_hours": {k: round(v, 3) for k, v in hours.items()}, "adapter_revision": adapter_rev, **scores,
            "t1": t1}


def table(rows):
    """Markdown table of all finished jobs (success_recovered; strict in the JSONL)."""
    head = ["Job", "Seed", "lr", "Best epoch"] + GROUPS + ["Overall T2-T5", "T1", "Infra failed", "GPU-h"]
    lines = ["# M3 sweep: test success_recovered per job", "",
             "Generated by scripts/m3_runner.py from runs.jsonl. One row per (model, seed).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["job"], str(r["seed"]), f"{r['lr']:.0e}", str(r["best_epoch"])]
        cells += [f"{r['groups'][g]['recovered']:.2f}" if g in r["groups"] else "-" for g in GROUPS]
        cells += [f"{r['recovered']:.3f}", f"{r['t1']['accuracy']:.3f}",
                  str(r["infra_failed"] + r["t1"]["infra_failed"]), f"{sum(r['gpu_hours'].values()):.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def timed(cmd, log_path, env):
    """Run cmd, append its output to log_path, return hours. Raises on failure."""
    t = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if p.wait() != 0:
            raise SystemExit(f"failed ({p.returncode}): {' '.join(cmd[2:4])}; see {log_path}")
    return (time.time() - t) / 3600


def add_hours(path, phase, hours):
    """GPU-hours per phase, summed over restarts (kept in runs/m3/<job>.hours.json)."""
    h = json.load(open(path)) if Path(path).exists() else {"train": 0.0, "eval": 0.0, "t1": 0.0}
    h[phase] += hours
    Path(path).write_text(json.dumps(h))
    return h


def sh(cmd, env):
    return subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)


def sync(job, env):
    """Adapters and logs to HF, results and manifest to git. Returns the adapter revision or None."""
    rev = None
    r = sh([sys.executable, "-I", "scripts/adapters_hub.py", "push", str(Path(env["PC_DATA"]) / "adapters"),
            f"M3 {job}"], env)
    if r.returncode == 0 and "revision" in r.stdout:
        rev = r.stdout.strip().split()[-1]
    else:
        print(f"== sync: adapters FAILED\n{r.stdout[-500:]}{r.stderr[-1500:]}", flush=True)
    r = sh([sys.executable, "-I", "scripts/fetch_data.py", "push", f"M3 logs {job}"], env)
    if r.returncode != 0:
        print(f"== sync: logs FAILED\n{r.stderr[-1500:]}", flush=True)
    return rev


def git_push(job, env):
    steps = [["git", "add", "results/m3", "data_manifest.json"],
             ["git", "commit", "-q", "-m", f"M3 results: {job}"],
             ["git", "pull", "-q", "--rebase"], ["git", "push", "-q"]]
    for cmd in steps:
        r = sh(cmd, env)
        if r.returncode != 0 and not (cmd[1] == "commit" and "nothing to commit" in r.stdout):
            print(f"== sync: git FAILED at {' '.join(cmd)}\n{r.stdout[-500:]}{r.stderr[-1000:]}", flush=True)
            return False
    print("== sync: results pushed to git", flush=True)
    return True


def run_job(plan, m, seed, job, pc, test_file, t1_file, env, do_sync):
    out = Path(pc) / "runs" / "m3"
    out.mkdir(parents=True, exist_ok=True)
    hours_path = out / f"{job}.hours.json"
    ad = Path(pc) / "adapters" / "m3" / job
    print(f"== {job}: train ({m['id']}, lr {m['lr']}, seed {seed}, subset {plan['subset']})", flush=True)
    add_hours(hours_path, "train", timed(train_cmd(plan, m, seed, job, pc), out / f"{job}.train.log", env))
    (out / f"{job}.train_log.jsonl").write_text((ad / "train_log.jsonl").read_text())
    print(f"== {job}: test eval", flush=True)
    add_hours(hours_path, "eval", timed(eval_cmd(m, seed, job, pc, test_file), out / f"{job}.eval.log", env))
    print(f"== {job}: T1", flush=True)
    hours = add_hours(hours_path, "t1", timed(t1_cmd(m, job, pc, t1_file), out / f"{job}.t1.log", env))
    scores, t1 = score(pc, test_file, job), score_t1(pc, t1_file, job)
    rev = sync(job, env) if do_sync else None
    row = make_row(job, m, seed, plan, train_summary(ad / "train_log.jsonl"), scores, t1, hours, rev)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    rows = [json.loads(line) for line in open(RESULTS / "runs.jsonl", encoding="utf-8") if line.strip()]
    (RESULTS / "table.md").write_text(table(rows), encoding="utf-8")
    print(f"== {job}: overall {scores['recovered']:.3f}, T1 {t1['accuracy']:.3f}, " +
          " ".join(f"{g} {v['recovered']:.2f}" for g, v in scores["groups"].items()), flush=True)
    if do_sync:
        git_push(job, env)


def main(argv):
    args = argv[1:]
    if not args or args[0].startswith("-"):
        print(__doc__)
        return 2
    only = [a for a in args[args.index("--only") + 1:] if not a.startswith("--")] if "--only" in args else None
    plan = load_plan(args[0], only)
    do_sync = "--no-sync" not in args
    pc = os.environ.get("PC_DATA")
    if not pc:
        raise SystemExit("export PC_DATA first")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    test_file, n = ensure_test_file(Path(pc) / "items")
    t1_file, n1 = ensure_test_file(Path(pc) / "items", t1=True)
    print(f"== test set: {n} T2-T5 items and {n1} T1 states, hashes match eval/test_manifest_v0.json", flush=True)
    done = done_jobs(RESULTS / "runs.jsonl")
    todo = [j for j in jobs(plan, only) if j[0] not in done]
    print(f"== {len(todo)} jobs to run, {len(done)} done before", flush=True)
    if do_sync and done:
        git_push("rows from an earlier start", env)    # a row written just before a stop
    for job, m, seed in todo:
        run_job(plan, m, seed, job, pc, test_file, t1_file, env, do_sync)
    if do_sync and todo:
        sync("final sync", env)                         # once more, in case the last job's sync failed
        git_push("final sync", env)
    print("== M3 runner: all jobs done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
