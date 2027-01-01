#!/usr/bin/env python3
"""Review items B1 (cost on a smaller GPU) and C2 (untrained baselines). Evaluation only.

Usage (GPU instance, repo root, inside tmux, venv active, PC_DATA and HF_TOKEN set):
    python -I scripts/baseline_runner.py [b1] [pilot] [c2] [--cap-usd 40] [--price USD_PER_HOUR] [--no-sync] [--list] \
        [--workers N] [--tag NAME] [--models four|rest]

With no phase named: b1, pilot, c2, in this order, one job at a time.
b1     seed 0 adapter of the five knee models on the main test, timed on this GPU (not an A100).
pilot  10 dev items per C2 job; projects the hours and cost of c2.
c2     four untrained models on the main test: rtr (rtr_eval.py), then agent (eval_lora.py, no adapter).
       Starts only if the pilot is complete and spent + projected cost is within the cap.

--workers N (default 1) runs pilot and c2 with N processes on the GPU; b1 is always one job at a time,
because it is a timing. Each c2 job is split into SHARDS parts; at most MAX_FALCON Falcon-H1 parts run
together (memory). Items that ran out of memory next to other processes are run again alone, so sharing
the GPU cannot fail an item. Spent is then wall time, and GPU-h in the table is the summed step time.

--models (default four): the C2 models. four = the four of the paper's C2; rest = the other 13 models of the
sweep (needs its own --tag, e.g. --tag rest, and only pilot c2). Same arms, prompts, and rules.

A parallel part that fails (e.g. out of memory while loading next to others) runs again once, alone, after the
other parts; the runner stops only if it fails again.

--tag NAME: for a second instance at the same time. Results go to results/baselines-NAME, logs to
runs/baselines-NAME, and the logs are uploaded to the branch baselines-NAME of the private HF dataset.
data_manifest.json is not touched, so the two instances cannot conflict. Each tag has its own cap.

Every job runs under a time limit equal to what is left of the cap. Spent = job hours x price; setup
and idle time are not in it. Base models are downloaded before a job is timed. A finished job has a
row in results/baselines/runs.jsonl, so the same command continues after a stop. After each job:
logs to the private HF dataset, results to git (a failed sync does not stop the runner).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m3_runner as M  # noqa: E402
import t42_runner as T  # noqa: E402

NAME = "baselines"      # --tag adds a suffix
RESULTS = ROOT / "results"
PHASES = ["b1", "pilot", "c2"]
PRICES = {"A6000": 0.35, "A100": 1.09}      # Thunder Compute, checked 2026-12-06
PILOT_N = 10
SHARDS = 4
POLL = 5           # seconds between checks of the parallel parts
MAX_FALCON = 1     # 2026-12-07: two Falcon-H1 3B parts at once ran out of memory on the A100 80GB
# Falcon-H1 last: slowest, and the one that may run out of memory.
KNEES = ["facebook/MobileLLM-R1-950M", "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-3B-Instruct",
         "google/gemma-3-4b-it", "tiiuae/Falcon-H1-3B-Instruct"]
C2_MODELS = ["Qwen/Qwen2.5-3B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "facebook/MobileLLM-R1-950M",
             "tiiuae/Falcon-H1-3B-Instruct"]
# --models rest (planned 2026-12-09): the other 13 models of the sweep, Falcon-H1 last.
C2_REST = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
           "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
           "google/gemma-3-270m-it", "google/gemma-3-1b-it", "google/gemma-3-4b-it",
           "facebook/MobileLLM-R1-140M", "facebook/MobileLLM-R1-360M",
           "tiiuae/Falcon-H1-0.5B-Instruct", "tiiuae/Falcon-H1-1.5B-Instruct", "tiiuae/Falcon-H1-7B-Instruct"]
C2_SETS = {"four": C2_MODELS, "rest": C2_REST}
C2_SET = "four"         # --models


def jobs(phase):
    """[(job name, arm, model_id)] of one phase, in run order."""
    if phase == "b1":
        return [(f"b1-{M.short(m)}-s0", "b1", m) for m in KNEES]
    return [(f"{phase}-{arm}-{M.short(m)}", arm, m) for arm in ("rtr", "agent") for m in C2_SETS[C2_SET]]


def price_for(gpu, given=None):
    if given is not None:
        return float(given)
    for key, usd in PRICES.items():
        if key in gpu:
            return usd
    raise SystemExit(f"no price known for {gpu!r}; pass --price USD_PER_HOUR")


def pilot_items(dev, n=PILOT_N):
    """n dev items, taken in turn from T2, T3, T4, T5, each type in item_id order."""
    by = {t: sorted((x for x in dev if x["type"] == t), key=lambda x: x["item_id"]) for t in ("T2", "T3", "T4", "T5")}
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by.values()):
        out += [v[i] for v in by.values() if i < len(v)]
        i += 1
    return out[:n]


def command(arm, model, job, pc, split, items_file, out=None):
    p = Path(pc)
    sec, idx, out = str(p / "sections" / "sections_v0.jsonl"), str(p / "index" / "bge-base-v0"), str(out or p / "runs" / NAME)
    tail = ["--run-id", job, "--resume"]
    if arm == "rtr":
        return [sys.executable, "-I", "scripts/rtr_eval.py", model, sec, idx, out, split, str(items_file), *tail]
    if arm == "agent":
        tail.append("--tools-in-prompt")
    adapter = str(p / "adapters" / "m3" / f"{M.short(model)}-s0" / "adapter") if arm == "b1" else "none"
    return [sys.executable, "-I", "scripts/eval_lora.py", model, adapter, sec, idx, out, "0", split, str(items_file), *tail]


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()] if Path(path).exists() else []


def add_hours(path, job, hours):
    h = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    h[job] = h.get(job, 0.0) + hours
    Path(path).write_text(json.dumps(h, indent=1) + "\n")
    return h


def project(rows, n_test):
    """c2 hours per job from the pilot: seconds in steps per item x test items."""
    return {r["job"].replace("pilot-", "c2-", 1): r["step_hours"] / r["n"] * n_test for r in rows if r["phase"] == "pilot"}


def remaining(projection, rows, partial):
    """Projected hours still to run; partial: hours already used by unfinished jobs."""
    done = {r["job"] for r in rows}
    return sum(max(h - partial.get(j, 0.0), 0.0) for j, h in projection.items() if j not in done)


def wall_hours(projection, rows, workers):
    """Projected wall hours of c2 with N workers: the larger of the even split and the Falcon-H1 limit."""
    done = {r["job"] for r in rows}
    todo = {j: h for j, h in projection.items() if j not in done}
    falcon = sum(h for j, h in todo.items() if "Falcon" in j)
    return max(sum(todo.values()) / workers, falcon / min(workers, MAX_FALCON))


def next_part(queue, running, alone=frozenset()):
    """Index of the first queued part that may start now, or None. Parts: (job, arm, model, k).
    A part in alone (it failed once next to others) starts only on an idle GPU, and nothing starts beside it."""
    if any(p in alone for p in running):
        return None
    busy = sum("Falcon" in p[2] for p in running)
    for i, p in enumerate(queue):
        if p in alone:
            if not running:
                return i
        elif "Falcon" not in p[2] or busy < MAX_FALCON:
            return i
    return None


def is_done(rows, job, phase, workers):
    """A pilot row counts only for the same number of workers: it measures the speed."""
    return any(r["job"] == job and (phase != "pilot" or r.get("workers", 1) == workers) for r in rows)


def merge(parts, out, job, items):
    """Join the part logs of one job in item order, without the items that ran out of memory.
    Returns the number of items left to run alone."""
    ends, steps = {}, {}
    for d in parts:       # an item found in two folders counts once, from the first
        new = {r["item_id"]: r for r in load(Path(d) / f"{job}.items.jsonl")
               if r["status"] != "infra_failed" and r["item_id"] not in ends}
        ends.update(new)
        for s in load(Path(d) / f"{job}.steps.jsonl"):
            if s["item_id"] in new:
                steps.setdefault(s["item_id"], []).append(s)
    ids = [it["item_id"] for it in items if it["item_id"] in ends]
    dump = lambda rs: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)  # noqa: E731
    (Path(out) / f"{job}.items.jsonl").write_text(dump(ends[i] for i in ids), encoding="utf-8")
    (Path(out) / f"{job}.steps.jsonl").write_text(dump(s for i in ids for s in steps.get(i, [])), encoding="utf-8")
    return len(items) - len(ids)


def run_parallel(phase, todo, pc, split, items_file, workers, left_hours, hours_file, env, on_done):
    """Run the parts of every job in todo, N at a time. on_done(job, part folders) after a job's last part.
    Part logs stay in $PC_DATA/shards, which is never uploaded (they change while a sync runs)."""
    items = load(items_file)
    n = 1 if phase == "pilot" else SHARDS
    queue, folders = [], {}
    for job, arm, model in sorted(todo, key=lambda j: "Falcon" not in j[2]):     # slowest first
        folders[job] = [Path(pc) / "shards" / f"w{workers}" / f"{phase}{k}of{n}" for k in range(n)]
        for k, d in enumerate(folders[job]):
            d.mkdir(parents=True, exist_ok=True)
            (d / "part.json").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items[k::n]), encoding="utf-8")
            queue.append((job, arm, model, k))
    before = json.loads(hours_file.read_text()) if hours_file.exists() else {}
    key, start, running, failed, retried = f"{phase}-wall-w{workers}", time.time(), {}, [], set()
    try:
        while queue or running:
            while len(running) < workers and (i := next_part(queue, running, retried)) is not None:
                part = queue.pop(i)
                job, arm, model, k = part
                d = folders[job][k]
                cmd = command(arm, model, job, pc, split, d / "part.json", out=d)
                left = left_hours * 3600 - (time.time() - start)
                with open(d / f"{job}.log", "a", encoding="utf-8") as log:
                    running[part] = subprocess.Popen(["timeout", f"{max(int(left), 1)}s", *cmd], cwd=ROOT, env=env,
                                                     stdout=log, stderr=subprocess.STDOUT)
                print(f"== {job} part {k + 1}/{n}: start, {time.strftime('%Y-%m-%d %H:%M %Z')}", flush=True)
            time.sleep(POLL)
            hours_file.write_text(json.dumps({**before, key: before.get(key, 0.0) + (time.time() - start) / 3600}, indent=1) + "\n")
            for part, p in list(running.items()):
                if p.poll() is not None:
                    del running[part]
                    ok = p.returncode == 0
                    print(f"== {part[0]} part {part[3] + 1}/{n}: {'done' if ok else f'FAILED ({p.returncode})'}", flush=True)
                    if not ok and part not in retried:     # e.g. out of memory while loading next to others
                        retried.add(part)
                        queue.append(part)
                        print(f"== {part[0]} part {part[3] + 1}/{n}: will run again alone, at the end", flush=True)
                    elif not ok:
                        failed.append(part)
                    elif not any(p2[0] == part[0] for p2 in [*queue, *running, *failed]):
                        on_done(part[0], folders[part[0]])
    finally:
        for p in running.values():
            p.terminate()
    if failed:
        raise SystemExit(f"== STOP: {len(failed)} parts failed, e.g. {folders[failed[0][0]][failed[0][3]]}/{failed[0][0]}.log. "
                         "The same command continues. The instance still bills.")


def score(pc, items_file, job):
    from score_run import summarize
    from scoring import support_texts
    out = Path(pc) / "runs" / NAME
    ends = {r["item_id"]: r for r in load(out / f"{job}.items.jsonl")}
    items, steps = load(items_file), load(out / f"{job}.steps.jsonl")
    if set(ends) != {it["item_id"] for it in items}:
        raise ValueError(f"{job}: run has {len(ends)} of {len(items)} items")
    rows = summarize(items, steps, ends, support_texts(load(Path(pc) / "sections" / "sections_v0.jsonl")))
    n = len(items)
    model_steps = [s for s in steps if s["tokens"]["completion"] > 0]
    status = {}
    for e in ends.values():
        status[e["status"]] = status.get(e["status"], 0) + 1
    return {"n": n, "solved": sum(r["rec"] for r in rows.values()),
            "recovered": sum(r["rec"] for r in rows.values()) / n, "strict": sum(r["strict"] for r in rows.values()) / n,
            "groups": {g: {"n": r["n"], "recovered": r["rec"] / r["n"], "strict": r["strict"] / r["n"]}
                       for g, r in sorted(rows.items())},
            "status": status, "infra_failed": status.get("infra_failed", 0),
            "valid_calls": sum(s["valid"] for s in model_steps) / max(len(model_steps), 1),
            "cut_off": sum(s["tokens"]["completion"] >= 1024 for s in model_steps) / max(len(model_steps), 1),
            "completion_tokens": sum(s["tokens"]["completion"] for s in model_steps),
            "step_hours": sum(s["latency_ms"] for s in steps) / 3.6e6}


def table(rows):
    groups = T.GROUPS
    head = ["Job", "GPU"] + groups + ["Overall", "Solved", "Valid calls", "Cut off", "Infra failed", "GPU-h"]
    lines = ["# B1 and C2 runs: success_recovered per job", "",
             "Generated by scripts/baseline_runner.py from runs.jsonl. pilot rows: 10 dev items, not results.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["job"], r["gpu"]] + [f"{r['groups'][g]['recovered']:.2f}" if g in r["groups"] else "-" for g in groups]
        cells += [f"{r['recovered']:.3f}", str(r["solved"]), f"{r['valid_calls']:.2f}", f"{r['cut_off']:.2f}",
                  str(r["infra_failed"]), f"{r['gpu_hours']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def push_branch(pc, job):
    """Upload the logs of a tagged run to its own branch of the private dataset."""
    from fetch_data import REPO_ID
    from huggingface_hub import HfApi
    api = HfApi()
    if api.dataset_info(REPO_ID).private is not True:
        raise RuntimeError(f"{REPO_ID} is not private; refusing to upload")
    api.create_branch(REPO_ID, repo_type="dataset", branch=NAME, exist_ok=True)
    api.upload_folder(repo_id=REPO_ID, repo_type="dataset", revision=NAME, folder_path=str(Path(pc) / "runs" / NAME),
                      path_in_repo=f"runs/{NAME}", commit_message=f"Baseline logs {job}")


def sync(job, env):
    paths = [f"results/{NAME}"]
    if NAME == "baselines":
        paths.append("data_manifest.json")
        r = M.sh([sys.executable, "-I", "scripts/fetch_data.py", "push", f"Baseline logs {job}"], env)
        if r.returncode != 0:
            print(f"== sync: logs FAILED\n{r.stdout[-500:]}{r.stderr[-1500:]}", flush=True)
    else:
        try:
            push_branch(env["PC_DATA"], job)
        except Exception as exc:       # a failed sync never stops the runner
            print(f"== sync: logs FAILED\n{str(exc)[-1500:]}", flush=True)
    for cmd in (["git", "add", *paths], ["git", "commit", "-q", "-m", f"Baseline results: {job}"],
                ["git", "pull", "-q", "--rebase"], ["git", "push", "-q"]):
        r = M.sh(cmd, env)
        if r.returncode != 0 and not (cmd[1] == "commit" and "nothing to commit" in r.stdout):
            print(f"== sync: git FAILED at {' '.join(cmd)}\n{r.stdout[-500:]}{r.stderr[-1000:]}", flush=True)
            return
    print("== sync: results pushed to git", flush=True)


def prefetch(arm, model, pc, env):
    """Downloads, so they are not inside the timed run."""
    from huggingface_hub import snapshot_download
    from adapters import MODEL_REVISIONS
    from retriever import MODEL_ID, MODEL_REVISION
    skip = ["*.pth", "*.gguf", "original/*", "onnx/*", "runs/*"]
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, ignore_patterns=skip + ["*.bin"])
    snapshot_download(model, revision=MODEL_REVISIONS[model], ignore_patterns=skip)
    job = f"{M.short(model)}-s0"
    if arm == "b1" and not (Path(pc) / "adapters" / "m3" / job / "adapter").exists():
        rev = next(r["adapter_revision"] for r in load(T.M3_ROWS) if r["job"] == job)
        r = M.sh(T.fetch_cmd(job, rev, pc), env)
        if r.returncode != 0:
            raise SystemExit(f"{job}: adapter fetch failed\n{r.stderr[-1500:]}")


def main(argv):
    global NAME
    global C2_SET
    args, opts, flags, i = [], {"--cap-usd": "40", "--price": None, "--workers": "1", "--tag": None, "--models": "four"}, set(), 1
    while i < len(argv):
        if argv[i] in opts:
            opts[argv[i]], i = argv[i + 1], i + 2
            continue
        (flags.add if argv[i].startswith("--") else args.append)(argv[i])
        i += 1
    if flags - {"--no-sync", "--list"} or set(args) - set(PHASES):
        print(__doc__)
        return 2
    phases = [p for p in PHASES if p in args] or PHASES
    if opts["--models"] not in C2_SETS:
        raise SystemExit(f"--models must be one of {sorted(C2_SETS)}")
    C2_SET = opts["--models"]
    if C2_SET != "four" and (not opts["--tag"] or "b1" in phases):
        raise SystemExit("--models rest needs its own --tag and only the phases pilot c2")
    if "--list" in flags:
        print("\n".join(j[0] for p in phases for j in jobs(p)))
        return 0
    pc = os.environ.get("PC_DATA")
    if not pc:
        raise SystemExit("export PC_DATA first")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, capture_output=True,
                         check=True).stdout.strip().splitlines()[0]
    workers = int(opts["--workers"])
    if opts["--tag"]:
        NAME = f"baselines-{opts['--tag']}"
    price, cap = price_for(gpu, opts["--price"]), float(opts["--cap-usd"])
    if "b1" in phases and "A100" in gpu:
        raise SystemExit("b1 needs a smaller GPU than the A100 of the main study; run only: pilot c2")
    print(f"== {gpu}, ${price}/h, cap ${cap}", flush=True)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    out = Path(pc) / "runs" / NAME
    out.mkdir(parents=True, exist_ok=True)
    (RESULTS / NAME).mkdir(parents=True, exist_ok=True)
    runs, hours_file = RESULTS / NAME / "runs.jsonl", out / "hours.json"
    test_file, n_test = M.ensure_test_file(Path(pc) / "items")
    pilot_file = out / "pilot_items.json"     # not *.items.jsonl: that name is a run log
    pilot_file.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n"
                                  for x in pilot_items(load(Path(pc) / "items" / "dev_t2_t5_v0.jsonl"))), encoding="utf-8")
    for phase in phases:
        if phase == "c2":
            rows, used = load(runs), json.loads(hours_file.read_text()) if hours_file.exists() else {}
            proj = project(rows, n_test)
            if set(proj) != {j[0] for j in jobs("c2")}:
                raise SystemExit("c2 needs the full pilot first")
            need, spent = remaining(proj, rows, used), sum(used.values())
            if workers > 1:
                need = max(wall_hours(proj, rows, workers) - used.get(f"c2-wall-w{workers}", 0.0), 0.0)
            for j, h in proj.items():
                print(f"   {j}: about {h:.1f} h of steps", flush=True)
            total = (spent + need) * price
            print(f"== c2 projection: {need:.1f} h to run, ${need * price:.2f}; with ${spent * price:.2f} spent: ${total:.2f}", flush=True)
            if total > cap:
                raise SystemExit(f"== STOP: ${total:.2f} is over the ${cap} cap. Nothing is running now; the instance still bills.")
        par = workers if phase != "b1" else 1
        split, items_file = ("dev", pilot_file) if phase == "pilot" else ("test", test_file)
        todo = [j for j in jobs(phase) if not is_done(load(runs), j[0], phase, par)]
        print(f"== {phase}: {len(todo)} of {len(jobs(phase))} jobs to run, {par} at a time", flush=True)
        by_job = {j[0]: j for j in todo}

        def left_hours():
            used = json.loads(hours_file.read_text()) if hours_file.exists() else {}
            left = cap / price - sum(used.values())
            if left <= 0:
                raise SystemExit("== STOP: the cap is used up. The instance still bills.")
            return left

        def run_alone(job):
            _, arm, model = by_job[job]
            left, t = left_hours(), time.time()
            print(f"== {job}: start, {time.strftime('%Y-%m-%d %H:%M %Z')}, {left:.1f} h left in the cap", flush=True)
            try:
                M.timed(["timeout", f"{int(left * 3600) + 1}s", *command(arm, model, job, pc, split, items_file)],
                        out / f"{job}.log", env)
            finally:
                hours = add_hours(hours_file, job, (time.time() - t) / 3600)[job]
            return hours

        def finish(job, hours=None, alone=0):
            """Score a complete job, add its row, sync."""
            _, arm, model = by_job[job]
            res = score(pc, items_file, job)
            row = {"phase": phase, "job": job, "arm": arm, "model_id": model, "gpu": gpu, "usd_per_hour": price,
                   "gpu_hours": round(res["step_hours"] if par > 1 else hours, 4), "workers": par, "rerun_alone": alone, **res}
            with open(runs, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            (RESULTS / NAME / "table.md").write_text(table(load(runs)), encoding="utf-8")
            print(f"== {job}: overall {row['recovered']:.3f}, valid calls {row['valid_calls']:.2f}, {row['gpu_hours']:.2f} h", flush=True)
            if row["infra_failed"]:
                print(f"== WARNING {job}: {row['infra_failed']} items ran out of GPU memory; they count as failed", flush=True)
            if "--no-sync" not in flags:
                sync(job, env)

        if par == 1:
            for job, arm, model in todo:
                prefetch(arm, model, pc, env)
                finish(job, run_alone(job))
            continue
        for _, arm, model in todo:
            prefetch(arm, model, pc, env)
        later = {}

        def on_done(job, parts):
            # c2: keep the items that an earlier, stopped run already ran alone. The pilot is a timing: parts only.
            alone = merge([out, *parts] if phase == "c2" else parts, out, job, load(items_file))
            if alone:
                later[job] = alone
            else:
                finish(job)

        if todo:
            run_parallel(phase, todo, pc, split, items_file, par, left_hours(), hours_file, env, on_done)
        for job, alone in later.items():
            print(f"== {job}: {alone} items ran out of memory next to other processes; running them alone", flush=True)
            run_alone(job)
            finish(job, alone=alone)
    print("== baseline runner: ALL DONE. Check the sync lines, then delete the instance.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
