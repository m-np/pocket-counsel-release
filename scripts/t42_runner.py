#!/usr/bin/env python3
"""Title 42 transfer runs (docs/preregistration-t42-v1.md): evaluation only, no training.

Usage (GPU instance, repo root, inside tmux, venv active, PC_DATA and HF_TOKEN set):
    python -I scripts/t42_runner.py [--only floors|control|t42] [--no-sync]

Phases, in the registered order (the gpt-6.1-sol ceiling is an API run, not here):
1. floors: floor (b) on the Title 42 items, base Falcon-H1-3B and MobileLLM-R1-950M, no
   retrieval, plain-answer prompt, both as first run ("unknown" allowed) and --no-unknown,
   with the main-study token limits and batches (decisions 2026-11-09, 2026-11-13).
2. control: the seed 0 adapter of each of the 17 models on the main test (T2 to T5,
   eval/test_manifest_v0.json) with the four-title corpus, index, and prompt.
3. t42: all 51 M3 adapters on the frozen Title 42 items (eval/test_manifest_t42_v1.json),
   four-title corpus, index, and prompt (eval_lora.py --corpus t42).

Every item is checked against its frozen manifest before any run. Adapters come from
$PC_DATA/adapters/m3/<job>; a missing one is fetched from HF at the revision in its
results/m3/runs.jsonl row. A job is done when its row is in results/t42/runs.jsonl, so the
same command continues after a stop (eval_lora.py --resume keeps finished items).
After each job: logs to HF (fetch_data.py push), then results/t42 and data_manifest.json
to git. A failed sync does not stop the runner; a failed eval does.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m3_runner as M  # noqa: E402

RESULTS = ROOT / "results" / "t42"
M3_ROWS = ROOT / "results" / "m3" / "runs.jsonl"
T42_MANIFEST = ROOT / "eval" / "test_manifest_t42_v1.json"
T42_ITEMS = "t42/items/test_t42_v1.jsonl"
T42_SECTIONS = "t42/sections_all_t42.jsonl"
T42_INDEX = "index/bge-base-t42"
PHASES = ["floors", "control", "t42"]
GROUPS = ["T2", "T2 para", "T3", "T4", "T5A", "T5B"]
# model, short name, batch, max new tokens: the main-study floor (b) settings.
FLOOR_MODELS = [("tiiuae/Falcon-H1-3B-Instruct", "falcon-h1-3b", 1, 32),
                ("facebook/MobileLLM-R1-950M", "mobilellm-r1-950m", 32, 128)]
FLOOR_MODES = [("unknown", []), ("no_unknown", ["--no-unknown"])]


def t42_items(path, manifest):
    """The frozen Title 42 items, each checked against its manifest hash, in manifest order."""
    want = manifest["items"]
    found = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        it = json.loads(line)
        if it["item_id"] not in want or M.sha(M.canon(it)) != want[it["item_id"]]["sha256"]:
            raise ValueError(f"{it['item_id']}: does not match the frozen Title 42 manifest")
        found[it["item_id"]] = it
    if set(found) != set(want):
        raise ValueError(f"Title 42 items: found {len(found)} of {len(want)}")
    return [found[k] for k in sorted(found)]


def check_sections(path, manifest):
    want = manifest["files"]["$PC_DATA/" + T42_SECTIONS]
    got = M.sha(Path(path).read_bytes().decode("utf-8"))
    if got != want:
        raise ValueError(f"{path}: sha256 {got[:12]} is not the frozen {want[:12]}")


def m3_jobs(rows):
    """[(job, model entry, seed, adapter revision)] for the 51 M3 jobs, in runs.jsonl order."""
    return [(r["job"], {"id": r["model_id"]}, r["seed"], r["adapter_revision"]) for r in rows]


def phase_jobs(phase, rows):
    allj = m3_jobs(rows)
    return [j for j in allj if j[2] == 0] if phase == "control" else allj


def run_id(phase, job):
    return f"{phase}-{job}-test"


def eval_cmd(phase, m, seed, job, pc, items_file):
    p = Path(pc)
    return [sys.executable, "-I", "scripts/eval_lora.py", m["id"], str(p / "adapters" / "m3" / job / "adapter"),
            str(p / T42_SECTIONS), str(p / T42_INDEX), str(p / "runs" / "t42"), str(seed), "test",
            str(items_file), "--run-id", run_id(phase, job), "--resume", "--corpus", "t42"]


def fetch_cmd(job, revision, pc):
    """The HF repo mirrors $PC_DATA/adapters, so an M3 run folder is m3/<job> there."""
    return [sys.executable, "-I", "scripts/adapters_hub.py", "fetch", revision,
            str(Path(pc) / "adapters"), f"m3/{job}"]


def floor_cmd(model_id, out_file, batch, max_new, flags, items_file):
    return [sys.executable, "-I", "scripts/floor_plain.py", *flags, model_id, str(out_file),
            str(batch), str(max_new), str(items_file)]


def score(pc, items_file, phase, job):
    """Per-group and overall success of one run, scored with the four-title section texts."""
    from score_run import summarize
    from scoring import support_texts
    load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]  # noqa: E731
    out = Path(pc) / "runs" / "t42"
    ends = {r["item_id"]: r for r in load(out / f"{run_id(phase, job)}.items.jsonl")}
    items = load(items_file)
    if set(ends) != {it["item_id"] for it in items}:
        raise ValueError(f"{phase} {job}: run has {len(ends)} of {len(items)} items")
    rows = summarize(items, load(out / f"{run_id(phase, job)}.steps.jsonl"), ends,
                     support_texts(load(Path(pc) / T42_SECTIONS)))
    groups = {g: {"n": r["n"], "recovered": r["rec"] / r["n"], "strict": r["strict"] / r["n"], "step_limit": r["limit"]}
              for g, r in sorted(rows.items())}
    n = sum(r["n"] for r in rows.values())
    return {"groups": groups, "n": n, "recovered": sum(r["rec"] for r in rows.values()) / n,
            "strict": sum(r["strict"] for r in rows.values()) / n,
            "infra_failed": sum(e["status"] == "infra_failed" for e in ends.values())}


def done_jobs(path):
    if not Path(path).exists():
        return set()
    return {(r["phase"], r["job"]) for r in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip())}


def table(rows):
    head = ["Phase", "Job", "Seed"] + GROUPS + ["Overall", "Infra failed", "Eval GPU-h"]
    lines = ["# Title 42 runs: test success_recovered per job", "",
             "Generated by scripts/t42_runner.py from runs.jsonl (prereg-t42-v1). control = main test, "
             "four-title corpus and prompt, seed 0; t42 = Title 42 items.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["phase"], r["job"], str(r["seed"])]
        cells += [f"{r['groups'][g]['recovered']:.2f}" if g in r["groups"] else "-" for g in GROUPS]
        cells += [f"{r['recovered']:.3f}", str(r["infra_failed"]), f"{r['eval_gpu_hours']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def sync(label, env):
    r = M.sh([sys.executable, "-I", "scripts/fetch_data.py", "push", f"T42 logs {label}"], env)
    if r.returncode != 0:
        print(f"== sync: logs FAILED\n{r.stderr[-1500:]}", flush=True)
    steps = [["git", "add", "results/t42", "data_manifest.json"],
             ["git", "commit", "-q", "-m", f"Title 42 results: {label}"],
             ["git", "pull", "-q", "--rebase"], ["git", "push", "-q"]]
    for cmd in steps:
        r = M.sh(cmd, env)
        if r.returncode != 0 and not (cmd[1] == "commit" and "nothing to commit" in r.stdout):
            print(f"== sync: git FAILED at {' '.join(cmd)}\n{r.stdout[-500:]}{r.stderr[-1000:]}", flush=True)
            return
    print("== sync: results pushed to git", flush=True)


def run_floors(pc, items_file, env, do_sync):
    out = Path(pc) / "runs" / "t42" / "floor_b"
    out.mkdir(parents=True, exist_ok=True)
    res = RESULTS / "floor_b"
    res.mkdir(parents=True, exist_ok=True)
    for mode, flags in FLOOR_MODES:
        summary = res / f"{mode}.txt"
        if summary.exists():
            print(f"== floor (b) {mode}: done before", flush=True)
            continue
        parts = []
        for model_id, name, batch, max_new in FLOOR_MODELS:
            print(f"== floor (b) {mode}: {model_id}", flush=True)
            log = out / f"{name}-{mode}.log"
            log.write_text("")
            M.timed(floor_cmd(model_id, out / f"{name}-{mode}.jsonl", batch, max_new, flags, items_file), log, env)
            parts.append("\n".join(log.read_text(encoding="utf-8").splitlines()[-8:]))
        summary.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        print(summary.read_text(), flush=True)
        if do_sync:
            sync(f"floor (b) {mode}", env)


def run_job(phase, job, m, seed, rev, pc, items_file, env, do_sync):
    out = Path(pc) / "runs" / "t42"
    out.mkdir(parents=True, exist_ok=True)
    if not (Path(pc) / "adapters" / "m3" / job / "adapter").exists():
        print(f"== {job}: fetching adapter at {rev[:12]}", flush=True)
        r = M.sh(fetch_cmd(job, rev, pc), env)
        if r.returncode != 0:
            raise SystemExit(f"{job}: adapter fetch failed\n{r.stderr[-1500:]}")
    print(f"== {phase} {job}: eval", flush=True)
    hours = M.timed(eval_cmd(phase, m, seed, job, pc, items_file), out / f"{run_id(phase, job)}.eval.log", env)
    hpath = out / f"{run_id(phase, job)}.hours.json"
    total = hours + (json.loads(hpath.read_text())["eval"] if hpath.exists() else 0.0)
    hpath.write_text(json.dumps({"eval": total}))
    scores = score(pc, items_file, phase, job)
    row = {"phase": phase, "job": job, "model_id": m["id"], "seed": seed, "adapter_revision": rev,
           "corpus": "t42", "eval_gpu_hours": round(total, 3), **scores}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    rows = [json.loads(line) for line in open(RESULTS / "runs.jsonl", encoding="utf-8") if line.strip()]
    (RESULTS / "table.md").write_text(table(rows), encoding="utf-8")
    print(f"== {phase} {job}: overall {scores['recovered']:.3f}, " +
          " ".join(f"{g} {v['recovered']:.2f}" for g, v in scores["groups"].items()), flush=True)
    if do_sync:
        sync(f"{phase} {job}", env)


def main(argv):
    args = argv[1:]
    phases = PHASES
    if "--only" in args:
        phases = [args[args.index("--only") + 1]]
        if phases[0] not in PHASES:
            raise SystemExit(f"--only must be one of {PHASES}")
    do_sync = "--no-sync" not in args
    pc = os.environ.get("PC_DATA")
    if not pc:
        raise SystemExit("export PC_DATA first")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    manifest = json.load(open(T42_MANIFEST))
    check_sections(Path(pc) / T42_SECTIONS, manifest)
    t42_file = Path(pc) / T42_ITEMS
    n42 = len(t42_items(t42_file, manifest))
    main_file, n_main = M.ensure_test_file(Path(pc) / "items")
    print(f"== items match the frozen manifests: Title 42 {n42}, main test {n_main}", flush=True)
    rows = [json.loads(line) for line in open(M3_ROWS, encoding="utf-8") if line.strip()]
    if len(rows) != 51 or any(r["adapter_revision"] is None for r in rows):
        raise SystemExit("results/m3/runs.jsonl must hold 51 jobs, each with an adapter revision")
    done = done_jobs(RESULTS / "runs.jsonl")
    for phase in phases:
        if phase == "floors":
            run_floors(pc, t42_file, env, do_sync)
            continue
        items_file = main_file if phase == "control" else t42_file
        todo = [j for j in phase_jobs(phase, rows) if (phase, j[0]) not in done]
        print(f"== {phase}: {len(todo)} jobs to run", flush=True)
        for job, m, seed, rev in todo:
            run_job(phase, job, m, seed, rev, pc, items_file, env, do_sync)
    print("== Title 42 runner: all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
