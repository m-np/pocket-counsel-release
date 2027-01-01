#!/usr/bin/env python3
"""Review items B1 (cost on a smaller GPU) and C2 (untrained baselines): analysis for the paper.

Usage (local, no GPU):
    python3 -I scripts/baseline_analysis.py [--draws N]

Needs $PC_DATA/runs/m3 (main sweep), $PC_DATA/runs/baselines (B1 logs, HF main),
$PC_DATA/runs/baselines-a100 (C2, four models, HF branch baselines-a100), $PC_DATA/runs/baselines-rest
(C2, the other 13 models, HF branch baselines-rest), and results/baselines*/runs.jsonl.
Writes results/baselines/summary.json and results/baselines/report.md.

C2: each untrained run is scored with the main-study definitions (m4_analysis: item_record, score =
mean of T2, T3, T4, T5 success_recovered). Its trained counterpart is the 3-seed mean of the main
sweep. One cluster bootstrap draw is shared by all runs; for the trained model the seeds are
resampled as in m4_analysis.bootstrap. "gain" = trained score - untrained score, with its 95% CI.
Valid calls and cut off are the runner's shares of model steps. "best" is the untrained setting with the
higher score; its gain is the smallest gain of training.

B1: seed 0 of each knee model on the RTX A6000 (one job at a time) against the same adapter on the
A100 (main sweep, seed 0): eval job hours, solved items, $ per solved item at 100% utilization, the
break-even utilization against the frontier agent ($ per solved item from results/frontier), and the
share of items whose raw outputs are the same on both GPUs. The H4 rows (3-seed means) are unchanged.
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_analysis as M  # noqa: E402

ROOT = M.ROOT
PRICES = {"A6000": 0.35, "A100": M.GPU_PRICE}
C2_FIRST = ["Qwen/Qwen2.5-3B-Instruct", "tiiuae/Falcon-H1-3B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "facebook/MobileLLM-R1-950M"]      # run first (tag a100); the other 13 models: tag rest
C2_MODELS = sorted(M.ALL_PARAMS, key=lambda m: (M.FAMILY[m], M.ALL_PARAMS[m]))
ARMS = ["agent", "rtr"]


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def trajs_of(path):
    t = defaultdict(list)
    for s in load_jsonl(path):
        t[s["item_id"]].append(s)
    return {k: sorted(v, key=lambda s: s["step"]) for k, v in t.items()}


def rec_row(items, trajs, texts):
    """success_recovered per item (0/1), in item order; an item without steps fails."""
    return np.array([M.item_record(it, trajs.get(it["item_id"], []), texts)["rec"] for it in items], dtype=float)


def score(rows, kind, w):
    """Mean over rows (seeds) of the type-balanced score; rows: 2-D array (runs x items)."""
    per = []
    for k in M.SCORE_TYPES:
        mk = w * (kind == k)
        per.append(float((rows * mk).sum(axis=1).mean() / mk.sum()))
    return sum(per) / len(per)


def per_type(row, kind):
    out = {k: float(row[kind == k].mean()) for k in ("T2", "T2 para", "T3", "T4", "T5")}
    out["score"] = sum(out[k] for k in M.SCORE_TYPES) / len(M.SCORE_TYPES)
    return out


def tag_of(m):
    return "baselines-a100" if m in C2_FIRST else "baselines-rest"


def c2(pc, d, texts, draws, seed=0):
    runner = {r["job"]: r for t in ("baselines-a100", "baselines-rest")
              for r in load_jsonl(ROOT / "results" / t / "runs.jsonl") if r["phase"] == "c2"}
    rows, trained = {}, {}
    for m in C2_MODELS:
        trained[m] = d.rec[d.jobs_of[m]]
        for arm in ARMS:
            job = f"c2-{arm}-{m.split('/')[-1]}"
            folder = Path(pc) / "runs" / tag_of(m)
            ends = load_jsonl(folder / f"{job}.items.jsonl")
            if len(ends) != len(d.items) or {e["item_id"] for e in ends} != {it["item_id"] for it in d.items}:
                raise SystemExit(f"{job}: not the full test set")
            rows[(m, arm)] = rec_row(d.items, trajs_of(folder / f"{job}.steps.jsonl"), texts)
    ones = np.ones(len(d.items))
    rng = np.random.default_rng(seed)
    boot = defaultdict(list)
    for _ in range(draws):
        counts = rng.multinomial(d.n_units, np.full(d.n_units, 1 / d.n_units))
        w = counts[d.unit].astype(float)
        for m in C2_MODELS:
            t = trained[m]
            ts = score(t[rng.integers(0, len(t), len(t))], d.kind, w)
            boot[(m, "trained")].append(ts)
            for arm in ARMS:
                u = score(rows[(m, arm)][None, :], d.kind, w)
                boot[(m, arm)].append(u)
                boot[(m, arm, "gain")].append(ts - u)
    ci = lambda k: M.interval(np.array(boot[k]), 0.95)  # noqa: E731
    out = {}
    for m in C2_MODELS:
        t = trained[m]
        tp = {k: float(np.mean([per_type(r, d.kind)[k] for r in t])) for k in ("T2", "T2 para", "T3", "T4", "T5", "score")}
        o = {"family": M.FAMILY[m], "params": M.ALL_PARAMS[m], "tag": tag_of(m),
             "trained": {"point": tp, "ci95": ci((m, "trained")), "seeds": len(t)}}
        for arm in ARMS:
            r = runner[f"c2-{arm}-{m.split('/')[-1]}"]
            o[arm] = {"point": per_type(rows[(m, arm)], d.kind), "ci95": ci((m, arm)),
                      "gain": {"point": tp["score"] - score(rows[(m, arm)][None, :], d.kind, ones), "ci95": ci((m, arm, "gain"))},
                      "solved": int(rows[(m, arm)].sum()), "valid_calls": r["valid_calls"], "cut_off": r["cut_off"],
                      "status": r["status"], "gpu_hours": r["gpu_hours"]}
        o["best"] = max(ARMS, key=lambda a: o[a]["point"]["score"])
        out[m] = o
    return out


def b1(pc, d, texts):
    frontier = json.load(open(ROOT / "results" / "frontier" / "summary.json"))
    f_per_solved = frontier["frontier"]["usd_per_solved"]
    knees = sorted(frontier["knees"]["all"].values(), key=lambda m: (M.FAMILY[m], M.ALL_PARAMS[m]))
    runner = {r["job"]: r for r in load_jsonl(ROOT / "results" / "baselines" / "runs.jsonl") if r["phase"] == "b1"}
    m3 = {r["job"]: r for r in load_jsonl(ROOT / "results" / "m3" / "runs.jsonl")}
    out = {}
    for m in knees:
        job = f"{m.split('/')[-1]}-s0"
        small = trajs_of(Path(pc) / "runs" / "baselines" / f"b1-{job}.steps.jsonl")
        big = trajs_of(Path(pc) / "runs" / "m3" / f"{M.run_id(job)}.steps.jsonl")
        same = sum([s["raw_output"] for s in small.get(i, [])] == [s["raw_output"] for s in big.get(i, [])]
                   for i in (it["item_id"] for it in d.items)) / len(d.items)
        o = {}
        for gpu, trajs, hours in (("A6000", small, runner[f"b1-{job}"]["gpu_hours"]), ("A100", big, m3[job]["gpu_hours"]["eval"])):
            solved = int(rec_row(d.items, trajs, texts).sum())
            per = PRICES[gpu] * hours / solved
            o[gpu] = {"usd_per_hour": PRICES[gpu], "eval_hours": hours, "solved": solved, "usd_per_solved_100": per,
                      "break_even_utilization": per / f_per_solved}
        o["same_outputs"] = same
        out[m] = o
    return {"frontier_usd_per_solved": f_per_solved, "models": out}


def report(s):
    lines = ["# B1 and C2: analysis", "", "Generated by scripts/baseline_analysis.py. Do not edit.", "",
             "## C2: untrained baselines (score = mean of T2 to T5 success_recovered)", "",
             "| Model | Arm | Score [95% CI] | T2 | T2 para | T3 | T4 | T5 | Solved | Valid calls | Cut off | Gain [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, o in s["c2"].items():
        t = o["trained"]
        lines.append(f"| {m.split('/')[-1]} | trained ({t['seeds']} seeds) | {t['point']['score']:.3f} "
                     f"[{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}] | " +
                     " | ".join(f"{t['point'][k]:.2f}" for k in ("T2", "T2 para", "T3", "T4", "T5")) + " | | | | |")
        for arm in ARMS:
            a = o[arm]
            lines.append(f"| | {arm} | {a['point']['score']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | " +
                         " | ".join(f"{a['point'][k]:.2f}" for k in ("T2", "T2 para", "T3", "T4", "T5")) +
                         f" | {a['solved']} | {a['valid_calls']:.2f} | {a['cut_off']:.2f} | "
                         f"{a['gain']['point']:.3f} [{a['gain']['ci95'][0]:.3f}, {a['gain']['ci95'][1]:.3f}] |")
    b = s["b1"]
    lines += ["", f"## B1: seed 0 on an RTX A6000 vs the A100 (frontier: ${b['frontier_usd_per_solved']:.4f} per solved item)", "",
              "| Model | A6000 h | A100 h | Solved A6000 / A100 | $/solved 100% A6000 / A100 | Break-even A6000 / A100 | Same outputs |",
              "|---|---|---|---|---|---|---|"]
    for m, o in b["models"].items():
        x, y = o["A6000"], o["A100"]
        lines.append(f"| {m.split('/')[-1]} | {x['eval_hours']:.2f} | {y['eval_hours']:.2f} | {x['solved']} / {y['solved']} | "
                     f"{x['usd_per_solved_100']:.4f} / {y['usd_per_solved_100']:.4f} | "
                     f"{x['break_even_utilization']:.0%} / {y['break_even_utilization']:.0%} | {o['same_outputs']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = os.environ.get("PC_DATA") or sys.exit("export PC_DATA first")
    d = M.load(pc, draws, models={m: M.ALL_PARAMS[m] for m in C2_MODELS})
    texts = M.support_texts(load_jsonl(Path(pc) / "sections" / "sections_v0.jsonl"))
    s = {"draws": draws, "c2": c2(pc, d, texts, draws), "b1": b1(pc, d, texts)}
    ext = json.load(open(ROOT / "results" / "ext" / "summary.json"))["models"]
    for m in C2_MODELS:     # same definitions as the paper: the trained points must match
        a, b = s["c2"][m]["trained"]["point"]["score"], ext[m]["point"]["score"]
        if abs(a - b) > 1e-9:
            raise SystemExit(f"{m}: trained score {a} differs from results/ext ({b})")
    out = ROOT / "results" / "baselines"
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "report.md").write_text(report(s))
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
