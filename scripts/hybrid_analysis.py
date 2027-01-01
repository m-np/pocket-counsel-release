#!/usr/bin/env python3
"""Review item C1 (post hoc): a small agent that escalates some items to the frontier agent.

Usage (local, no GPU, no API; logs in $PC_DATA/runs/m3 and $PC_DATA/runs/frontier):
    python3 -I scripts/hybrid_analysis.py [--draws N]

A replay of finished main-test runs: an escalated item takes the frontier run's result and API
cost for that item, any other item keeps the small model's result. Rules fixed on 2026-12-06,
before the first run (docs/decisions.md); none has a parameter chosen on the test set.

- disagree: run all three seeds. Escalate when the final answers are not all the same, or when no
  seed finishes. Answer = the final action and its set of (slot, value) claims; citations are not
  compared. Local cost: three runs.
- type: escalate when a naive Bayes classifier calls the question T4. Word unigrams and bigrams,
  add-one smoothing, equal class priors, trained on the train_v1 questions only. Local cost: one run.
- either: escalate when disagree or type does. Local cost: three runs.
- gold type: escalate the true T4 items (an upper reference for type; not deployable).

Success of an item the small model keeps = mean over its three seeds. Every policy is compared with
small only, frontier only, and random escalation at the same rate (its expected score, computed per
item as (1 - rate) small + rate frontier). Score = equal-weight mean of T2 to T5, as m4_analysis.
Intervals: cluster bootstrap over units (2,000 draws, seed 0), paired; the seeds are not resampled,
because disagree uses all three. Cost per solved item as H4: GPU-hours x price / utilization plus the
API cost of the escalated items, over solved T2 to T5 items with the paraphrased T2 subset. Local cost
is charged for every item, escalated or not, so the cost of type and gold type is an upper estimate.
"""
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frontier_analysis as F  # noqa: E402
import m4_analysis as M  # noqa: E402
from frontier_agent import PRICE_IN, PRICE_OUT  # noqa: E402
from scoring import final_call  # noqa: E402

POLICIES = {"disagree": 3, "type": 1, "either": 3, "gold type": 1}   # local runs per item


def answer_key(call):
    """Comparable form of a final call; None when the run did not finish."""
    if call is None:
        return None
    if call["name"] != "answer_with_citations":
        return (call["name"],)
    return (call["name"], frozenset((str(c.get("slot")), str(c.get("value")).strip().lower())
                                    for c in call["arguments"]["claims"]))


def disagree(keys):
    return len(set(keys)) > 1 or keys[0] is None


def features(q):
    w = re.findall(r"[a-z]+|[0-9]+", q.lower())
    return w + [a + " " + b for a, b in zip(w, w[1:])]


class T4Detector:
    """Naive Bayes, T4 against the rest, equal priors."""

    def __init__(self, questions, is_t4):
        self.c = {True: Counter(), False: Counter()}
        for q, y in zip(questions, is_t4):
            self.c[bool(y)].update(features(q))
        self.v = len(set(self.c[True]) | set(self.c[False]))
        self.n = {y: sum(c.values()) for y, c in self.c.items()}

    def __call__(self, q):
        lp = {y: sum(math.log((self.c[y][f] + 1) / (self.n[y] + self.v)) for f in features(q)) for y in self.c}
        return lp[True] > lp[False]


def score(v, w, kind):
    return sum((v * w * (kind == k)).sum() / (w * (kind == k)).sum() for k in M.SCORE_TYPES) / len(M.SCORE_TYPES)


def evaluate(small, front, esc, usd_item, hours, runs, kind, weights):
    """One policy for one model. small: seed-mean success per item; esc: escalated items (bool)."""
    esc = np.asarray(esc, dtype=bool)
    hyb, rate = np.where(esc, front, small), float(esc.mean())
    rand = (1 - rate) * small + rate * front
    ones = np.ones(len(small))
    ref = {"small": small, "frontier": front, "random": rand}
    out = {"escalated": rate, "escalated_by_type": {k: float(esc[kind == k].mean()) for k in sorted(set(kind))},
           "score": score(hyb, ones, kind), "by_type": {k: float(hyb[kind == k].mean()) for k in sorted(set(kind))},
           "score_ci95": M.interval(np.array([score(hyb, w, kind) for w in weights]), 0.95), "minus": {}}
    for name, r in ref.items():
        out["minus"][name] = {"point": score(hyb, ones, kind) - score(r, ones, kind),
                              "ci95": M.interval(np.array([score(hyb, w, kind) - score(r, w, kind) for w in weights]), 0.95)}
    out["solved"], api = float(hyb.sum()), float(usd_item[esc].sum())
    out["usd_per_solved"] = {str(u): (M.GPU_PRICE * hours * runs / u + api) / out["solved"] for u in M.UTILIZATION}
    return out


def unit_weights(d, draws, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < draws:
        w = np.bincount(rng.integers(0, d.n_units, d.n_units), minlength=d.n_units)[d.unit].astype(float)
        if all((w * (d.kind == k)).sum() > 0 for k in M.SCORE_TYPES):
            out.append(w)
    return out


def by_item(path):
    tr = defaultdict(list)
    for s in F.load_jsonl(path):
        tr[s["item_id"]].append(s)
    return {i: sorted(t, key=lambda s: s["step"]) for i, t in tr.items()}


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = Path(os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data")))
    d = M.load(pc, draws, models=M.ALL_PARAMS)
    texts = M.support_texts(F.load_jsonl(pc / "sections" / "sections_v0.jsonl"))
    ft = by_item(pc / "runs" / "frontier" / f"{F.RUN}.steps.jsonl")
    ids = [it["item_id"] for it in d.items]
    front = np.array([M.item_record(it, ft[it["item_id"]], texts)["rec"] for it in d.items], dtype=float)
    usd = np.array([sum(s["tokens"]["prompt"] * PRICE_IN + s["tokens"]["completion"] * PRICE_OUT for s in ft[i]) for i in ids])
    train = F.load_jsonl(pc / "items" / "train_v1.jsonl")
    det = T4Detector([i["question"] for i in train], [i["type"] == "T4" for i in train])
    is_type = np.array([det(it["question"]) for it in d.items])
    gold_t4 = d.kind == "T4"
    weights = unit_weights(d, draws)
    ones = np.ones(len(ids))
    res = {"draws": draws, "frontier": {"score": score(front, ones, d.kind), "usd_per_solved": float(usd.sum() / front.sum())},
           "detector": {"test_flagged_by_type": {k: float(is_type[d.kind == k].mean()) for k in sorted(set(d.kind))}},
           "models": {}}
    for m in d.models:
        jobs = d.jobs_of[m]
        small = d.rec[jobs].mean(axis=0)
        hours = float(np.mean([d.rows[j]["gpu_hours"]["eval"] for j in jobs]))
        trs = [by_item(pc / "runs" / "m3" / f"{M.run_id(d.rows[j]['job'])}.steps.jsonl") for j in jobs]
        dis = np.array([disagree([answer_key(final_call(t[i])) for t in trs]) for i in ids])
        esc = {"disagree": dis, "type": is_type, "either": dis | is_type, "gold type": gold_t4}
        wrong = small < 1
        res["models"][m] = {
            "family": M.FAMILY[m], "params": M.ALL_PARAMS[m], "eval_gpu_hours": hours,
            "small": {"score": score(small, ones, d.kind),
                      "usd_per_solved": {str(u): M.GPU_PRICE * hours / u / float(small.sum()) for u in M.UTILIZATION}},
            "agree_but_fail": {k: float((~dis & wrong)[d.kind == k].mean()) for k in sorted(set(d.kind))},
            "policies": {p: evaluate(small, front, esc[p], usd, hours, n, d.kind, weights) for p, n in POLICIES.items()}}
    out = M.ROOT / "results" / "hybrid"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(res), encoding="utf-8")
    print(report(res))
    return 0


def report(s):
    f = s["frontier"]
    lines = ["# Hybrid escalation (post hoc replay, scripts/hybrid_analysis.py)", "",
             f"Frontier only: score {f['score']:.3f}, ${f['usd_per_solved']:.4f} per solved item.",
             "T4 detector, share flagged: " + ", ".join(f"{k} {v:.2f}" for k, v in s["detector"]["test_flagged_by_type"].items()), "",
             "| Model | Policy | Escalated | Score [95%] | minus small | minus random | minus frontier | $ 10% | $ 50% | $ 100% |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    ci = lambda x: f"{x['point']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"  # noqa: E731
    usd = lambda u: " | ".join(f"{u[str(k)]:.4f}" for k in M.UTILIZATION)  # noqa: E731
    for m, v in s["models"].items():
        lines.append(f"| {M.short(m)} | small only | 0.00 | {v['small']['score']:.3f} | | | | {usd(v['small']['usd_per_solved'])} |")
        for p, x in v["policies"].items():
            lines.append(f"| {M.short(m)} | {p} | {x['escalated']:.2f} | {x['score']:.3f} [{x['score_ci95'][0]:.3f}, {x['score_ci95'][1]:.3f}] | "
                         f"{ci(x['minus']['small'])} | {ci(x['minus']['random'])} | {ci(x['minus']['frontier'])} | {usd(x['usd_per_solved'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main(sys.argv))
