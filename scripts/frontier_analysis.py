#!/usr/bin/env python3
"""Frontier agent run: X (prereg section 2) and H4 (prereg section 1, exploratory).

Usage (local, no GPU; M3 logs in $PC_DATA/runs/m3, the frontier run in $PC_DATA/runs/frontier):
    python3 -I scripts/frontier_analysis.py [--draws N]

The frontier run is scripts/frontier_agent.py with gpt-6.1-sol: the same four tools,
environment, prompt, and step limit as the small models, on the 479 frozen main-test items.
Writes results/frontier/summary.json and results/frontier/report.md.

- Frontier measures: as m4_analysis.measures (score, per type, strict, unsupported-claim rate,
  the reported-only metrics). No T1 run (T1 is not in the score).
- X = model score / frontier score, per model (seed mean), in two ways (prereg section 2):
  all test items, and the items the frontier fails closed-book (the latest closed-book probe
  of each item, runs/closedbook-*.jsonl). The interval is the paired ratio from the same
  cluster bootstrap as m4_analysis (one unit draw shared by all models and the frontier,
  2,000 draws, seed 0). On the closed-book subset a type with no items in a draw gives no
  score; such draws are left out of that interval.
- Frontier marks A and Y per type T2 to T5 (97.5% bounds, as m4_analysis H2): reported.
- Y placeholder (CLAUDE.md): the frontier unsupported-claim rate, reported.
- H4: cost per solved item, local vs frontier. Solved = success_recovered summed over T2 to
  T5 items with the paraphrased T2 subset (as m4_analysis h4_local). Local = eval GPU-hours
  (seed mean, results/m3/runs.jsonl) x $1.09 / utilization / solved. Frontier = API cost of
  the run's tokens ($2 / $10 per 1M input / output) / solved. Verdict per model and
  utilization (10, 50, 100%): local cheaper or not; break-even utilization = the utilization at
  which both cost the same (local is cheaper above it). "At the knee size": the score knees of
  results/m4/summary.json (registered families) and results/ext/summary.json (all five).
- Search on paraphrased T2 (descriptive): per model (seed mean) and the frontier, the share of
  the 68 paraphrased items where some search returns a required section in its hits, where
  the first search does, where the first query is the question word for word (case and
  surrounding space ignored), and the mean number of searches per item. Original-wording T2
  beside it. Same hit rule as t42_analysis.retrieval_stats.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_analysis as M  # noqa: E402
from frontier_agent import PRICE_IN, PRICE_OUT  # noqa: E402

RUN = "frontier-gpt-6.1-sol-test"
CLOSED_BOOK = ["closedbook-20261108T043406.jsonl", "closedbook-t3-20261109T034120.jsonl",
               "closedbook-rest-20261109T051559.jsonl"]   # oldest first; a later file wins


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def closed_book_pass(records_by_file):
    """{item_id: pass} from the latest file that holds the item (files oldest first),
    and the number of items whose result differs between files."""
    out, seen = {}, defaultdict(set)
    for recs in records_by_file:
        latest = {}
        for r in recs:
            latest[r["item_id"]] = bool(r["pass"])
        for k, v in latest.items():
            seen[k].add(v)
        out.update(latest)
    return out, sum(len(v) > 1 for v in seen.values())


def api_cost(steps):
    tin = sum(s["tokens"]["prompt"] for s in steps)
    tout = sum(s["tokens"]["completion"] for s in steps)
    return tin, tout, tin * PRICE_IN + tout * PRICE_OUT


def solved(rec_row, kinds):
    return float(rec_row[np.isin(kinds, M.SCORE_TYPES + ["T2 para"])].sum())


def h4_verdicts(local_hours, local_solved, frontier_per_solved, price=M.GPU_PRICE, utils=M.UTILIZATION):
    per = {str(u): price * local_hours / u / local_solved for u in utils}
    return {"usd_per_solved": per, "cheaper": {u: bool(v < frontier_per_solved) for u, v in per.items()},
            "break_even_utilization": price * local_hours / local_solved / frontier_per_solved}


def search_stats(trajs, items):
    """{"found_any", "found_first", "verbatim_first", "searches"} over items (trajs: item_id -> steps)."""
    n = any_ = first = verb = searches = 0
    for it in items:
        steps = sorted(trajs.get(it["item_id"], []), key=lambda s: s["step"])
        calls = [s for s in steps if (s.get("parsed_call") or {}).get("name") == "search"
                 and isinstance(s.get("tool_result"), dict)]
        gold = set(it["gold"]["required"])
        hits = [{h["section_id"] for h in s["tool_result"].get("hits", [])} for s in calls]
        n += 1
        searches += len(calls)
        any_ += any(gold & h for h in hits)
        first += bool(hits and gold & hits[0])
        verb += bool(calls and calls[0]["parsed_call"]["arguments"].get("query", "").strip().lower()
                     == it["question"].strip().lower())
    return {"n": n, "found_any": any_ / n, "found_first": first / n, "verbatim_first": verb / n,
            "searches": searches / n} if n else {}


def group_search_stats(per_run, items):
    """Seed mean of search_stats over runs, for original-wording T2 and paraphrased T2."""
    groups = {"T2": [it for it in items if M.kind(it) == "T2"], "T2 para": [it for it in items if M.kind(it) == "T2 para"]}
    out = {}
    for g, its in groups.items():
        rows = [search_stats(tr, its) for tr in per_run]
        out[g] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return out


def frontier_data(d, records):
    """A one-job Data-like object for m4_analysis.measures (T1 left empty, dropped later)."""
    f = SimpleNamespace(kind=d.kind, t5a=d.t5a, t1=np.zeros((1, 1)))
    for key in ("rec", "strict", "claims", "unsup"):
        setattr(f, key, np.array([[records[it["item_id"]][key] for it in d.items]], dtype=float))
    names = list(records[d.items[0]["item_id"]]["x"])
    f.xnum = {n: np.array([[records[it["item_id"]]["x"][n][0] for it in d.items]], dtype=float) for n in names}
    f.xden = {n: np.array([[records[it["item_id"]]["x"][n][1] for it in d.items]], dtype=float) for n in names}
    return f


def measures_f(f, w):
    out = M.measures(f, [0], w, np.ones(1))
    out.pop("T1")
    return out


def score_only(d, jobs, w):
    """Seed-mean score (T2 to T5, equal weight) with item weights w; nan if a type has none."""
    vals = []
    for k in M.SCORE_TYPES:
        ww = w * (d.kind == k)
        if not ww.sum():
            return float("nan")
        vals.append(float((d.rec[jobs] * ww).sum(axis=1).mean() / ww.sum()))
    return sum(vals) / len(vals)


def analyse(d, f, cb_fail, draws, seed=0):
    ones = np.ones(len(d.items))
    sub = cb_fail.astype(float)
    point_f = measures_f(f, ones)
    point = {"all": {}, "closed-book fail": {}}
    fs = {"all": score_only(f, [0], ones), "closed-book fail": score_only(f, [0], sub)}
    for m in d.models:
        for name, w in (("all", ones), ("closed-book fail", sub)):
            point[name][m] = score_only(d, d.jobs_of[m], w) / fs[name]
    rng = np.random.default_rng(seed)
    boot_f = defaultdict(list)
    ratios = {name: {m: [] for m in d.models} for name in point}
    for _ in range(draws):
        counts = rng.multinomial(d.n_units, np.full(d.n_units, 1 / d.n_units))
        w = counts[d.unit].astype(float)
        for k, v in measures_f(f, w).items():
            boot_f[k].append(v)
        top = {"all": score_only(f, [0], w), "closed-book fail": score_only(f, [0], w * sub)}
        for m in d.models:
            jobs = d.jobs_of[m]
            pick = [jobs[i] for i in rng.integers(0, len(jobs), len(jobs))]
            for name, ww in (("all", w), ("closed-book fail", w * sub)):
                ratios[name][m].append(score_only(d, pick, ww) / top[name])
    x = {name: {m: {"point": point[name][m], "ci95": M.interval(np.array(ratios[name][m]), 0.95)}
                for m in d.models} for name in point}
    marks = {}
    for k in M.SCORE_TYPES:
        lo = M.interval(np.array(boot_f[k]), 0.975)[0]
        hi = M.interval(np.array(boot_f[f"unsupported {k}"]), 0.975)[1]
        marks[k] = {"rec_lower": lo, "unsupported_upper": hi, "A": bool(lo >= M.MARK_A), "Y": bool(hi <= M.MARK_Y)}
    marks = {"types": marks, "reliable": all(v["A"] and v["Y"] for v in marks.values())}
    return point_f, {k: M.interval(np.array(v), 0.95) for k, v in boot_f.items()}, fs, x, marks


def knee_models():
    m4 = json.load(open(M.ROOT / "results" / "m4" / "summary.json"))
    ext = json.load(open(M.ROOT / "results" / "ext" / "summary.json"))
    return ({fam: v["score"]["knee"] for fam, v in m4["knee"].items()},
            {fam: v["largest"]["score"]["knee"] for fam, v in ext["e2"].items()})


def report(s):
    fr = s["frontier"]
    p, ci = fr["point"], fr["ci95"]
    lines = [f"# Frontier agent run ({fr['model']}, {fr['items']} main-test items)", "",
             f"Score {p['score']:.3f} [{ci['score'][0]:.3f}, {ci['score'][1]:.3f}]; strict score "
             f"{p['strict score']:.3f}; unsupported-claim rate {p['unsupported rate']:.3f}.",
             f"Ends: {fr['ends']}. Tokens in {fr['tokens_in']:,}, out {fr['tokens_out']:,}; "
             f"cost ${fr['usd']:.2f}; solved {fr['solved']:.0f}; ${fr['usd_per_solved']:.4f} per solved item.", "",
             "| Type | success_recovered | 95% CI |", "|---|---|---|"]
    for k in ("T2", "T2 para", "T3", "T4", "T5", "T5A"):
        lines.append(f"| {k} | {p[k]:.3f} | [{ci[k][0]:.3f}, {ci[k][1]:.3f}] |")
    mk = fr["marks"]["types"]
    lines += ["", "Marks (97.5% bounds): " + "; ".join(
        f"{k} success lower {v['rec_lower']:.2f}{' A' if v['A'] else ''}, unsupported upper {v['unsupported_upper']:.2f}"
        f"{' Y' if v['Y'] else ''}" for k, v in mk.items()) + f". Reliable: {fr['marks']['reliable']}."]
    lines += ["", f"Closed-book: the frontier fails {s['closed_book']['fail']} of {fr['items']} items "
              f"({s['closed_book']['disagree']} items differ between probe files; the latest counts). "
              f"Frontier score on them: {s['frontier_score_closed_book_fail']:.3f}.", "",
              "## X: model score / frontier score (paired ratio, 95% CI)", "",
              "| Model | X, all items | X, closed-book fail |", "|---|---|---|"]
    for m, v in s["x"]["all"].items():
        c = s["x"]["closed-book fail"][m]
        lines.append(f"| {M.short(m)} | {v['point']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | "
                     f"{c['point']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] |")
    lines += ["", "## Search on T2 (seed mean): gold found by any search / first search; first query verbatim; "
              "searches per item", "", "| Model | T2 any | T2 first | T2 verbatim | T2 para any | T2 para first | "
              "T2 para verbatim | T2 para searches |", "|---|---|---|---|---|---|---|---|"]
    for m, v in s["search"].items():
        a, b = v["T2"], v["T2 para"]
        lines.append(f"| {M.short(m) if '/' in m else m} | {a['found_any']:.2f} | {a['found_first']:.2f} | "
                     f"{a['verbatim_first']:.2f} | {b['found_any']:.2f} | {b['found_first']:.2f} | "
                     f"{b['verbatim_first']:.2f} | {b['searches']:.2f} |")
    lines += ["", f"## H4: cost per solved item (frontier ${fr['usd_per_solved']:.4f})", "",
              "| Model | Knee? | 10% | 50% | 100% | Break-even |", "|---|---|---|---|---|---|"]
    knees = set(s["knees"]["registered"].values()) | set(s["knees"]["all"].values())
    for m, v in s["h4"].items():
        cells = [f"${v['usd_per_solved'][u]:.4f} {'cheaper' if v['cheaper'][u] else 'dearer'}"
                 for u in ("0.1", "0.5", "1.0")]
        lines.append(f"| {M.short(m)} | {'yes' if m in knees else ''} | " + " | ".join(cells)
                     + f" | {v['break_even_utilization']:.0%} |")
    return "\n".join(lines) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = Path(os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data")))
    d = M.load(pc, draws, models=M.ALL_PARAMS)
    texts = M.support_texts(load_jsonl(pc / "sections" / "sections_v0.jsonl"))
    steps = load_jsonl(pc / "runs" / "frontier" / f"{RUN}.steps.jsonl")
    ends = {r["item_id"]: r for r in load_jsonl(pc / "runs" / "frontier" / f"{RUN}.items.jsonl")}
    if set(ends) != {it["item_id"] for it in d.items}:
        raise SystemExit("frontier run does not cover exactly the frozen test items")
    trajs = defaultdict(list)
    for st in steps:
        trajs[st["item_id"]].append(st)
    records = {it["item_id"]: M.item_record(it, sorted(trajs[it["item_id"]], key=lambda x: x["step"]), texts)
               for it in d.items}
    f = frontier_data(d, records)
    cb, disagree = closed_book_pass([load_jsonl(pc / "runs" / n) for n in CLOSED_BOOK])
    cb_fail = np.array([not cb[it["item_id"]] for it in d.items])
    point_f, ci_f, fs, x, marks = analyse(d, f, cb_fail, draws)
    tin, tout, usd = api_cost(steps)
    f_solved = solved(f.rec[0], d.kind)
    reg, allk = knee_models()
    s = {"draws": draws, "run": RUN,
         "frontier": {"model": "gpt-6.1-sol", "items": len(d.items), "ends": dict(Counter(e["status"] for e in ends.values())),
                      "tokens_in": tin, "tokens_out": tout, "usd": usd, "solved": f_solved,
                      "usd_per_solved": usd / f_solved, "point": point_f, "ci95": ci_f, "marks": marks},
         "closed_book": {"files": CLOSED_BOOK, "fail": int(cb_fail.sum()), "disagree": disagree,
                         "fail_by_type": dict(Counter(str(k) for k in d.kind[cb_fail]))},
         "frontier_score_closed_book_fail": fs["closed-book fail"], "x": x,
         "y_placeholder_frontier_unsupported_rate": point_f["unsupported rate"],
         "knees": {"registered": reg, "all": allk}, "h4": {}}
    s["search"] = {"gpt-6.1-sol": group_search_stats([trajs], d.items)}
    for m in d.models:
        runs = []
        for j in d.jobs_of[m]:
            tr = defaultdict(list)
            for st in load_jsonl(pc / "runs" / "m3" / f"{M.run_id(d.rows[j]['job'])}.steps.jsonl"):
                tr[st["item_id"]].append(st)
            runs.append(tr)
        s["search"][m] = group_search_stats(runs, d.items)
    for m in d.models:
        hours = float(np.mean([d.rows[j]["gpu_hours"]["eval"] for j in d.jobs_of[m]]))
        sv = float(np.mean([solved(d.rec[j], d.kind) for j in d.jobs_of[m]]))
        s["h4"][m] = {"eval_gpu_hours": hours, "solved": sv, **h4_verdicts(hours, sv, usd / f_solved)}
    out = M.ROOT / "results" / "frontier"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
