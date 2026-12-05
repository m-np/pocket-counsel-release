#!/usr/bin/env python3
"""Title 42 transfer analysis X1 to X6 (docs/preregistration-t42-v1.md; exploratory, registered).

Usage (local, no GPU; logs in $PC_DATA/runs/m3 and $PC_DATA/runs/t42):
    python3 -I scripts/t42_analysis.py [--draws N]

Reads results/m3/runs.jsonl (the 51 registered and extension jobs on the main test),
results/t42/runs.jsonl (17 control jobs and 51 Title 42 jobs), the frozen items (main:
eval/test_manifest_v0.json; Title 42: eval/test_manifest_t42_v1.json), and every job's step
logs. Writes results/t42/summary.json and results/t42/report.md.

Definitions as in scripts/m4_analysis.py: score = equal-weight mean of T2, T3, T4, T5
success_recovered (T5 = A and B pooled; T2 without the paraphrased subset), cluster bootstrap
(2,000 draws, seed 0), T5 A items their own clusters. Title 42 cluster = chapter (a
cross-chapter T3 item is in the chapter of its first required section; gen_t42 sets unit_id
so). Majority of labs = at least 3 of 5.

- X1: per model, R = Title 42 score / main score (registered runs). Per draw, one draw of
  seed numbers per model is used for both sides (paired by seed); the main and Title 42 units
  are drawn independently. Transfer holds if the lower 95% bound of R is >= 0.90.
- X1c: per model, seed 0, control score / registered seed 0 score on the main test, the same
  unit draw for both (paired items). If the 95% interval excludes 1, X1 is read with the shift.
- X2: Spearman rank correlation of the 17 seed-mean scores, main vs Title 42, with a bootstrap
  95% interval; per family, whether the Title 42 point score rises with size.
- X3: tau-rule knee per family on Title 42 (Falcon-H1 against 7B and against 3B), beside the
  main-test knee from the same draws. Knee holds if it is the same model (against the
  largest size). Supported in a majority of labs.
- X4: E1 (a) and (b) of the extension on the Title 42 seed-mean scores.
- X5: per type success per model; T4 lowest type of a family if the family mean of T4 is
  below its means of T2, T3, and T5, on Title 42 and on the main test; held-out templates.
- X6: share of T2 to T4 items where a gold section is among the hits of any search, and where
  the first search's hits hold a Title 42 section (also: its top hit is one). Seed mean.
- Floors (results/t42/floor_b) and over-abstention (T2 to T4) beside the models; the
  gpt-6.1-sol ceiling once run.
- Post hoc, not registered (docs/decisions.md 2026-11-21): T2 and T3 success by where the
  answer phrase sits in the gold section (page 1 of read_section, a later page, not found).
"""
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_analysis as E  # noqa: E402
import m4_analysis as M  # noqa: E402
from agent import PAGE_CHARS  # noqa: E402
from m3_runner import canon, sha  # noqa: E402
from retriever import chunk_text  # noqa: E402
from scoring import support_texts  # noqa: E402

T42_MANIFEST = M.ROOT / "eval" / "test_manifest_t42_v1.json"
T42_ITEMS = "t42/items/test_t42_v1.jsonl"
T42_SECTIONS = "t42/sections_all_t42.jsonl"
RESULTS = M.ROOT / "results" / "t42"
FALCON_3B = E.REGISTERED_TOP_FALCON
TYPES = ["T2", "T3", "T4", "T5"]


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def unit_names(d):
    return sorted({M.cluster(it) for it in d.items + d.t1_items})


def weights(d, counts):
    """Item and T1 weights of Data d from {unit name: count}."""
    names = unit_names(d)
    per_unit = np.array([counts.get(u, 0) for u in names], dtype=float)
    return per_unit[d.unit], per_unit[d.unit_t1] if len(d.t1_items) else np.zeros(0)


def draw_counts(rng, names):
    c = rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
    return dict(zip(names, c))


def measures(d, jobs, w, w1):
    with np.errstate(all="ignore"):
        return M.measures(d, jobs, w, w1)


def jobs_by_seed(d, m):
    return {d.rows[j]["seed"]: j for j in d.jobs_of[m]}


def load_runs(pc, rows, items, texts, logname):
    """Data for jobs whose logs are $PC_DATA/runs/<logname(row)>.steps.jsonl (no T1)."""
    per_job = []
    for r in rows:
        trajs = defaultdict(list)
        for s in load_jsonl(Path(pc) / "runs" / f"{logname(r)}.steps.jsonl"):
            trajs[s["item_id"]].append(s)
        missing = {it["item_id"] for it in items} - set(trajs)
        if missing:
            raise ValueError(f"{logname(r)}: no steps for {len(missing)} items")
        per_job.append({it["item_id"]: M.item_record(it, sorted(trajs[it["item_id"]], key=lambda s: s["step"]), texts)
                        for it in items})
    return M.Data(rows, items, [], per_job, [{} for _ in rows])


def t42_items(pc):
    manifest = json.load(open(T42_MANIFEST))
    items = load_jsonl(Path(pc) / T42_ITEMS)
    for it in items:
        if it["item_id"] not in manifest["items"] or \
                sha(canon(it)) != manifest["items"][it["item_id"]]["sha256"]:
            raise ValueError(f"{it['item_id']}: does not match the frozen Title 42 manifest")
    if len(items) != len(manifest["items"]):
        raise ValueError(f"Title 42 items: {len(items)} of {len(manifest['items'])}")
    return sorted(items, key=lambda it: it["item_id"])


def load_all(pc, draws):
    main = M.load(pc, draws, models=M.ALL_PARAMS)
    texts42 = support_texts(load_jsonl(Path(pc) / T42_SECTIONS))
    rows = load_jsonl(RESULTS / "runs.jsonl")
    t42_rows = [r for r in rows if r["phase"] == "t42"]
    ctl_rows = [r for r in rows if r["phase"] == "control"]
    t42 = load_runs(pc, t42_rows, t42_items(pc), texts42, lambda r: f"t42/t42-{r['job']}-test")
    ctl = load_runs(pc, ctl_rows, main.items, texts42, lambda r: f"t42/control-{r['job']}-test")
    return main, t42, ctl


def spearman(a, b):
    def ranks(x):
        x = np.asarray(x, dtype=float)
        order = x.argsort()
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):          # ties: average rank
            r[x == v] = r[x == v].mean()
        return r
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rises(values):
    return all(b > a for a, b in zip(values, values[1:]))


def bootstrap(main, t42, ctl, draws, seed=0):
    """Per draw: main units, Title 42 units (independent), one seed draw per model for both."""
    rng = np.random.default_rng(seed)
    main_names, t42_names = unit_names(main), unit_names(t42)
    out = {"main": {m: defaultdict(list) for m in main.models}, "t42": {m: defaultdict(list) for m in t42.models},
           "ratio": defaultdict(list), "control_ratio": defaultdict(list), "spearman": []}
    for _ in range(draws):
        cm, ct = draw_counts(rng, main_names), draw_counts(rng, t42_names)
        wm, wm1 = weights(main, cm)
        wt, wt1 = weights(t42, ct)
        wc, wc1 = weights(ctl, cm)
        sm, st = [], []
        for m in main.models:
            seeds_main, seeds_t42 = jobs_by_seed(main, m), jobs_by_seed(t42, m)
            seeds = sorted(seeds_main)
            pick = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
            a = measures(main, [seeds_main[s] for s in pick], wm, wm1)
            b = measures(t42, [seeds_t42[s] for s in pick], wt, wt1)
            for k, v in a.items():
                out["main"][m][k].append(v)
            for k, v in b.items():
                out["t42"][m][k].append(v)
            out["ratio"][m].append(b["score"] / a["score"])
            sm.append(a["score"])
            st.append(b["score"])
            c = measures(ctl, [jobs_by_seed(ctl, m)[0]], wc, wc1)["score"]
            r0 = measures(main, [seeds_main[0]], wm, wm1)["score"]
            out["control_ratio"][m].append(c / r0)
        out["spearman"].append(spearman(sm, st))
    arr = lambda d: {k: np.array(v) for k, v in d.items()}  # noqa: E731
    return {"main": {m: arr(v) for m, v in out["main"].items()}, "t42": {m: arr(v) for m, v in out["t42"].items()},
            "ratio": arr(out["ratio"]), "control_ratio": arr(out["control_ratio"]),
            "spearman": np.array(out["spearman"])}


def retrieval_stats(steps_by_item, items):
    n = found = t42_any = t42_top = 0
    for it in items:
        if it["type"] not in ("T2", "T3", "T4"):
            continue
        n += 1
        gold = set(it["gold"]["required"])
        searches = [s["tool_result"] for s in sorted(steps_by_item.get(it["item_id"], []), key=lambda s: s["step"])
                    if (s.get("parsed_call") or {}).get("name") == "search" and isinstance(s.get("tool_result"), dict)]
        hits = [[h["section_id"] for h in r.get("hits", [])] for r in searches]
        found += any(gold & set(h) for h in hits)
        if hits and hits[0]:
            t42_any += any(h.startswith("42 USC") for h in hits[0])
            t42_top += hits[0][0].startswith("42 USC")
    return {"n": n, "gold_found": found / n, "first_search_t42_any": t42_any / n, "first_search_t42_top": t42_top / n}


def norm(s):
    return " ".join(s.replace(",", "").lower().split())


def answer_page(item, sections):
    """'page 1', 'later page', or 'not found': where the gold answer phrase is in the required
    sections (the latest first-occurrence page over the sections)."""
    src = [norm(x) for x in item.get("source_text", "").split("|") if x.strip()]
    pages = []
    for sid in item["gold"]["required"]:
        chunks = [norm(p) for p in (chunk_text(sections[sid], PAGE_CHARS) or [""])]
        hit = [i for i, p in enumerate(chunks) if any(x in p for x in src)]
        if not hit:
            return "not found"
        pages.append(hit[0])
    return "page 1" if max(pages) == 0 else "later page"


def paging(d, sections):
    """Post hoc: per model and type (T2, T3), success by answer page, seed mean."""
    where = [answer_page(it, sections) if it["type"] in ("T2", "T3") and it["gold"]["action"] == "answer" else None
             for it in d.items]
    out = {}
    for m in d.models:
        jobs = d.jobs_of[m]
        out[m] = {}
        for t in ("T2", "T3"):
            out[m][t] = {}
            for g in ("page 1", "later page", "not found"):
                mask = np.array([w == g and k == t for w, k in zip(where, d.kind)])
                if mask.any():
                    out[m][t][g] = {"n": int(mask.sum()), "success": float(d.rec[jobs][:, mask].mean())}
    counts = {t: {g: sum(w == g and k == t for w, k in zip(where, d.kind)) for g in ("page 1", "later page", "not found")}
              for t in ("T2", "T3")}
    return out, counts


def long_share(items, sections):
    out = {}
    for t in ("T2", "T3", "T4"):
        ks = [it for it in items if it["type"] == t and it["gold"]["action"] == "answer"]
        out[t] = sum(any(len(sections[s]) > PAGE_CHARS for s in it["gold"]["required"]) for it in ks) / len(ks)
    return out


def ceiling(path):
    """The gpt-6.1-sol ceiling run (frontier_probe.py ceiling --corpus t42), or None if not run.
    Score as for the models: equal-weight T2, T3, T4, T5 (A and B pooled)."""
    if not Path(path).exists():
        return None
    rows = {r["item_id"]: r for r in load_jsonl(path)}          # a rerun line replaces an earlier one
    by = defaultdict(list)
    for r in rows.values():
        by[r["group"]].append(bool(r["pass"]))
    types = {t: float(np.mean(by[t])) for t in ("T2", "T3", "T4") if by[t]}
    t5 = by["T5A"] + by["T5B"]
    if t5:
        types["T5"] = float(np.mean(t5))
    out = {"n": len(rows), "groups": {g: {"n": len(v), "pass": float(np.mean(v))} for g, v in sorted(by.items())},
           "types": types, "models": sorted({r["model"] for r in rows.values()}),
           "usd": sum(r["tokens"]["prompt"] * 2.0 + r["tokens"]["completion"] * 10.0 for r in rows.values()) / 1e6}
    out["score"] = float(np.mean([types[t] for t in TYPES])) if all(t in types for t in TYPES) else None
    return out


def family_of(models):
    fams = defaultdict(list)
    for m in models:
        fams[M.FAMILY[m]].append(m)
    return fams


def knees(models_by_fam, boot):
    out = {}
    for fam, ms in models_by_fam.items():
        tops = {"largest": ms}
        if fam == "Falcon-H1" and FALCON_3B in ms and ms[-1] != FALCON_3B:
            tops["vs 3B"] = ms[:ms.index(FALCON_3B) + 1]
        out[fam] = {}
        for top, sub in tops.items():
            k, ratios = M.knee(sub, boot, "score")
            out[fam][top] = {"knee": k, "ratio_ci95": ratios}
    return out


def curve(point, fams):
    per = {}
    for fam, ms in fams.items():
        xs, ys = [math.log(M.ALL_PARAMS[m]) for m in ms], [point[m]["score"] for m in ms]
        err = {f: M.loso(xs, ys, f) for f in ("log-linear", "saturating")}
        per[fam] = {"loso_mse": err, "saturating_better": bool(err["saturating"] < err["log-linear"])}
    pts = [(M.FAMILY[m], math.log(M.ALL_PARAMS[m]), point[m]["score"]) for ms in fams.values() for m in ms]
    shared = {f: E.shared_loso(pts, f) for f in ("log-linear", "saturating")}
    n_sat = sum(v["saturating_better"] for v in per.values())
    return {"per_family": per, "shared_loso_mse": shared, "families_saturating_better": n_sat,
            "supported": bool(shared["saturating"] < shared["log-linear"] and n_sat >= E.MAJORITY)}


def t4_lowest(point, fams):
    out = {}
    for fam, ms in fams.items():
        mean = {t: float(np.mean([point[m][t] for m in ms])) for t in TYPES}
        out[fam] = {"means": mean, "t4_lowest": all(mean["T4"] < mean[t] for t in TYPES if t != "T4")}
    return out


def analyse(main, t42, ctl, draws, pc):
    if set(main.models) != set(t42.models) or set(ctl.models) != set(main.models):
        raise ValueError("main, Title 42, and control runs must cover the same models")
    ones = lambda d: (np.ones(len(d.items)), np.ones(len(d.t1_items)))  # noqa: E731
    pm = {m: measures(main, main.jobs_of[m], *ones(main)) for m in main.models}
    pt = {m: measures(t42, t42.jobs_of[m], *ones(t42)) for m in t42.models}
    pc0 = {m: measures(ctl, ctl.jobs_of[m], *ones(ctl)) for m in ctl.models}
    pr0 = {m: measures(main, [jobs_by_seed(main, m)[0]], *ones(main)) for m in main.models}
    boot = bootstrap(main, t42, ctl, draws)
    fams = family_of(main.models)
    s = {"draws": draws, "tau": M.TAU, "models": {}, "x1": {}, "x1c": {}, "x2": {}, "x3": {}, "x4": {}, "x5": {},
         "x6": {}, "floors": {}, "post_hoc_paging": {}}
    for m in main.models:
        s["models"][m] = {"family": M.FAMILY[m], "lab": E.LAB[M.FAMILY[m]], "params": M.ALL_PARAMS[m],
                          "seeds": len(t42.jobs_of[m]), "main": pm[m], "t42": pt[m],
                          "t42_ci95": {k: M.interval(v, 0.95) for k, v in boot["t42"][m].items()}}
    # X1, X1c
    for m in main.models:
        lo, hi = M.interval(boot["ratio"][m], 0.95)
        s["x1"][m] = {"ratio": pt[m]["score"] / pm[m]["score"], "ci95": [lo, hi], "transfer": bool(lo >= M.TAU)}
        clo, chi = M.interval(boot["control_ratio"][m], 0.95)
        s["x1c"][m] = {"registered_s0": pr0[m]["score"], "control_s0": pc0[m]["score"],
                       "ratio": pc0[m]["score"] / pr0[m]["score"], "ci95": [clo, chi],
                       "shift": bool(clo > 1 or chi < 1)}
    s["x1_per_family"] = {f: sum(s["x1"][m]["transfer"] for m in ms) for f, ms in fams.items()}
    # X2
    ms = main.models
    s["x2"] = {"spearman": spearman([pm[m]["score"] for m in ms], [pt[m]["score"] for m in ms]),
               "ci95": M.interval(boot["spearman"], 0.95),
               "rises_with_size": {f: rises([pt[m]["score"] for m in fm]) for f, fm in fams.items()}}
    # X3
    k42, kmain = knees(fams, boot["t42"]), knees(fams, boot["main"])
    holds = {f: k42[f]["largest"]["knee"] == kmain[f]["largest"]["knee"] for f in fams}
    at_top = [f for f in fams if holds[f] and k42[f]["largest"]["knee"] == fams[f][-1]]
    s["x3"] = {"t42": k42, "main": kmain, "holds": holds, "families_hold": sum(holds.values()),
               "holds_only_at_top_size": at_top, "supported": sum(holds.values()) >= E.MAJORITY}
    # X4, X5
    s["x4"] = curve(pt, fams)
    low42, lowm = t4_lowest(pt, fams), t4_lowest(pm, fams)
    s["x5"] = {"t4_lowest_t42": low42, "t4_lowest_main": lowm,
               "families_t4_lowest_t42": sum(v["t4_lowest"] for v in low42.values()),
               "t4_lowest_majority_t42": sum(v["t4_lowest"] for v in low42.values()) >= E.MAJORITY,
               "held_out": {m: M.held_out_rows(t42, m) for m in ms}}
    # X6
    for m in ms:
        stats = []
        for j in t42.jobs_of[m]:
            by = defaultdict(list)
            for st in load_jsonl(Path(pc) / "runs" / "t42" / f"t42-{t42.rows[j]['job']}-test.steps.jsonl"):
                by[st["item_id"]].append(st)
            stats.append(retrieval_stats(by, t42.items))
        s["x6"][m] = {k: float(np.mean([x[k] for x in stats])) for k in stats[0]}
    # ceiling
    s["ceiling"] = ceiling(Path(pc) / "runs" / "t42" / "ceiling" / "ceiling-gpt-6.1-sol.jsonl")
    # floors
    for p in sorted((RESULTS / "floor_b").glob("*.txt")):
        s["floors"][p.stem] = p.read_text(encoding="utf-8")
    # post hoc paging
    sec42 = {r["section_id"]: r["text"] for r in load_jsonl(Path(pc) / T42_SECTIONS)}
    secm = {r["section_id"]: r["text"] for r in load_jsonl(Path(pc) / "sections" / "sections_v0.jsonl")}
    p42, c42 = paging(t42, sec42)
    s["post_hoc_paging"] = {"t42": p42, "t42_counts": c42, "long_share_t42": long_share(t42.items, sec42),
                            "long_share_main": long_share(main.items, secm)}
    return s


def report(s):
    sh = M.short
    f2 = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
    ms = list(s["models"])
    L = ["# Title 42 transfer analysis X1 to X6 (generated by scripts/t42_analysis.py; exploratory)", "",
         f"Bootstrap: {s['draws']} draws; main and Title 42 units drawn independently; seeds paired by seed number. "
         "Score = equal-weight mean of T2, T3, T4, T5 success_recovered.", "",
         "## X1, transfer (R = Title 42 score / main score; holds if the lower 95% bound >= 0.90)", "",
         "| Lab | Model | Main score | Title 42 score [95%] | R [95%] | Transfer |", "|---|---|---|---|---|---|"]
    for m in ms:
        v, x = s["models"][m], s["x1"][m]
        L.append(f"| {v['lab']} | {sh(m)} | {v['main']['score']:.3f} | {v['t42']['score']:.3f} "
                 f"{ci(v['t42_ci95']['score'])} | {x['ratio']:.2f} {ci(x['ci95'])} | {x['transfer']} |")
    L += ["", "Models that transfer, per family: " +
          ", ".join(f"{f} {n}" for f, n in s["x1_per_family"].items()), "",
          "## X1c, control (main test, four-title corpus and prompt, seed 0 vs registered seed 0)", "",
          "| Model | Registered s0 | Control s0 | Ratio [95%] | Interval excludes 1 |", "|---|---|---|---|---|"]
    for m in ms:
        x = s["x1c"][m]
        L.append(f"| {sh(m)} | {x['registered_s0']:.3f} | {x['control_s0']:.3f} | {x['ratio']:.3f} {ci(x['ci95'])} "
                 f"| {x['shift']} |")
    x2 = s["x2"]
    L += ["", "## X2, size order", "",
          f"Spearman rank correlation, main vs Title 42 (17 models): {x2['spearman']:.3f} {ci(x2['ci95'])}.", "",
          "Title 42 score rises with size: " + ", ".join(f"{f} {v}" for f, v in x2["rises_with_size"].items()), "",
          "## X3, knee (tau rule on the score; paired ratio to the family's top size)", "",
          "| Family | Top | Main knee | Title 42 knee | Title 42 paired-ratio 95% intervals |", "|---|---|---|---|---|"]
    for f, tops in s["x3"]["t42"].items():
        for top, v in tops.items():
            km = s["x3"]["main"][f][top]["knee"]
            L.append(f"| {f} | {top} | {sh(km) if km else 'none'} | {sh(v['knee']) if v['knee'] else 'none'} | " +
                     "; ".join(f"{sh(m)} {ci(c)}" for m, c in v["ratio_ci95"].items()) + " |")
    L += ["", f"Knee holds in {s['x3']['families_hold']} of 5 families "
          f"({', '.join(f for f, h in s['x3']['holds'].items() if h) or 'none'}). X3 supported: {s['x3']['supported']}. "
          f"Of these, the knee is the family's largest size on both tests (no size below it passes) for: "
          f"{', '.join(s['x3']['holds_only_at_top_size']) or 'none'}.",
          "", "## X4, curve shape on Title 42 (leave-one-size-out squared error)", "",
          "| Family | Log-linear | Saturating | Saturating better |", "|---|---|---|---|"]
    for f, v in s["x4"]["per_family"].items():
        L.append(f"| {f} | {v['loso_mse']['log-linear']:.5f} | {v['loso_mse']['saturating']:.5f} | "
                 f"{v['saturating_better']} |")
    sl = s["x4"]["shared_loso_mse"]
    L += [f"| Shared fit (b) | {sl['log-linear']:.5f} | {sl['saturating']:.5f} | {sl['saturating'] < sl['log-linear']} |",
          "", f"Families with saturating better: {s['x4']['families_saturating_better']} of 5. "
          f"X4 (E1 rule) supported: {s['x4']['supported']}", "",
          "## X5, types (Title 42, seed mean; main test in brackets)", "",
          "| Model | T2 | T3 | T4 | T5 | Over-abstention T2-T4 | Citation support |", "|---|---|---|---|---|---|---|"]
    for m in ms:
        a, b = s["models"][m]["t42"], s["models"][m]["main"]
        L.append(f"| {sh(m)} | " + " | ".join(f"{a[t]:.2f} ({b[t]:.2f})" for t in TYPES) +
                 f" | {a['over-abstention']:.2f} ({b['over-abstention']:.2f}) | {a['citation support']:.2f} |")
    L += ["", "T4 the lowest type (family mean): Title 42 " +
          ", ".join(f"{f} {v['t4_lowest']}" for f, v in s["x5"]["t4_lowest_t42"].items()) +
          f"; majority: {s['x5']['t4_lowest_majority_t42']}. Main test " +
          ", ".join(f"{f} {v['t4_lowest']}" for f, v in s["x5"]["t4_lowest_main"].items()) + ".", "",
          "Held-out templates on Title 42 (in-template / held-out; * = held-out more than 0.10 lower):", "",
          "| Model | T2 | T3 | T4 | T5 |", "|---|---|---|---|---|"]
    for m in ms:
        h = s["x5"]["held_out"][m]
        cells = []
        for t in TYPES:
            v = h.get(t)
            cells.append("n/a" if not v else f"{f2(v['in'])} / {f2(v['held_out'])}{' *' if v.get('flag') else ''}")
        L.append(f"| {sh(m)} | " + " | ".join(cells) + " |")
    L += ["", "## X6, retrieval (T2 to T4 items, seed mean)", "",
          "| Model | Gold section in any search | First search holds a Title 42 section | Its top hit is Title 42 |",
          "|---|---|---|---|"]
    for m in ms:
        v = s["x6"][m]
        L.append(f"| {sh(m)} | {v['gold_found']:.2f} | {v['first_search_t42_any']:.2f} | {v['first_search_t42_top']:.2f} |")
    L += ["", "## Floors (base models, no retrieval) and ceiling", ""]
    for k, v in s["floors"].items():
        L += [f"Floor (b), {k}:", "", "```", v.strip(), "```", ""]
    c = s.get("ceiling")
    if c:
        L += [f"Ceiling (gpt-6.1-sol, gold sections given, four-title prompt; {c['n']} items, "
              f"${c['usd']:.2f}): score {f2(c['score'])}; " +
              ", ".join(f"{g} {v['pass']:.2f} (n {v['n']})" for g, v in c["groups"].items()) + ".", ""]
    else:
        L += ["Ceiling (gpt-6.1-sol with the gold sections): not run yet.", ""]
    L += [
          "## Post hoc, not registered: answer page (docs/decisions.md, 2026-11-21)", "",
          f"read_section pages are {PAGE_CHARS} characters. Items needing a section longer than one page: Title 42 " +
          ", ".join(f"{t} {v:.0%}" for t, v in s["post_hoc_paging"]["long_share_t42"].items()) + "; main test " +
          ", ".join(f"{t} {v:.0%}" for t, v in s["post_hoc_paging"]["long_share_main"].items()) + ".", "",
          "Title 42 items by where the answer phrase is: " +
          "; ".join(f"{t} " + ", ".join(f"{g} {n}" for g, n in c.items()) for t, c in
                    s["post_hoc_paging"]["t42_counts"].items()) + ".", "",
          "| Model | T2 page 1 | T2 later page | T3 page 1 | T3 later page |", "|---|---|---|---|---|"]
    for m in ms:
        p = s["post_hoc_paging"]["t42"][m]
        g = lambda t, k: f2(p[t].get(k, {}).get("success"))  # noqa: E731
        L.append(f"| {sh(m)} | {g('T2', 'page 1')} | {g('T2', 'later page')} | {g('T3', 'page 1')} | "
                 f"{g('T3', 'later page')} |")
    return "\n".join(L) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data"))
    main_d, t42, ctl = load_all(pc, draws)
    s = analyse(main_d, t42, ctl, draws, pc)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n", encoding="utf-8")
    (RESULTS / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
