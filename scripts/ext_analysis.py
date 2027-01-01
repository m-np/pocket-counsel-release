#!/usr/bin/env python3
"""Extension analysis E1 to E4 (docs/preregistration-ext-v1.md; exploratory, registered).

Usage (local, no GPU; M3 logs of all jobs in $PC_DATA/runs/m3):
    python3 -I scripts/ext_analysis.py [--draws N]

All 17 models (registered and extension) from results/m3/runs.jsonl, with the definitions of
scripts/m4_analysis.py (score, measures, bootstrap, intervals, tau rule, curve forms). One
bootstrap draw of units is shared by all 17 models. Writes results/ext/summary.json and
results/ext/report.md. Majority of labs = at least 3 of 5 (one family per lab).

- E1a: per family (all have 3 or more sizes), leave-one-size-out error, saturating vs
  log-linear.
- E1b: shared fit over the five families, y = a_f + b x vs y = 1 - exp(a_f + b x),
  x = ln(params): one intercept per family, one slope. Each point is left out in turn (its
  family keeps at least 2 sizes); squared errors pooled over all points. The saturating form
  is fitted on ln(1 - y), as in m4_analysis.predict.
  E1 supported if saturating has the lower error in (b) and in (a) for a majority of labs.
- E2: tau-rule knee per family and measure, against the family's largest size (and, where the
  largest is not the best, against the best size: "vs best"); Falcon-H1
  also against 3B (the registered top).
- E3: per family, T1 knee at least one size smaller than the knees of T3, T4, and citation
  support (sizes above the largest count as "no knee"). Supported in a majority of labs.
- E4: marks A and Y (97.5% bounds) per type T2 to T5 for the new models of nominal 3B or less.
- Held-out templates and the reported-only metrics: as in m4_analysis, for every model.
- marks (paper, 2026-11-21): marks A and Y as in E4, for all 17 models. E4 is unchanged.
- seed_consistency (paper, 2026-11-21): per model and type T2 to T5, the share of items that
  pass in every seed, in some seeds only, and in none (T2 without the paraphrased subset).
- "provisional" is true while a model has fewer than 3 seeds or is missing.
"""
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_analysis as M  # noqa: E402

LAB = {"MobileLLM-R1": "Meta", "Falcon-H1": "TII", "SmolLM2": "Hugging Face", "Qwen2.5": "Alibaba",
       "Gemma 3": "Google"}
E4_MODELS = ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
             "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
             "Qwen/Qwen2.5-3B-Instruct", "google/gemma-3-270m-it", "google/gemma-3-1b-it"]
KNEE_MEASURES = ("score", "T1", "T2", "T3", "T4", "T5", "citation support")
REGISTERED_TOP_FALCON = "tiiuae/Falcon-H1-3B-Instruct"
MAJORITY = 3


def shared_loso(points, form):
    """Pooled squared leave-one-out error of the shared fit. points: [(family, x, y)]."""
    fams = sorted({f for f, _, _ in points})
    t = (lambda y: math.log(max(1 - y, 1e-9))) if form == "saturating" else (lambda y: y)
    errs = []
    for i, (fi, xi, yi) in enumerate(points):
        train = [p for j, p in enumerate(points) if j != i]
        if sum(f == fi for f, _, _ in train) < 2:
            raise ValueError(f"{fi} keeps fewer than 2 sizes")
        A = np.array([[float(f == g) for g in fams] + [x] for f, x, _ in train])
        coef = np.linalg.lstsq(A, np.array([t(y) for _, _, y in train]), rcond=None)[0]
        v = coef[fams.index(fi)] + coef[-1] * xi
        errs.append(((1 - math.exp(v)) if form == "saturating" else v) - yi)
    return float(np.mean(np.square(errs)))


def order_index(ms, k):
    return ms.index(k) if k in ms else len(ms)


def type_marks(boot, m):
    """Marks A and Y (97.5% bounds) per type T2 to T5 for one model, as in H2 and E4."""
    types = {}
    for t in M.SCORE_TYPES:
        lo = M.interval(boot[m][t], 0.975)[0]
        hi = M.interval(boot[m][f"unsupported {t}"], 0.975)[1]
        types[t] = {"rec_lower": lo, "unsupported_upper": hi, "A": bool(lo >= M.MARK_A), "Y": bool(hi <= M.MARK_Y)}
    return {"types": types, "reliable": all(v["A"] and v["Y"] for v in types.values())}


def seed_consistency(d, m):
    """{type: {all, some, none, n_items, seeds}}: shares of items passed in every seed, some, none."""
    out = {}
    jobs = d.jobs_of[m]
    for t in M.SCORE_TYPES:
        k = d.rec[jobs][:, d.kind == t].sum(axis=0)
        n = len(jobs)
        out[t] = {"all": float(np.mean(k == n)), "some": float(np.mean((k > 0) & (k < n))),
                  "none": float(np.mean(k == 0)), "n_items": int(len(k)), "seeds": n}
    return out


def analyse(d, draws):
    ones, ones1 = np.ones(len(d.items)), np.ones(len(d.t1_items))
    point = {m: M.measures(d, d.jobs_of[m], ones, ones1) for m in d.models}
    boot = M.bootstrap(d, draws)
    fams = defaultdict(list)
    for m in d.models:
        fams[M.FAMILY[m]].append(m)
    expected = set(M.ALL_PARAMS)
    s = {"draws": draws, "tau": M.TAU,
         "provisional": bool(expected - set(d.models)) or any(len(d.jobs_of[m]) < 3 for m in d.models),
         "missing_models": sorted(expected - set(d.models)), "models": {}, "e1": {}, "e2": {}, "e3": {}, "e4": {},
         "held_out": {}}
    for m in d.models:
        s["models"][m] = {"family": M.FAMILY[m], "lab": LAB[M.FAMILY[m]], "params": M.ALL_PARAMS[m],
                          "seeds": len(d.jobs_of[m]), "point": point[m],
                          "ci95": {k: M.interval(v, 0.95) for k, v in boot[m].items()}}
        s["held_out"][m] = M.held_out_rows(d, m)
    # E1
    per = {}
    for fam, ms in fams.items():
        xs, ys = [math.log(M.ALL_PARAMS[m]) for m in ms], [point[m]["score"] for m in ms]
        if len(ms) >= 3:
            err = {f: M.loso(xs, ys, f) for f in ("log-linear", "saturating")}
            per[fam] = {"scores": dict(zip(ms, ys)), "loso_mse": err,
                        "saturating_better": bool(err["saturating"] < err["log-linear"])}
    pts = [(M.FAMILY[m], math.log(M.ALL_PARAMS[m]), point[m]["score"]) for m in d.models]
    shared = {f: shared_loso(pts, f) for f in ("log-linear", "saturating")}
    n_sat = sum(v["saturating_better"] for v in per.values())
    s["e1"] = {"per_family": per, "shared_loso_mse": shared,
               "shared_saturating_better": bool(shared["saturating"] < shared["log-linear"]),
               "families_saturating_better": n_sat,
               "supported": bool(shared["saturating"] < shared["log-linear"] and n_sat >= MAJORITY)}
    # E2, E3
    for fam, ms in fams.items():
        tops = {"largest": ms}
        if fam == "Falcon-H1" and REGISTERED_TOP_FALCON in ms and ms[-1] != REGISTERED_TOP_FALCON:
            tops["vs 3B"] = ms[:ms.index(REGISTERED_TOP_FALCON) + 1]
        best = max(ms, key=lambda m: point[m]["score"])   # reviewer check (2026-12-06): best model as the top
        if best != ms[-1]:
            tops["vs best"] = ms[:ms.index(best) + 1]
        s["e2"][fam] = {}
        for top, sub in tops.items():
            s["e2"][fam][top] = {}
            for measure in KNEE_MEASURES:
                k, ratios = M.knee(sub, boot, measure)
                s["e2"][fam][top][measure] = {"knee": k, "ratio_ci95": ratios}
        kn = s["e2"][fam]["largest"]
        size = lambda x: order_index(ms, kn[x]["knee"])  # noqa: E731
        s["e3"][fam] = {"knees": {x: kn[x]["knee"] for x in ("T1", "T3", "T4", "citation support")},
                        "t1_first": all(size("T1") < size(x) for x in ("T3", "T4", "citation support"))}
    n_first = sum(v["t1_first"] for v in s["e3"].values())
    s["e3"] = {"per_family": s["e3"], "families_t1_first": n_first, "supported": n_first >= MAJORITY}
    # E4
    for m in E4_MODELS:
        if m in boot:
            s["e4"][m] = type_marks(boot, m)
    s["marks"] = {m: type_marks(boot, m) for m in d.models}
    s["seed_consistency"] = {m: seed_consistency(d, m) for m in d.models}
    return s


def report(s):
    sh = M.short
    f2 = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
    lines = ["# Extension analysis E1 to E4 (generated by scripts/ext_analysis.py; exploratory)", ""]
    if s["provisional"]:
        lines += [f"**PROVISIONAL**: missing models {[sh(m) for m in s['missing_models']]}; seeds per model below.", ""]
    lines += ["## Scores per model (seed mean, 95% interval)", "",
              "| Lab | Model | Seeds | Score | Strict | T1 | T2 | T2 para | T3 | T4 | T5 | Citation support |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in s["models"].items():
        p, c = v["point"], v["ci95"]
        lines.append(f"| {v['lab']} | {sh(m)} | {v['seeds']} | {f2(p['score'])} {ci(c['score'])} | "
                     f"{f2(p['strict score'])} | {f2(p['T1'])} | "
                     + " | ".join(f2(p[k]) for k in ("T2", "T2 para", "T3", "T4", "T5"))
                     + f" | {f2(p['citation support'])} |")
    lines += ["", "## Other metrics (reported only; pooled over T2 to T5)", "",
              "| Model | " + " | ".join(M.OTHER) + " |", "|---" * (len(M.OTHER) + 1) + "|"]
    f3 = lambda x: "n/a" if x is None or math.isnan(x) else (f"{x:.0f}" if x >= 10 else f"{x:.3f}")  # noqa: E731
    for m, v in s["models"].items():
        lines.append(f"| {sh(m)} | " + " | ".join(f3(v["point"].get(k, float("nan"))) for k in M.OTHER) + " |")
    e1 = s["e1"]
    lines += ["", "## E1, curve shape (leave-one-size-out squared error)", "",
              "| Family | Log-linear | Saturating | Saturating better |", "|---|---|---|---|"]
    for fam, v in e1["per_family"].items():
        lines.append(f"| {fam} | {v['loso_mse']['log-linear']:.5f} | {v['loso_mse']['saturating']:.5f} | "
                     f"{v['saturating_better']} |")
    lines.append(f"| Shared fit (b) | {e1['shared_loso_mse']['log-linear']:.5f} | "
                 f"{e1['shared_loso_mse']['saturating']:.5f} | {e1['shared_saturating_better']} |")
    lines += ["", f"Families with saturating better: {e1['families_saturating_better']} of {len(e1['per_family'])}. "
              f"E1 supported: {e1['supported']}", "",
              "## E2, knee (tau rule, paired ratio to the top size)", "",
              "| Family | Top | Measure | Knee | Paired-ratio 95% intervals |", "|---|---|---|---|---|"]
    for fam, tops in s["e2"].items():
        for top, ks in tops.items():
            for measure, v in ks.items():
                rs = "; ".join(f"{sh(m)} {ci(r)}" for m, r in v["ratio_ci95"].items())
                lines.append(f"| {fam} | {top} | {measure} | {sh(v['knee']) if v['knee'] else 'none'} | {rs} |")
    e3 = s["e3"]
    lines += ["", "## E3, capability order", "", "| Family | T1 | T3 | T4 | Citation support | T1 first |",
              "|---|---|---|---|---|---|"]
    for fam, v in e3["per_family"].items():
        k = v["knees"]
        lines.append(f"| {fam} | " + " | ".join(sh(k[x]) if k[x] else "none"
                                                for x in ("T1", "T3", "T4", "citation support"))
                     + f" | {v['t1_first']} |")
    lines += ["", f"Families with T1 first: {e3['families_t1_first']} of {len(e3['per_family'])}. "
              f"E3 supported: {e3['supported']}", "",
              "## E4, reliable at 3B or less (new models; marks A and Y, 97.5% bounds)", "",
              "| Model | Type | Recovered lower | A | Unsupported upper | Y |", "|---|---|---|---|---|---|"]
    for m, v in s["e4"].items():
        for t, r in v["types"].items():
            lines.append(f"| {sh(m)} | {t} | {r['rec_lower']:.2f} | {r['A']} | {r['unsupported_upper']:.3f} | {r['Y']} |")
    lines += ["", "Reliable: " + ", ".join(f"{sh(m)} {v['reliable']}" for m, v in s["e4"].items()), "",
              "## Held-out templates (in-template / held-out; * = held-out more than 0.10 lower)", "",
              "| Model | T2 | T2 para | T3 | T4 | T5 |", "|---|---|---|---|---|---|"]
    for m, rows in s["held_out"].items():
        lines.append(f"| {sh(m)} | " + " | ".join(
            f"{f2(r['in'])} / {f2(r['held_out'])}{' *' if r['flag'] else ''}" for r in rows.values()) + " |")
    return "\n".join(lines) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data"))
    s = analyse(M.load(pc, draws, models=M.ALL_PARAMS), draws)
    out = M.ROOT / "results" / "ext"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
