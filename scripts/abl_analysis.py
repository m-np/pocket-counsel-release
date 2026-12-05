#!/usr/bin/env python3
"""Ablation analysis (docs/preregistration-abl-v1.md and -abl-v2.md; all exploratory).

Usage (local, no GPU; M3 logs in $PC_DATA/runs/m3, Title 42 logs in $PC_DATA/runs/t42,
ablation logs in $PC_DATA/runs/abl):
    python3 -I scripts/abl_analysis.py [--draws N]

Reads results/abl/runs.jsonl and analyses every finished job; it can run while the queue is
still going (missing jobs are simply not in the tables). Writes results/abl/summary.json and
results/abl/report.md.

- Group: the jobs of one arm setting and model, over seeds (the job name without "-sN").
  Reference: the registered M3 job of the same model and seed (A2 base and A9 Deep: the
  post-trained Falcon-H1 1.5B / MobileLLM-R1 140M, abl_runner.REFERENCE), on the same items.
- Measures as m4_analysis.measures (score = equal-weight mean of T2 to T5 success_recovered).
- Comparison: paired ratio arm score / reference score and per-type differences arm minus
  reference, 95% cluster bootstrap over split units (2,000 draws, seed 0). One unit draw per
  round is shared by every group; within a group, one draw of seed positions is used for both
  arm and reference (seeds paired). An arm differs if the interval excludes 1 (ratio) or 0
  (difference). No multiple-comparison correction.
- A1: the ratio 2,000 / 8,000 (and 4,000 / 8,000) per model, and for each pair of model sizes
  the difference larger minus smaller with its interval (does the larger model need less data?).
- A3: search success beside the score (as frontier_analysis.search_stats: some search returns
  a required section, the first search does, the first query is the question word for word,
  searches per item), per type with paraphrased T2 apart, arm and reference. Also, on
  paraphrased T2: items where some search returned a required section, and of those, items
  whose final call is abstain with no read_section of any required section ("abstain unread").
- A5 log bound: for every seed 0 M3 run of the 17 models, the share of failed test items with
  at least one step that failed to parse or broke the tool schema (valid is false).
- Title 42 (P1 page size, and the Title 42 eval of P2): score ratio and per-type differences
  against the registered Title 42 run of the same adapter, bootstrap over Title 42 units; T2
  and T3 success by answer page (t42_analysis.answer_page, 4,000-character pages; post hoc);
  later-page T2 and T3 differences are bootstrapped too. Share of read_section calls for page
  2 or later, arm and reference.
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frontier_analysis as F  # noqa: E402
import m4_analysis as M  # noqa: E402
import t42_analysis as X  # noqa: E402
from abl_runner import REFERENCE, run_id, t42_job  # noqa: E402
from scoring import final_call, support_texts  # noqa: E402

RESULTS = M.ROOT / "results" / "abl"
FAST = ["score", "T2", "T2 para", "T3", "T4", "T5", "T5A", "citation support", "T1"]
DIFF_KEYS = ["T2", "T2 para", "T3", "T4", "T5", "T5A", "citation support", "T1"]
PARAMS = {**M.ALL_PARAMS, "facebook/MobileLLM-R1-140M-base": M.ALL_PARAMS["facebook/MobileLLM-R1-140M"],
          "tiiuae/Falcon-H1-1.5B-Base": M.ALL_PARAMS["tiiuae/Falcon-H1-1.5B-Instruct"]}
load_jsonl = F.load_jsonl


def group_of(job):
    return re.sub(r"-s\d+$", "", job)


def ref_model(model):
    return REFERENCE.get(model, model)


def trajectories(path):
    by = defaultdict(list)
    for s in load_jsonl(path):
        by[s["item_id"]].append(s)
    return {k: sorted(v, key=lambda s: s["step"]) for k, v in by.items()}


def ends(steps_path):
    """{item_id: status} from the run's item records (<run>.items.jsonl beside the steps)."""
    p = Path(str(steps_path).replace(".steps.jsonl", ".items.jsonl"))
    return {r["item_id"]: r["status"] for r in load_jsonl(p)}


def records(trajs, items, texts, name, status=None):
    """Item records of one run. An item with no steps must be logged infra_failed (out of memory
    after the retries; registered rule: it counts as failed); it is scored as an empty trajectory."""
    missing = {it["item_id"] for it in items} - set(trajs)
    bad = {i for i in missing if (status or {}).get(i) != "infra_failed"}
    if bad:
        raise ValueError(f"{name}: no steps for {len(bad)} items that are not infra_failed")
    trajs = {**{i: [] for i in missing}, **trajs}
    return {it["item_id"]: M.item_record(it, trajs[it["item_id"]], texts) for it in items}


def stack(base, per_job, per_job_t1):
    """base (a Data) plus extra jobs: arrays over (job, item) with the extra jobs after base's.
    per_job_t1 entries may be None (no T1 run): that row is nan."""
    items, t1_items = base.items, base.t1_items
    c = SimpleNamespace(kind=base.kind, t5a=base.t5a, unit=base.unit, unit_t1=base.unit_t1, n_units=base.n_units,
                        items=items, t1_items=t1_items, n_base=len(base.rows))
    for key in ("rec", "strict", "claims", "unsup"):
        extra = np.array([[r[it["item_id"]][key] for it in items] for r in per_job], dtype=float).reshape(-1, len(items))
        setattr(c, key, np.vstack([getattr(base, key), extra]))
    c.xnum, c.xden = {}, {}
    for name in base.xnum:
        for i, dst in ((0, c.xnum), (1, c.xden)):
            extra = np.array([[r[it["item_id"]]["x"][name][i] for it in items] for r in per_job],
                             dtype=float).reshape(-1, len(items))
            dst[name] = np.vstack([(base.xnum if i == 0 else base.xden)[name], extra])
    if t1_items:
        t1 = np.array([[np.nan] * len(t1_items) if r is None else [r[it["item_id"]] for it in t1_items]
                       for r in per_job_t1], dtype=float).reshape(-1, len(t1_items))
        c.t1 = np.vstack([base.t1, t1])
    else:
        c.t1 = np.zeros((len(base.rows) + len(per_job), 0))
    return c


def fast(d, jobs, w, w1, extra=None):
    """The FAST measures (and extra {name: item mask} success) of jobs; nan where no weight."""
    def mean(values, mask, ww):
        ww = ww * mask
        s = ww.sum()
        return float((values[jobs] * ww).sum(axis=1).mean() / s) if s else float("nan")
    out = {k: mean(d.rec, d.kind == k, w) for k in ("T2", "T2 para", "T3", "T4", "T5")}
    out["T5A"] = mean(d.rec, d.t5a, w)
    out["score"] = sum(out[k] for k in M.SCORE_TYPES) / len(M.SCORE_TYPES)
    ans = w * np.isin(d.kind, M.SCORE_TYPES)
    claims = float((d.claims[jobs] * ans).sum())
    out["citation support"] = 1 - (float((d.unsup[jobs] * ans).sum()) / claims if claims else 0.0)
    out["T1"] = mean(d.t1, np.ones(d.t1.shape[1]), w1) if d.t1.shape[1] else float("nan")
    for name, mask in (extra or {}).items():
        out[name] = mean(d.rec, mask, w)
    return out


def full_measures(d, jobs):
    with np.errstate(all="ignore"):
        return M.measures(d, jobs, np.ones(len(d.items)), np.ones(len(d.t1_items)))


def compare(d, groups, draws, seed=0, extra=None):
    """groups: {name: (arm jobs, reference jobs)}, paired by position (seed).
    Returns {name: {"ratio": array, key: diff array}} over draws."""
    rng = np.random.default_rng(seed)
    out = {g: defaultdict(list) for g in groups}
    keys = DIFF_KEYS + list(extra or {})
    for _ in range(draws):
        counts = rng.multinomial(d.n_units, np.full(d.n_units, 1 / d.n_units))
        w = counts[d.unit].astype(float)
        w1 = counts[d.unit_t1].astype(float) if len(d.unit_t1) else np.zeros(0)
        for g in sorted(groups):
            arm, ref = groups[g]
            pick = rng.integers(0, len(arm), len(arm))
            with np.errstate(all="ignore"):
                a = fast(d, [arm[i] for i in pick], w, w1, extra)
                r = fast(d, [ref[i] for i in pick], w, w1, extra)
                out[g]["ratio"].append(a["score"] / r["score"])
            for k in keys:
                out[g][k].append(a[k] - r[k])
    return {g: {k: np.array(v) for k, v in ms.items()} for g, ms in out.items()}


def verdict(point, draws_, null):
    lo, hi = M.interval(draws_, 0.95)
    return {"point": point, "ci95": [lo, hi], "differs": bool(lo > null or hi < null)}


def summarize_groups(d, groups, boot, extra=None):
    out = {}
    for g, (arm, ref) in sorted(groups.items()):
        pa, pr = full_measures(d, arm), full_measures(d, ref)
        for name, mask in (extra or {}).items():
            with np.errstate(all="ignore"):
                pa[name] = fast(d, arm, np.ones(len(d.items)), np.ones(len(d.t1_items)), {name: mask})[name]
                pr[name] = fast(d, ref, np.ones(len(d.items)), np.ones(len(d.t1_items)), {name: mask})[name]
        out[g] = {"point": pa, "reference": pr,
                  "ratio": verdict(pa["score"] / pr["score"], boot[g]["ratio"], 1.0),
                  "diff": {k: verdict(pa[k] - pr[k], boot[g][k], 0.0) for k in DIFF_KEYS + list(extra or {})}}
    return out


# ---- descriptive statistics from the logs ----

def abstain_unread(trajs, items):
    """Paraphrased-T2-style counts: items where some search returned a required section, and of
    those, items that end in abstain with no read_section of any required section."""
    n = seen = unread = 0
    for it in items:
        steps = trajs.get(it["item_id"], [])
        gold = set(it["gold"]["required"])
        n += 1
        hit = any(isinstance(s.get("tool_result"), dict) and (s.get("parsed_call") or {}).get("name") == "search"
                  and gold & {h["section_id"] for h in s["tool_result"].get("hits", [])} for s in steps)
        if not hit:
            continue
        seen += 1
        read = any((s.get("parsed_call") or {}).get("name") == "read_section"
                   and (s["parsed_call"].get("arguments") or {}).get("section_id") in gold for s in steps)
        call = final_call(steps)
        unread += bool(call is not None and call["name"] == "abstain" and not read)
    return {"n": n, "gold_seen": seen, "abstain_unread": unread}


def multi_hop_reads(trajs, items):
    """T3 read pattern (post hoc, found in A3 gold): items whose read_section calls cover every
    required section, and items with two or more reads that all open the same one section."""
    n = all_read = reread = 0
    for it in items:
        gold = set(it["gold"]["required"])
        reads = [(s["parsed_call"].get("arguments") or {}).get("section_id")
                 for s in trajs.get(it["item_id"], []) if (s.get("parsed_call") or {}).get("name") == "read_section"]
        n += 1
        all_read += gold <= set(reads)
        reread += len(reads) >= 2 and len(set(reads)) == 1
    return {"n": n, "all_read": all_read, "one_section_reread": reread}


def later_page_reads(trajs):
    """(read_section calls for page 2 or later, all read_section calls)."""
    later = total = 0
    for steps in trajs.values():
        for s in steps:
            c = s.get("parsed_call") or {}
            if c.get("name") == "read_section":
                total += 1
                later += int((c.get("arguments") or {}).get("page", 1) or 1) >= 2
    return later, total


def invalid_bound(d, jobs_by_model):
    """A5 log bound: per model (one job each), failed items and those with an invalid step."""
    out = {}
    for m, j in jobs_by_model.items():
        failed = d.rec[j] == 0
        bad = d.xnum["invalid-call rate"][j] > 0
        n = int(failed.sum())
        out[m] = {"failed": n, "with_invalid": int((failed & bad).sum()),
                  "share": float((failed & bad).sum() / n) if n else 0.0}
    return out


def seed_stats(fn, trajs_list):
    rows = [fn(t) for t in trajs_list]
    return {"per_seed": rows, "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}} if rows else {}


# ---- loading ----

def main_jobs(rows):
    return [r for r in rows if r["kind"] in ("eval", "train") and r.get("settings", {}).get("corpus", "v0") == "v0"]


def t42_jobs(rows):
    """[(row, log name)] for Title 42 runs: P1 (corpus t42) and the Title 42 eval of P2 jobs."""
    out = [(r, f"abl/{run_id(r['job'])}") for r in rows if r.get("settings", {}).get("corpus") == "t42"]
    out += [(r, f"abl/{run_id(t42_job(r['job']))}") for r in rows if r["kind"] == "train" and "t42" in r]
    return out


def ref_index(d):
    return {(r["model_id"], r["seed"]): j for j, r in enumerate(d.rows)}


def make_groups(rows, idx, offset, ref_idx):
    groups = defaultdict(lambda: ([], []))
    for k, r in enumerate(rows):
        key = (ref_model(r["model_id"]), r["seed"])
        if key not in ref_idx:
            raise ValueError(f"{r['job']}: no reference run {key}")
        a, b = groups[group_of(r["job"]) if idx is None else idx(r)]
        a.append(offset + k)
        b.append(ref_idx[key])
    return dict(groups)


def load_main(pc):
    pc = Path(pc)
    base = M.load(pc, 0, models=M.ALL_PARAMS)
    texts = support_texts(load_jsonl(pc / "sections" / "sections_v0.jsonl"))
    rows = main_jobs(load_jsonl(RESULTS / "runs.jsonl"))
    per_job, per_t1, trajs = [], [], {}
    for r in rows:
        path = pc / "runs" / "abl" / f"{run_id(r['job'])}.steps.jsonl"
        tr = trajectories(path)
        trajs[r["job"]] = tr
        per_job.append(records(tr, base.items, texts, r["job"], ends(path)))
        t1 = pc / "runs" / "abl" / f"{run_id(r['job'])}.t1.jsonl"
        per_t1.append({t["item_id"]: int(t["ok"]) for t in load_jsonl(t1)} if r["kind"] == "train" else None)
    return base, rows, stack(base, per_job, per_t1), trajs


def load_t42(pc, rows):
    pc = Path(pc)
    items = X.t42_items(pc)
    texts = support_texts(load_jsonl(pc / X.T42_SECTIONS))
    jobs = t42_jobs(rows)
    if not jobs:
        return None, [], None, {}, {}
    need = {(ref_model(r["model_id"]), r["seed"]) for r, _ in jobs}
    reg = [r for r in load_jsonl(M.ROOT / "results" / "t42" / "runs.jsonl")
           if r["phase"] == "t42" and (r["model_id"], r["seed"]) in need]
    base = X.load_runs(pc, reg, items, texts, lambda r: f"t42/t42-{r['job']}-test")
    per_job, trajs = [], {}
    for r, log in jobs:
        path = pc / "runs" / f"{log}.steps.jsonl"
        tr = trajectories(path)
        trajs[r["job"]] = tr
        per_job.append(records(tr, items, texts, r["job"], ends(path)))
    d = stack(base, per_job, [None] * len(per_job))
    ref_trajs = {j: trajectories(pc / "runs" / "t42" / f"t42-{r['job']}-test.steps.jsonl") for j, r in enumerate(reg)}
    return base, [r for r, _ in jobs], d, trajs, ref_trajs


# ---- analysis ----

def a1_pairs(groups_summary, boot, rows):
    """Per subset: ratio draws per model, and larger minus smaller for each pair of sizes."""
    model_of = {group_of(r["job"]): r["model_id"] for r in rows}
    out = {}
    for n in ("2000", "4000"):
        gs = sorted([g for g in groups_summary if g.startswith("A1-") and g.endswith(f"-n{n}")],
                    key=lambda g: PARAMS[model_of[g]])
        pairs = {}
        for i, small in enumerate(gs):
            for large in gs[i + 1:]:
                diff = boot[large]["ratio"] - boot[small]["ratio"]
                p = groups_summary[large]["ratio"]["point"] - groups_summary[small]["ratio"]["point"]
                pairs[f"{model_of[large]} - {model_of[small]}"] = verdict(p, diff, 0.0)
        out[n] = {"ratio": {model_of[g]: groups_summary[g]["ratio"] for g in gs}, "larger_minus_smaller": pairs}
    return out


def a3_search(base, rows, trajs, pc):
    """Search stats and abstain-unread counts per A3 group, arm and reference (same seeds)."""
    kinds = {k: [it for it in base.items if M.kind(it) == k] for k in ("T2", "T2 para", "T3", "T4")}
    out = {}
    by_group = defaultdict(list)
    for r in rows:
        if r["arm"].startswith("A3"):
            by_group[group_of(r["job"])].append(r)
    ref_rows = {(r["model_id"], r["seed"]): r for r in base.rows}
    cache = {}
    for g, rs in sorted(by_group.items()):
        arm_t = [trajs[r["job"]] for r in rs]
        ref_t = []
        for r in rs:
            rr = ref_rows[(ref_model(r["model_id"]), r["seed"])]
            if rr["job"] not in cache:
                cache[rr["job"]] = trajectories(Path(pc) / "runs" / "m3" / f"{M.run_id(rr['job'])}.steps.jsonl")
            ref_t.append(cache[rr["job"]])
        out[g] = {"seeds": [r["seed"] for r in rs]}
        for side, ts in (("arm", arm_t), ("reference", ref_t)):
            out[g][side] = {k: seed_stats(lambda t, its=its: F.search_stats(t, its), ts)["mean"] for k, its in kinds.items()}
            out[g][side]["T2 para abstain unread"] = seed_stats(lambda t: abstain_unread(t, kinds["T2 para"]), ts)
            out[g][side]["T3 reads"] = seed_stats(lambda t: multi_hop_reads(t, kinds["T3"]), ts)
    return out


def analyse_main(base, rows, d, trajs, draws, pc):
    offset = d.n_base
    groups = make_groups(rows, None, offset, ref_index(base))
    boot = compare(d, groups, draws)
    gs = summarize_groups(d, groups, boot)
    for g in gs:
        rs = [r for r in rows if group_of(r["job"]) == g]
        gs[g].update({"arm": rs[0]["arm"], "model": rs[0]["model_id"], "reference_model": ref_model(rs[0]["model_id"]),
                      "seeds": [r["seed"] for r in rs], "settings": rs[0]["settings"],
                      "infra_failed": [r.get("infra_failed", 0) for r in rs],
                      "gpu_hours": {k: float(np.mean([r["gpu_hours"].get(k, 0) for r in rs]))
                                    for k in rs[0]["gpu_hours"]}})
    s0 = {m: j for (m, seed), j in ref_index(base).items() if seed == 0}
    a5_runs = {group_of(r["job"]): offset + k for k, r in enumerate(rows) if r["arm"] == "A5" and r["seed"] == 0}
    return {"groups": gs, "a1": a1_pairs(gs, boot, rows), "a3": a3_search(base, rows, trajs, pc),
            "a5_bound": {"m3_seed0": invalid_bound(d, s0), "a5_runs": invalid_bound(d, a5_runs)}}


def analyse_t42(base, rows, d, trajs, ref_trajs, draws, pc):
    if not rows:
        return {}
    sections = {r["section_id"]: r["text"] for r in load_jsonl(Path(pc) / X.T42_SECTIONS)}
    where = [X.answer_page(it, sections) if it["type"] in ("T2", "T3") and it["gold"]["action"] == "answer" else None
             for it in d.items]
    extra = {f"{t} {p}": np.array([w == p and k == t for w, k in zip(where, d.kind)])
             for t in ("T2", "T3") for p in ("page 1", "later page")}
    groups = make_groups(rows, lambda r: group_of(r["job"]) + ("-t42" if r["kind"] == "train" else ""),
                         d.n_base, ref_index(base))
    boot = compare(d, groups, draws, extra=extra)
    gs = summarize_groups(d, groups, boot, extra=extra)
    ref_job = {(r["model_id"], r["seed"]): j for j, r in enumerate(base.rows)}
    for g in gs:
        rs = [r for r in rows if group_of(r["job"]) + ("-t42" if r["kind"] == "train" else "") == g]
        reads = lambda ts: [later_page_reads(t) for t in ts]  # noqa: E731
        arm = reads([trajs[r["job"]] for r in rs])
        ref = reads([ref_trajs[ref_job[(ref_model(r["model_id"]), r["seed"])]] for r in rs])
        share = lambda xs: sum(a for a, _ in xs) / max(sum(b for _, b in xs), 1)  # noqa: E731
        gs[g].update({"arm": rs[0]["arm"], "model": rs[0]["model_id"], "seeds": [r["seed"] for r in rs],
                      "infra_failed": [r.get("infra_failed", 0) if r["kind"] == "eval" else r["t42"].get("infra_failed", 0)
                                       for r in rs],
                      "later_page_read_share": {"arm": share(arm), "reference": share(ref)}})
    counts = {k: int(v.sum()) for k, v in extra.items()}
    return {"groups": gs, "page_counts": counts}


# ---- report ----

def f2(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def ci(v):
    return f"[{f2(v[0])}, {f2(v[1])}]"


def mark(v):
    return " *" if v["differs"] else ""


def report(s):
    L = ["# Ablation analysis (generated by scripts/abl_analysis.py)", "",
         f"Exploratory (docs/preregistration-abl-v1.md, -abl-v2.md). Bootstrap {s['draws']} draws over split "
         "units, seeds paired with the reference (the registered M3 run of the same model and seed). "
         "Ratio = arm score / reference score; * = the 95% interval excludes 1 (ratio) or 0 (difference). "
         f"Jobs analysed: {s['n_jobs']} ({s['n_jobs_t42']} on Title 42).", "",
         "## Main test", "",
         "| Group | Seeds | Score | Ref | Ratio [95% CI] | dT2 | dT2 para | dT3 | dT4 | dT5 | dT1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, v in s["main"]["groups"].items():
        dd = v["diff"]
        L.append(f"| {g} | {','.join(map(str, v['seeds']))} | {f2(v['point']['score'])} | {f2(v['reference']['score'])} | "
                 f"{f2(v['ratio']['point'])} {ci(v['ratio']['ci95'])}{mark(v['ratio'])} | "
                 + " | ".join(f"{dd[k]['point']:+.2f}{mark(dd[k])}" if not np.isnan(dd[k]["point"]) else "-"
                              for k in ("T2", "T2 para", "T3", "T4", "T5", "T1")) + " |")
    L += ["", "## A1: data size", ""]
    for n, v in s["main"]["a1"].items():
        for m, r in v["ratio"].items():
            L.append(f"- {n} / 8,000, {M.short(m)}: {f2(r['point'])} {ci(r['ci95'])}{mark(r)}")
        for pair, r in v["larger_minus_smaller"].items():
            a, b = pair.split(" - ")
            L.append(f"- {n}: ratio {M.short(a)} minus {M.short(b)}: {r['point']:+.2f} {ci(r['ci95'])}{mark(r)}")
    L += ["", "## A3: search (seed mean; arm / reference)", "",
          "| Group | Type | Found any | Found first | Verbatim first | Searches |", "|---|---|---|---|---|---|"]
    for g, v in s["main"]["a3"].items():
        for k in ("T2", "T2 para", "T3", "T4"):
            a, r = v["arm"][k], v["reference"][k]
            L.append(f"| {g} | {k} | " + " | ".join(f"{f2(a[x])} / {f2(r[x])}" for x in
                                                   ("found_any", "found_first", "verbatim_first", "searches")) + " |")
    L += ["", "Paraphrased T2, abstain unread (items ending in abstain with no read of a required section, "
          "among items where some search returned one); per seed, arm / reference:", ""]
    for g, v in s["main"]["a3"].items():
        a, r = v["arm"]["T2 para abstain unread"]["per_seed"], v["reference"]["T2 para abstain unread"]["per_seed"]
        L.append(f"- {g}: " + "; ".join(f"seed {sd}: {x['abstain_unread']} of {x['gold_seen']} / "
                                        f"{y['abstain_unread']} of {y['gold_seen']}" for sd, x, y in zip(v["seeds"], a, r)))
    L += ["", "T3 reads (post hoc): items that read every required section, and items whose two or more "
          "reads all open one section; per seed, arm / reference:", ""]
    for g, v in s["main"]["a3"].items():
        a, r = v["arm"]["T3 reads"]["per_seed"], v["reference"]["T3 reads"]["per_seed"]
        L.append(f"- {g}: " + "; ".join(
            f"seed {sd}: all read {x['all_read']} / {y['all_read']}, one section reread "
            f"{x['one_section_reread']} / {y['one_section_reread']} (of {x['n']})" for sd, x, y in zip(v["seeds"], a, r)))
    L += ["", "## A5 log bound (seed 0 M3 runs: failed items with an invalid step)", "",
          "| Model | Failed | With invalid step | Share |", "|---|---|---|---|"]
    for m, v in s["main"]["a5_bound"]["m3_seed0"].items():
        L.append(f"| {M.short(m)} | {v['failed']} | {v['with_invalid']} | {f2(v['share'])} |")
    for g, v in s["main"]["a5_bound"]["a5_runs"].items():
        L.append(f"| {g} (constrained) | {v['failed']} | {v['with_invalid']} | {f2(v['share'])} |")
    t = s["t42"]
    if t:
        L += ["", "## Title 42 (P1, P2)", "", f"Items by answer page: {t['page_counts']}", "",
              "| Group | Score | Ref | Ratio [95% CI] | T2 later page | T3 later page | Later-page reads | Out of memory |",
              "|---|---|---|---|---|---|---|---|"]
        for g, v in t["groups"].items():
            p, r, dd = v["point"], v["reference"], v["diff"]
            lp = v["later_page_read_share"]
            L.append(f"| {g} | {f2(p['score'])} | {f2(r['score'])} | {f2(v['ratio']['point'])} {ci(v['ratio']['ci95'])}"
                     f"{mark(v['ratio'])} | " + " | ".join(
                         f"{f2(p[k])} vs {f2(r[k])} ({dd[k]['point']:+.2f}{mark(dd[k])})"
                         for k in ("T2 later page", "T3 later page")) + f" | {lp['arm']:.3f} vs {lp['reference']:.3f} | "
                     f"{','.join(map(str, v['infra_failed']))} |")
    return "\n".join(L) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data"))
    base, rows, d, trajs = load_main(pc)
    all_rows = load_jsonl(RESULTS / "runs.jsonl")
    tb, trows, td, ttrajs, tref = load_t42(pc, all_rows)
    s = {"draws": draws, "n_jobs": len(rows), "n_jobs_t42": len(trows),
         "main": analyse_main(base, rows, d, trajs, draws, pc),
         "t42": analyse_t42(tb, trows, td, ttrajs, tref, draws, pc)}
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n", encoding="utf-8")
    (RESULTS / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
