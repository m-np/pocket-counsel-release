#!/usr/bin/env python3
"""M4: the pre-registered analysis of the M3 sweep (docs/preregistration-v0.md, sections 1, 2, 7).

Usage (local, no GPU; M3 logs in $PC_DATA/runs/m3):
    python3 -I scripts/m4_analysis.py [--draws N]

Reads results/m3/runs.jsonl (the 18 jobs), the frozen test items (checked against
eval/test_manifest_v0.json), and each job's step logs. Writes results/m4/summary.json and
results/m4/report.md.

- Per item and job: success_recovered, success_strict, claims and unsupported claims in the
  final answer, T1 ok.
- Score (H1, knee): mean success_recovered of T2, T3, T4, T5, each type equal weight.
  T2 is the 119 original-wording items; the 68 paraphrased items are a separate subset
  (prereg section 3) and are reported, not in the score. T5 is A and B together.
- Citation support: 1 - unsupported-claim rate (unsupported claims / claims, pooled over
  T2 to T5 answers; no claims gives 1).
- Intervals: cluster bootstrap over split units (chapter; a T5 A item has no unit and is its
  own cluster), one draw of units shared by all models, and, per model, its seeds drawn
  with replacement. Percentile intervals.
- Knee (tau rule, section 7): smallest size whose paired ratio to the largest size of its
  family has a lower 95% bound (2.5th percentile) of 0.90 or more.
- H2: Falcon-H1 3B and MobileLLM-R1 950M; per type, mark A = lower bound of
  success_recovered >= 0.70 and mark Y = upper bound of the unsupported-claim rate <= 0.10,
  both from the 97.5% interval (1.25th and 98.75th percentiles).
- H1: per family, leave-one-size-out squared error of two 2-parameter curves in x = ln(params):
  log-linear y = a + b x, and saturating y = 1 - exp(a + b x) (error falls as a power of
  size towards a ceiling of 1). Fitted on the seed-mean scores.
- H3: tau-rule knee of T1, T3, T4, and citation support, per family.
- Held-out templates: in-template and held-out success_recovered per model and type; flag
  a held-out score more than 0.10 lower.
- Other metrics (prereg section 6, spec section 8), pooled over T2 to T5 items (T2 without
  the paraphrased subset), seed mean, with the same bootstrap intervals: answer correct and
  evidence recall (answerable items; also per type T2, T3, T4: the continuous measures beside
  the pass rate), evidence precision and wrong-citation rate (answerable items that end in
  an answer; wrong = cited section not in required or optional), invalid-call rate (all
  steps), over-abstention (answerable items ending in abstain), false-answer rate
  (unanswerable items ending in an answer that does not pass), mean steps, mean tokens
  (prompt + completion over all steps), search bypass (answerable items). Reported only.
- Rows: only the 6 registered models (PARAMS); extension jobs in runs.jsonl are left out.
- H4 (local side only): eval GPU-hours x $1.09 / utilization / solved items. The frontier
  side needs a frontier agent run on the test set (not done).
"""
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from m3_runner import run_id, test_items  # noqa: E402
from scoring import (check_answer, evidence_precision, evidence_recall, final_call, search_bypass,  # noqa: E402
                     success_recovered, success_strict, support_texts, unsupported_claims, wrong_citations)  # noqa: E402

PARAMS = {  # docs/models.md (safetensors)
    "facebook/MobileLLM-R1-140M": 140_248_512, "facebook/MobileLLM-R1-360M": 359_431_168,
    "facebook/MobileLLM-R1-950M": 949_685_760, "tiiuae/Falcon-H1-0.5B-Instruct": 521_411_104,
    "tiiuae/Falcon-H1-1.5B-Instruct": 1_554_863_488, "tiiuae/Falcon-H1-3B-Instruct": 3_149_392_384}
EXT_PARAMS = {  # docs/preregistration-ext-v1.md (safetensors; Gemma 3 4B text part only)
    "tiiuae/Falcon-H1-7B-Instruct": 7_585_654_880, "HuggingFaceTB/SmolLM2-135M-Instruct": 134_515_008,
    "HuggingFaceTB/SmolLM2-360M-Instruct": 361_821_120, "HuggingFaceTB/SmolLM2-1.7B-Instruct": 1_711_376_384,
    "Qwen/Qwen2.5-0.5B-Instruct": 494_032_768, "Qwen/Qwen2.5-1.5B-Instruct": 1_543_714_304,
    "Qwen/Qwen2.5-3B-Instruct": 3_085_938_688, "Qwen/Qwen2.5-7B-Instruct": 7_615_616_512,
    "google/gemma-3-270m-it": 268_098_176, "google/gemma-3-1b-it": 999_885_952, "google/gemma-3-4b-it": 3_880_263_168}
ALL_PARAMS = {**PARAMS, **EXT_PARAMS}


def family(model_id):
    for key, fam in (("MobileLLM-R1", "MobileLLM-R1"), ("Falcon-H1", "Falcon-H1"), ("SmolLM2", "SmolLM2"),
                     ("Qwen2.5", "Qwen2.5"), ("gemma-3", "Gemma 3")):
        if key in model_id:
            return fam
    raise KeyError(model_id)


FAMILY = {m: family(m) for m in ALL_PARAMS}
H2_MODELS = ["facebook/MobileLLM-R1-950M", "tiiuae/Falcon-H1-3B-Instruct"]
SCORE_TYPES = ["T2", "T3", "T4", "T5"]
TAU, MARK_A, MARK_Y = 0.90, 0.70, 0.10
GPU_PRICE, UTILIZATION = 1.09, (0.10, 0.50, 1.00)
OTHER = ["answer correct", "evidence recall", "evidence precision", "wrong-citation rate", "invalid-call rate",
         "over-abstention", "false-answer rate", "mean steps", "mean tokens", "search bypass"]
PER_TYPE = ["answer correct", "evidence recall"]   # also per type T2, T3, T4


def kind(item):
    """T1, T2, T2 para, T3, T4, T5."""
    if item["type"] == "T2" and item["template_id"] == "t2.para":
        return "T2 para"
    return item["type"]


def cluster(item):
    return item["unit_id"] or item["item_id"]


def item_record(item, traj, texts):
    call = final_call(traj)
    claims = unsup = 0
    if call is not None and call["name"] == "answer_with_citations":
        args = call["arguments"]
        counted = [c for c in args["claims"] if c["slot"] not in ("applies", "condition", "defined_term")]
        if item["gold"].get("read_first"):   # T5 B: "minimum 0" has no text form (as near_miss_answer)
            counted = [c for c in counted if not (c["slot"] == "min_prison_years" and c["value"] in (0, "0"))]
        claims, unsup = len(counted), unsupported_claims(counted, args["citations"], texts)
    rec = int(success_recovered(traj, item["gold"], texts))
    return {"rec": rec, "strict": int(success_strict(traj, item["gold"], texts)), "claims": claims, "unsup": unsup,
            "x": other_metrics(item["gold"], traj, call, rec)}


def other_metrics(gold, traj, call, rec):
    """{metric: (numerator, denominator)} for one item; a metric is pooled as sum num / sum den."""
    answerable = gold["action"] != "abstain"
    answered = call is not None and call["name"] == "answer_with_citations"
    abstained = call is not None and call["name"] == "abstain"
    cited = call["arguments"]["citations"] if answered else []
    both = answerable and answered
    tokens = sum(s.get("tokens", {}).get("prompt", 0) + s.get("tokens", {}).get("completion", 0) for s in traj)
    return {
        "answer correct": (int(both and check_answer(call["arguments"]["claims"], gold)), int(answerable)),
        "evidence recall": (evidence_recall(cited, gold) if both else 0.0, int(answerable)),
        "evidence precision": (evidence_precision(cited, gold) if both else 0.0, int(both)),
        "wrong-citation rate": (wrong_citations(cited, gold) if both else 0, len(set(cited)) if both else 0),
        "invalid-call rate": (sum(not s["valid"] for s in traj), len(traj)),
        "over-abstention": (int(answerable and abstained), int(answerable)),
        "false-answer rate": (int(not answerable and answered and not rec), int(not answerable)),
        "mean steps": (len(traj), 1),
        "mean tokens": (tokens, 1),
        "search bypass": (search_bypass(traj, gold) if answerable else 0.0, int(answerable)),
    }


class Data:
    """Arrays over (job, item): rec, strict, claims, unsup for T2 to T5; ok for T1."""

    def __init__(self, rows, items, t1_items, per_job, per_job_t1):
        self.rows = rows
        self.models = sorted({r["model_id"] for r in rows}, key=lambda m: (FAMILY[m], ALL_PARAMS[m]))
        self.jobs_of = {m: [i for i, r in enumerate(rows) if r["model_id"] == m] for m in self.models}
        self.items, self.t1_items = items, t1_items
        units = sorted({cluster(it) for it in items + t1_items})
        index = {u: i for i, u in enumerate(units)}
        self.n_units = len(units)
        self.unit = np.array([index[cluster(it)] for it in items])
        self.unit_t1 = np.array([index[cluster(it)] for it in t1_items])
        self.kind = np.array([kind(it) for it in items])
        self.t5a = np.array([it.get("t5_kind") == "A" for it in items])
        self.held = np.array([bool(it.get("held_out_template")) for it in items])
        for key in ("rec", "strict", "claims", "unsup"):
            setattr(self, key, np.array([[per_job[j][it["item_id"]][key] for it in items] for j in range(len(rows))],
                                        dtype=float))
        first = per_job[0][items[0]["item_id"]] if per_job and items else {}
        self.xnum, self.xden = {}, {}
        for name in first.get("x", {}):
            self.xnum[name], self.xden[name] = (
                np.array([[per_job[j][it["item_id"]]["x"][name][i] for it in items] for j in range(len(rows))],
                         dtype=float) for i in (0, 1))
        self.t1 = np.array([[per_job_t1[j][it["item_id"]] for it in t1_items] for j in range(len(rows))], dtype=float)


def measures(d, jobs, w, w1):
    """Seed-mean measures of one model. jobs: job indices (repeats allowed); w, w1: item weights."""
    def mean(values, mask):
        ww = w * mask
        return float((values[jobs] * ww).sum(axis=1).mean() / ww.sum()) if ww.sum() else float("nan")
    out = {k: mean(d.rec, d.kind == k) for k in ("T2", "T2 para", "T3", "T4", "T5")}
    out["T5A"] = mean(d.rec, d.t5a)
    out["score"] = sum(out[k] for k in SCORE_TYPES) / len(SCORE_TYPES)
    out["strict score"] = sum(mean(d.strict, d.kind == k) for k in SCORE_TYPES) / len(SCORE_TYPES)
    ans = np.isin(d.kind, SCORE_TYPES)
    claims = float((d.claims[jobs] * (w * ans)).sum())
    out["unsupported rate"] = float((d.unsup[jobs] * (w * ans)).sum()) / claims if claims else 0.0
    out["citation support"] = 1 - out["unsupported rate"]
    for k in SCORE_TYPES:
        mk = w * (d.kind == k)
        c = float((d.claims[jobs] * mk).sum())
        out[f"unsupported {k}"] = float((d.unsup[jobs] * mk).sum()) / c if c else 0.0
    out["T1"] = float((d.t1[jobs] * w1).sum(axis=1).mean() / w1.sum())
    for name in d.xnum:
        for t, mask in [(None, ans)] + ([(k, d.kind == k) for k in ("T2", "T3", "T4")] if name in PER_TYPE else []):
            den = float((d.xden[name][jobs] * (w * mask)).sum())
            num = float((d.xnum[name][jobs] * (w * mask)).sum())
            out[name if t is None else f"{name} {t}"] = num / den if den else float("nan")
    return out


def bootstrap(d, draws, seed=0):
    """{model: {measure: array of draws}}; one unit draw per round, shared by all models."""
    rng = np.random.default_rng(seed)
    out = {m: defaultdict(list) for m in d.models}
    for _ in range(draws):
        counts = rng.multinomial(d.n_units, np.full(d.n_units, 1 / d.n_units))
        w, w1 = counts[d.unit].astype(float), counts[d.unit_t1].astype(float)
        for m in d.models:
            jobs = d.jobs_of[m]
            pick = [jobs[i] for i in rng.integers(0, len(jobs), len(jobs))]
            for k, v in measures(d, pick, w, w1).items():
                out[m][k].append(v)
    return {m: {k: np.array(v) for k, v in ms.items()} for m, ms in out.items()}


def interval(x, level):
    a = (1 - level) / 2 * 100
    x = x[~np.isnan(x)]
    if not len(x):
        return [float("nan"), float("nan")]
    return [float(np.percentile(x, a)), float(np.percentile(x, 100 - a))]


def knee(models, boot, measure, tau=TAU):
    """(knee model or None, {model: [lo, hi] of the paired ratio}) for one family, sizes ascending."""
    top = boot[models[-1]][measure]
    ratios = {}
    for m in models:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios[m] = interval(boot[m][measure] / top, 0.95)
    found = next((m for m in models if ratios[m][0] >= tau), None)
    return found, ratios


def loso(xs, ys, form):
    """Mean squared leave-one-size-out prediction error of a 2-parameter curve."""
    errs = []
    for i in range(len(xs)):
        x = [xs[j] for j in range(len(xs)) if j != i]
        y = [ys[j] for j in range(len(ys)) if j != i]
        errs.append((predict(x, y, xs[i], form) - ys[i]) ** 2)
    return sum(errs) / len(errs)


def predict(x, y, x0, form):
    """Least squares on the linearized form, then predict at x0."""
    if form == "saturating":
        y = [math.log(max(1 - v, 1e-9)) for v in y]
    b, a = np.polyfit(x, y, 1)
    v = a + b * x0
    return 1 - math.exp(v) if form == "saturating" else v


def load(pc, draws, models=PARAMS):
    load_jsonl = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    manifest = json.load(open(ROOT / "eval" / "test_manifest_v0.json"))
    items = test_items(Path(pc) / "items", manifest)
    t1_items = test_items(Path(pc) / "items", manifest, t1=True)
    texts = support_texts(load_jsonl(Path(pc) / "sections" / "sections_v0.jsonl"))
    rows = [r for r in load_jsonl(ROOT / "results" / "m3" / "runs.jsonl") if r["model_id"] in models]
    per_job, per_job_t1 = [], []
    for r in rows:
        out = Path(pc) / "runs" / "m3"
        trajs = defaultdict(list)
        for s in load_jsonl(out / f"{run_id(r['job'])}.steps.jsonl"):
            trajs[s["item_id"]].append(s)
        per_job.append({it["item_id"]: item_record(it, sorted(trajs[it["item_id"]], key=lambda s: s["step"]), texts)
                        for it in items})
        per_job_t1.append({t["item_id"]: int(t["ok"]) for t in load_jsonl(out / f"{run_id(r['job'])}.t1.jsonl")})
    return Data(rows, items, t1_items, per_job, per_job_t1)


def analyse(d, draws):
    ones, ones1 = np.ones(len(d.items)), np.ones(len(d.t1_items))
    point = {m: measures(d, d.jobs_of[m], ones, ones1) for m in d.models}
    boot = bootstrap(d, draws)
    fams = defaultdict(list)
    for m in d.models:
        fams[FAMILY[m]].append(m)
    summary = {"draws": draws, "tau": TAU, "models": {}, "knee": {}, "h1": {}, "h2": {}, "h3": {}, "held_out": {},
               "h4_local": {}}
    for m in d.models:
        summary["models"][m] = {"family": FAMILY[m], "params": PARAMS[m], "seeds": len(d.jobs_of[m]),
                                "point": point[m], "ci95": {k: interval(v, 0.95) for k, v in boot[m].items()}}
    for fam, ms in fams.items():
        summary["knee"][fam] = {}
        for measure in ("score", "T1", "T2", "T3", "T4", "T5", "citation support"):
            k, ratios = knee(ms, boot, measure)
            summary["knee"][fam][measure] = {"knee": k, "ratio_ci95": ratios}
        xs = [math.log(PARAMS[m]) for m in ms]
        ys = [point[m]["score"] for m in ms]
        err = {f: loso(xs, ys, f) for f in ("log-linear", "saturating")}
        summary["h1"][fam] = {"scores": dict(zip(ms, ys)), "loso_mse": err,
                              "saturating_better": bool(err["saturating"] < err["log-linear"])}
        order = {m: i for i, m in enumerate(ms)}
        kn = summary["knee"][fam]
        size = lambda measure: order.get(kn[measure]["knee"], len(ms))  # noqa: E731  (no knee = beyond the largest)
        summary["h3"][fam] = {"knees": {x: kn[x]["knee"] for x in ("T1", "T3", "T4", "citation support")},
                              "t1_first": all(size("T1") < size(x) for x in ("T3", "T4", "citation support"))}
    summary["h1"]["supported"] = all(v["saturating_better"] for v in summary["h1"].values())
    summary["h3"]["supported"] = all(summary["h3"][f]["t1_first"] for f in fams)
    for m in H2_MODELS:
        per = {}
        for t in SCORE_TYPES:
            lo = interval(boot[m][t], 0.975)[0]
            hi = interval(boot[m][f"unsupported {t}"], 0.975)[1]
            per[t] = {"rec_lower": lo, "unsupported_upper": hi, "A": bool(lo >= MARK_A), "Y": bool(hi <= MARK_Y)}
        summary["h2"][m] = {"types": per, "reliable": all(v["A"] and v["Y"] for v in per.values())}
    summary["h2"]["supported"] = any(summary["h2"][m]["reliable"] for m in H2_MODELS)
    for m in d.models:
        summary["held_out"][m] = held_out_rows(d, m)
    for m in d.models:
        hours = np.mean([d.rows[j]["gpu_hours"]["eval"] for j in d.jobs_of[m]])
        solved = float(d.rec[d.jobs_of[m]][:, np.isin(d.kind, SCORE_TYPES + ["T2 para"])].sum(axis=1).mean())
        summary["h4_local"][m] = {"eval_gpu_hours": float(hours), "solved": solved,
                                  "usd_per_solved": {str(u): GPU_PRICE * hours / u / solved for u in UTILIZATION}}
    return summary


def held_out_rows(d, m):
    """In-template and held-out success_recovered per type; flag a gap over 0.10."""
    rows = {}
    for k in ("T2", "T2 para", "T3", "T4", "T5"):
        inn, out = (d.kind == k) & ~d.held, (d.kind == k) & d.held
        mean = lambda mask: float(d.rec[d.jobs_of[m]][:, mask].mean()) if mask.any() else None  # noqa: E731
        a, b = mean(inn), mean(out)
        rows[k] = {"in": a, "held_out": b, "n_in": int(inn.sum()), "n_held_out": int(out.sum()),
                   "flag": bool(a is not None and b is not None and a - b > 0.10)}
    return rows


def short(m):
    return m.split("/")[-1].replace("-Instruct", "")


def report(s):
    f2 = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
    lines = ["# M4 analysis (generated by scripts/m4_analysis.py)", "",
             f"Bootstrap: {s['draws']} draws over split units and seeds. Score = mean success_recovered of "
             "T2, T3, T4, T5 (equal weight; T2 without the paraphrased subset).", "",
             "## Scores per model (seed mean, 95% interval)", "",
             "| Model | Score | Strict | T1 | T2 | T2 para | T3 | T4 | T5 | Citation support |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in s["models"].items():
        p, c = v["point"], v["ci95"]
        lines.append(f"| {short(m)} | {f2(p['score'])} {ci(c['score'])} | {f2(p['strict score'])} | {f2(p['T1'])} | "
                     + " | ".join(f2(p[k]) for k in ("T2", "T2 para", "T3", "T4", "T5"))
                     + f" | {f2(p['citation support'])} |")
    f3 = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else (  # noqa: E731
        f"{x:.0f}" if x >= 10 else f"{x:.3f}")
    lines += ["", "## Other metrics (reported only; pooled over T2 to T5 items, seed mean)", "",
              "| Model | " + " | ".join(OTHER) + " |", "|---" * (len(OTHER) + 1) + "|"]
    for m, v in s["models"].items():
        lines.append(f"| {short(m)} | " + " | ".join(f3(v["point"].get(k)) for k in OTHER) + " |")
    lines += ["", "Continuous measures per type (answerable items; answer correct / evidence recall):", "",
              "| Model | T2 | T3 | T4 |", "|---|---|---|---|"]
    for m, v in s["models"].items():
        p = v["point"]
        lines.append(f"| {short(m)} | " + " | ".join(
            f"{f2(p.get(f'answer correct {t}'))} / {f2(p.get(f'evidence recall {t}'))}" for t in ("T2", "T3", "T4"))
            + " |")
    lines += ["", f"## Knee (tau rule: lower 95% bound of the paired ratio to the largest size >= {s['tau']})", "",
              "| Family | Measure | Knee | Paired-ratio 95% intervals |", "|---|---|---|---|"]
    for fam, ks in s["knee"].items():
        for measure, v in ks.items():
            rs = "; ".join(f"{short(m)} {ci(r)}" for m, r in v["ratio_ci95"].items())
            lines.append(f"| {fam} | {measure} | {short(v['knee']) if v['knee'] else 'none'} | {rs} |")
    lines += ["", "## H1 (supporting): leave-one-size-out squared error", "",
              "| Family | Log-linear | Saturating | Saturating better |", "|---|---|---|---|"]
    for fam, v in s["h1"].items():
        if fam != "supported":
            lines.append(f"| {fam} | {v['loso_mse']['log-linear']:.5f} | {v['loso_mse']['saturating']:.5f} | "
                         f"{v['saturating_better']} |")
    lines += ["", f"H1 supported: {s['h1']['supported']}", "",
              "## H2: reliable = mark A and mark Y on T2, T3, T4, T5 (97.5% bounds)", "",
              "| Model | Type | Recovered lower | A | Unsupported upper | Y |", "|---|---|---|---|---|---|"]
    for m in H2_MODELS:
        for t, v in s["h2"][m]["types"].items():
            lines.append(f"| {short(m)} | {t} | {v['rec_lower']:.2f} | {v['A']} | {v['unsupported_upper']:.3f} | {v['Y']} |")
    lines += ["", "Reliable: " + ", ".join(f"{short(m)} {s['h2'][m]['reliable']}" for m in H2_MODELS)
              + f". H2 supported: {s['h2']['supported']}", "", "## H3: tau-rule knees", "",
              "| Family | T1 | T3 | T4 | Citation support | T1 first |", "|---|---|---|---|---|---|"]
    for fam, v in s["h3"].items():
        if fam != "supported":
            k = v["knees"]
            lines.append(f"| {fam} | " + " | ".join(short(k[x]) if k[x] else "none"
                                                    for x in ("T1", "T3", "T4", "citation support"))
                         + f" | {v['t1_first']} |")
    lines += ["", f"H3 supported: {s['h3']['supported']}", "",
              "## Held-out templates (success_recovered, in-template / held-out; * = held-out more than 0.10 lower)", "",
              "| Model | T2 | T2 para | T3 | T4 | T5 |", "|---|---|---|---|---|---|"]
    for m, rows in s["held_out"].items():
        lines.append(f"| {short(m)} | " + " | ".join(
            f"{f2(r['in'])} / {f2(r['held_out'])}{' *' if r['flag'] else ''}" for r in rows.values()) + " |")
    lines += ["", "## H4, local side (eval GPU-hours x $1.09 / utilization / solved T2 to T5 items)", "",
              "| Model | Eval GPU-h | Solved | $ per solved at 10% / 50% / 100% |", "|---|---|---|---|"]
    for m, v in s["h4_local"].items():
        u = v["usd_per_solved"]
        lines.append(f"| {short(m)} | {v['eval_gpu_hours']:.2f} | {v['solved']:.0f} | "
                     + " / ".join(f"${u[k]:.4f}" for k in sorted(u, key=float)) + " |")
    lines += ["", "Frontier side of H4 and X: not run yet (needs a frontier agent run on the test set)."]
    return "\n".join(lines) + "\n"


def main(argv):
    draws = int(argv[argv.index("--draws") + 1]) if "--draws" in argv else 2000
    pc = os.environ.get("PC_DATA", str(ROOT.parent / "pocket-counsel-data"))
    s = analyse(load(pc, draws), draws)
    out = ROOT / "results" / "m4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
