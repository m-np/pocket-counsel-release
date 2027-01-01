#!/usr/bin/env python3
"""LaTeX tables for the paper from the results summaries (numbers are never typed by hand).

Usage:
    python3 -I scripts/paper_tables.py results/ext/summary.json paper/tables \
        [--t42 results/t42/summary.json] [--seeds results/m3/runs.jsonl] \
        [--frontier results/frontier/summary.json] [--taxonomy results/errors/summary.json]

SUMMARY is results/ext/summary.json (all 17 models; the paper reports them as one study).
results/m4/summary.json (the first 6 models) still works: tables without a lab column.
Writes, as booktabs tabulars with one row per model, grouped by family and sorted by size:
- OUT_DIR/main_results.tex: lab, score with its 95% interval, then T1 to T5 success_recovered
  and citation support (seed means).
- OUT_DIR/other_metrics.tex: the reported-only metrics (m4_analysis.py OTHER), pooled over
  T2 to T5, and answer correct per type T2, T3, T4.
- OUT_DIR/hybrid.tex (with --hybrid results/hybrid/summary.json and --frontier): escalation policies at the knees.
- With --reliability results/reliability/summary.json: reliability.tex also gives the reliability
  score S and the gap closed G [95% CI] (addendum prereg-rel-v1).
- OUT_DIR/baselines.tex, OUT_DIR/b1.tex (with --baselines results/baselines/summary.json): review items C2
  (untrained baselines against the trained model) and B1 (seed 0 on an RTX A6000 against the A100).
- OUT_DIR/seed_flips.tex (when SUMMARY has marks): share of items whose result differs between seeds.
- OUT_DIR/reliability.tex (when SUMMARY has marks): per type T2 to T5, the lower 97.5% bound
  of success, marked when the type meets both marks; then T4 items passed in all 3 seeds,
  in some, in none.
- With --t42: OUT_DIR/transfer.tex (main and Title 42 score, the ratio R with its interval,
  Title 42 T2 to T5, the control ratio, gold found by search; the ceiling as the last row
  when run) and OUT_DIR/paging.tex (post hoc: T2 and T3 success by answer page).
- With --frontier: OUT_DIR/frontier.tex: per model, X (score / frontier score) on all items
  and on the items the frontier fails closed-book, with 95% intervals, and the cost per solved
  item at 10, 50, and 100% utilization (bold when below the frontier's), and the break-even
  utilization (local is cheaper above it). A dagger marks the
  score knee of each family (results/ext). The frontier row comes first.
- With --taxonomy: OUT_DIR/taxonomy.tex: per model, the pass rate and each failure cause as a
  percentage of all 479 test items (scripts/failure_taxonomy.py; seed mean). A cause that is
  0 for every model gets no column (the section text says which).
- With --abl results/abl/summary.json: OUT_DIR/ablations.tex (main test: per ablation group,
  seeds, arm and reference score, the paired ratio with its 95% interval, and the differences
  arm minus reference on T2, paraphrased T2, T3, T4, T5; * marks an interval that excludes
  1 or 0) and OUT_DIR/ablations_t42.tex (P1 and P2 on Title 42: score, ratio, and T2 and T3
  success on later-page items, arm vs reference). Also ablation_setup.tex (per group: what
  changes, learning rate, seeds, GPU-hours per seed, and the total), ablation_a1.tex (data-size
  ratios per model and the larger-minus-smaller differences), ablation_a3.tex (search success
  per type, arm / reference, and per-seed ranges of the paraphrased abstain-unread and T3 read
  counts), and ablation_a5.tex (seed 0 failed items with an invalid step, per model, and the
  constrained runs).
"""
import json
import re
import sys
from pathlib import Path

COLS = [("T1", "T1"), ("T2", "T2"), ("T3", "T3"), ("T4", "T4"), ("T5", "T5"),
        ("citation support", "Cit.")]


def size(params):
    """140248512 -> '140M'; 1554863488 -> '1.6B'."""
    if params >= 9.995e8:     # 999,885,952 (Gemma 3 1B) is 1.0B, not 1000M
        return f"{params / 1e9:.1f}B"
    return f"{round(params / 1e6)}M"


def tex(s):
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def num(x):
    return "--" if x is None else f"{x:.2f}"


def main_table(summary):
    models = sorted(summary["models"].items(), key=lambda kv: (kv[1]["family"], kv[1]["params"]))
    head = ["Family", "Model", "Size", "Score [95\\% CI]"] + [c[1] for c in COLS]
    lines = ["\\begin{tabular}{lllc" + "c" * len(COLS) + "}", "\\toprule",
             " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in models:
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        p, ci = m["point"], m["ci95"]["score"]
        row = [tex(m["family"]) if m["family"] != last else "", tex(mid.split("/")[-1]),
               size(m["params"]), f"{p['score']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"]
        row += [num(p.get(k)) for k, _ in COLS]
        lines.append(" & ".join(row) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


OTHER_COLS = [("answer correct", "Ans."), ("answer correct T2", "Ans. T2"), ("answer correct T3", "Ans. T3"),
              ("answer correct T4", "Ans. T4"), ("evidence recall", "Ev. R"), ("evidence precision", "Ev. P"),
              ("wrong-citation rate", "Wrong cit."), ("invalid-call rate", "Invalid"),
              ("over-abstention", "Over-abst."), ("false-answer rate", "False ans."), ("mean steps", "Steps")]


def other_table(summary):
    models = sorted(summary["models"].items(), key=lambda kv: (kv[1]["family"], kv[1]["params"]))
    lines = ["\\begin{tabular}{l" + "c" * len(OTHER_COLS) + "}", "\\toprule",
             " & ".join(["Model"] + [c[1] for c in OTHER_COLS]) + " \\\\", "\\midrule"]
    last = None
    for mid, m in models:
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        p = m["point"]
        lines.append(" & ".join([tex(mid.split("/")[-1].replace("-Instruct", ""))]
                                + [num(p.get(k)) for k, _ in OTHER_COLS]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def short(model_id):
    return tex(model_id.split("/")[-1].replace("-Instruct", "").replace("-it", ""))


def ci2(c):
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def ordered(models):
    return sorted(models.items(), key=lambda kv: (kv[1]["family"], kv[1]["params"]))


def ext_table(summary):
    head = ["Lab", "Model", "Size", "Score [95\\% CI]"] + [c[1] for c in COLS]
    lines = ["\\begin{tabular}{lllc" + "c" * len(COLS) + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(summary["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        p, ci = m["point"], m["ci95"]["score"]
        row = [tex(m["lab"]) if m["family"] != last else "", short(mid), size(m["params"]),
               f"{p['score']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"] + [num(p.get(k)) for k, _ in COLS]
        lines.append(" & ".join(row) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def mark_flag(m):
    """A check mark when the type meets marks A and Y; otherwise the failing marks as a superscript
    (review item A10, 2026-12-06)."""
    if m["A"] and m["Y"]:
        return "\\,\\checkmark"
    return "\\textsuperscript{" + ("A" if not m["A"] else "") + ("Y" if not m["Y"] else "") + "}"


def reliability_table(summary, rel=None):
    """Lower 97.5% bound of success per type (a check mark when the type meets marks A and Y,
    else the failing marks), then the seed consistency of T4. With rel (results/reliability/summary.json,
    addendum prereg-rel-v1): the reliability score S and the gap closed G [95% CI] after the size."""
    head = ["Model", "Size"] + (["S", "Gap closed"] if rel else []) + ["T2", "T3", "T4", "T5", "T4 all", "T4 some", "T4 none"]
    cols = "ll" + ("c|c|" if rel else "") + "cccc|ccc"
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(summary["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        mk, sc = summary["marks"][mid]["types"], summary["seed_consistency"][mid]["T4"]
        cells = [f"{mk[t]['rec_lower']:.2f}" + mark_flag(mk[t]) for t in ("T2", "T3", "T4", "T5")]
        score = []
        if rel:
            g = rel["models"][mid]["gap_closed"]
            score = [f"{m['point']['score']:.2f}", f"{g['point']:.2f} [{g['ci95'][0]:.2f}, {g['ci95'][1]:.2f}]"]
        lines.append(" & ".join([short(mid), size(m["params"])] + score + cells +
                                [f"{sc[k]:.2f}" for k in ("all", "some", "none")]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def seed_flip_table(summary):
    """Share of items that pass in some seeds and fail in others, per type (review item B3, 2026-12-06)."""
    types = ("T2", "T3", "T4", "T5")
    lines = ["\\begin{tabular}{llcccc}", "\\toprule", " & ".join(["Model", "Size", *types]) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(summary["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        sc = summary["seed_consistency"][mid]
        lines.append(" & ".join([short(mid), size(m["params"])] + [f"{sc[t]['some']:.2f}" for t in types]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def hybrid_table(h, knees):
    """Escalation policies for the knee model of each family (results/hybrid/summary.json, review item C1)."""
    lines = ["\\begin{tabular}{llccccccc}", "\\toprule",
             " & ".join(["Model", "Policy", "Escalated", "Score [95\\% CI]", "Minus random [95\\% CI]", "T4", "T2p",
                         "\\$ 50\\%", "\\$ 100\\%"]) + " \\\\"]
    f = h["frontier"]["usd_per_solved"]
    usd = lambda v: f"\\textbf{{{v:.4f}}}" if v < f else f"{v:.4f}"  # noqa: E731
    for mid in knees:
        m = h["models"][mid]
        lines.append("\\midrule")
        c = m["small"]["usd_per_solved"]
        lines.append(f"{short(mid)} & none & 0.00 & {m['small']['score']:.3f} & & & & {usd(c['0.5'])} & {usd(c['1.0'])} \\\\")
        for p, x in m["policies"].items():
            r, c = x["minus"]["random"], x["usd_per_solved"]
            lines.append(f" & {p} & {x['escalated']:.2f} & {x['score']:.3f} {ci2(x['score_ci95'])} & {r['point']:.2f} {ci2(r['ci95'])}"
                         f" & {x['by_type']['T4']:.2f} & {x['by_type']['T2 para']:.2f} & {usd(c['0.5'])} & {usd(c['1.0'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


ARM_NAME = {"trained": "trained", "agent": "untrained, agent", "rtr": "untrained, retrieve-read"}


def baselines_table(b):
    """C2: untrained baselines against the trained model, one row per model (results/baselines/summary.json).
    Gain: trained score minus the better untrained setting, the smallest gain of training."""
    head = ["Model", "Trained", "Agent [95\\% CI]", "Valid", "Retrieve-read [95\\% CI]", "Valid", "Gain [95\\% CI]"]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(b["c2"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        a, r, g = m["agent"], m["rtr"], m[m["best"]]["gain"]
        lines.append(" & ".join([short(mid), f"{m['trained']['point']['score']:.3f}",
                                 f"{a['point']['score']:.3f} {ci2(a['ci95'])}", f"{a['valid_calls']:.2f}",
                                 f"{r['point']['score']:.3f} {ci2(r['ci95'])}", f"{r['valid_calls']:.2f}",
                                 f"{g['point']:.2f} {ci2(g['ci95'])}"]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def b1_table(b):
    """B1: seed 0 of each knee model on an RTX A6000 and on the A100 (results/baselines/summary.json)."""
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Model & GPU-h & Solved & \\${}/solved, 100\\% & Break-even & Same outputs \\\\",
             " & A6000 / A100 & A6000 / A100 & A6000 / A100 & A6000 / A100 & \\\\", "\\midrule"]
    for mid, m in b["b1"]["models"].items():
        x, y = m["A6000"], m["A100"]
        lines.append(" & ".join([short(mid), f"{x['eval_hours']:.2f} / {y['eval_hours']:.2f}", f"{x['solved']} / {y['solved']}",
                                 f"{x['usd_per_solved_100']:.4f} / {y['usd_per_solved_100']:.4f}",
                                 f"{x['break_even_utilization'] * 100:.0f}\\% / {y['break_even_utilization'] * 100:.0f}\\%",
                                 f"{m['same_outputs']:.2f}"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def transfer_table(s):
    types = ["T2", "T3", "T4", "T5"]
    head = ["Model", "Main", "Title 42 [95\\% CI]", "$R$ [95\\% CI]"] + types + ["Control", "Gold found"]
    lines = ["\\begin{tabular}{lccc" + "c" * len(types) + "cc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(s["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        x, c = s["x1"][mid], s["x1c"][mid]
        row = [short(mid), f"{m['main']['score']:.3f}", f"{m['t42']['score']:.3f} {ci2(m['t42_ci95']['score'])}",
               f"{x['ratio']:.2f} {ci2(x['ci95'])}"] + [num(m["t42"][t]) for t in types]
        row += [f"{c['ratio']:.3f}", num(s["x6"][mid]["gold_found"])]
        lines.append(" & ".join(row) + " \\\\")
        last = m["family"]
    ce = s.get("ceiling")
    if ce and ce.get("score") is not None:
        lines += ["\\midrule", " & ".join(["gpt-6.1-sol (gold given)", "--", f"{ce['score']:.3f}", "--"]
                                         + [num(ce["types"].get(t)) for t in types] + ["--", "--"]) + " \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def paging_table(s):
    ph = s["post_hoc_paging"]
    n = ph["t42_counts"]
    cols = [("T2", "page 1"), ("T2", "later page"), ("T3", "page 1"), ("T3", "later page")]
    head = ["Model"] + [f"{t} {'p.~1' if g == 'page 1' else 'later'} ($n$={n[t][g]})" for t, g in cols]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(s["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        p = ph["t42"][mid]
        lines.append(" & ".join([short(mid)] + [num(p[t].get(g, {}).get("success")) for t, g in cols]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


SEED_GROUPS = ["T2", "T2 para", "T3", "T4", "T5A", "T5B"]


def seeds_table(rows):
    order = {f: i for i, f in enumerate(["Falcon-H1", "gemma-3", "MobileLLM-R1", "Qwen2.5", "SmolLM2"])}
    fam = lambda r: next(f for f in order if r["model_id"].split("/")[-1].startswith(f))  # noqa: E731
    rows = sorted(rows, key=lambda r: (order[fam(r)], r.get("params", 0), r["model_id"], r["seed"]))
    head = ["Model", "Seed", "lr", "Ep."] + [g.replace("T2 para", "T2p") for g in SEED_GROUPS] + ["All", "T1"]
    lines = ["\\begin{tabular}{llll" + "c" * (len(SEED_GROUPS) + 2) + "}", "\\toprule", " & ".join(head) + " \\\\",
             "\\midrule"]
    last = None
    for r in rows:
        if last is not None and r["model_id"] != last:
            lines.append("\\addlinespace[1pt]")
        lr = f"{r['lr']:.0e}".replace("e-04", "e-4")
        cells = [short(r["model_id"]) if r["model_id"] != last else "", str(r["seed"]), lr, str(r["best_epoch"])]
        cells += [num(r["groups"][g]["recovered"]) if g in r["groups"] else "--" for g in SEED_GROUPS]
        cells += [f"{r['recovered']:.3f}", num(r["t1"]["accuracy"])]
        lines.append(" & ".join(cells) + " \\\\")
        last = r["model_id"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def frontier_table(f, summary):
    """f: results/frontier/summary.json; summary: the main summary (family and size per model)."""
    utils = ("0.1", "0.5", "1.0")
    fr = f["frontier"]
    head = ["Model", "Size", "$X$, all [95\\% CI]", "$X$, closed-book fail"] + \
           [f"\\${{}}/solved, {round(float(u) * 100)}\\%" for u in utils] + ["Break-even"]
    lines = ["\\begin{tabular}{llcc|cccc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule",
             " & ".join([tex(fr["model"]), "--", "1", "1"] + [f"{fr['usd_per_solved']:.4f}"] * 3 + ["--"]) + " \\\\",
             "\\midrule"]
    knees = set(f["knees"]["all"].values())
    last = None
    for mid, m in ordered(summary["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        xa, xc, h = f["x"]["all"][mid], f["x"]["closed-book fail"][mid], f["h4"][mid]
        cost = [(f"\\textbf{{{h['usd_per_solved'][u]:.4f}}}" if h["cheaper"][u] else f"{h['usd_per_solved'][u]:.4f}")
                for u in utils]
        name = short(mid) + ("$^\\dagger$" if mid in knees else "")
        lines.append(" & ".join([name, size(m["params"]), f"{xa['point']:.2f} {ci2(xa['ci95'])}",
                                 f"{xc['point']:.2f} {ci2(xc['ci95'])}"] + cost +
                                [f"{h['break_even_utilization'] * 100:.0f}\\%"]) + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


TAXONOMY_HEAD = {"bad format": "Format", "step-limit loop": "Loop", "false answer": "False ans.",
                 "over-abstain": "Over-abst.", "wrong section": "Wrong sec.", "missing hop": "Miss. hop",
                 "wrong tool": "Unread cite", "wrong value": "Wrong val.", "unsupported claim": "Unsupp.",
                 "other": "Other"}


def taxonomy_table(t, summary):
    """t: results/errors/summary.json; summary: the main summary (family and size per model)."""
    causes = [c for c in t["causes"] if any(m["shares"]["all"][c] > 0 for m in t["models"].values())]
    lines = ["\\begin{tabular}{ll" + "r" * (len(causes) + 1) + "}", "\\toprule",
             " & ".join(["Model", "Size", "Pass"] + [TAXONOMY_HEAD[c] for c in causes]) + " \\\\", "\\midrule"]
    last = None
    for mid, m in ordered(summary["models"]):
        if last is not None and m["family"] != last:
            lines.append("\\midrule")
        a = t["models"][mid]["shares"]["all"]
        lines.append(" & ".join([short(mid), size(m["params"])] + [f"{a[c] * 100:.1f}" for c in ["pass"] + causes])
                     + " \\\\")
        last = m["family"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


ABL_ORDER = ["A1", "A2", "A3-bm25", "A3-gold", "A4", "A5", "A6-steps4", "A6-steps12", "A9", "P2", "P1-page16k"]
ABL_DIFFS = [("T2", "$\\Delta$T2"), ("T2 para", "$\\Delta$Para."), ("T3", "$\\Delta$T3"),
             ("T4", "$\\Delta$T4"), ("T5", "$\\Delta$T5")]


def abl_label(group, g):
    """Short arm label, e.g. 'Data 2,000', 'LoRA r4', 'Base ckpt.'."""
    arm, tail = g["arm"], group.rsplit("-", 1)[-1]
    if arm == "A1":
        return f"Data {int(tail[1:]):,}"
    if arm == "A4":
        kind = group.split("-")[1]
        return "Full FT" if kind == "full" else f"LoRA {kind}"
    return {"A2": "Base ckpt.", "A3-bm25": "BM25 only", "A3-gold": "Gold evidence", "A5": "Constrained",
            "A6-steps4": "Step limit 4", "A6-steps12": "Step limit 12", "A9": "Deep variant",
            "P2": "Multi-page train", "P1-page16k": "16k-char pages"}[arm]


def abl_model(g):
    m = g.get("reference_model") or g["model"]
    return short(m).replace("-base", "").replace("-Base", "").replace("-Deep", "")


def abl_rows(groups):
    sizes = {"MobileLLM-R1-140M": 0, "Falcon-H1-1.5B": 1, "Falcon-H1-3B": 2, "Qwen2.5-3B": 3}
    return sorted(groups.items(), key=lambda kv: (ABL_ORDER.index(kv[1]["arm"]), abl_label(*kv),
                                                  sizes.get(abl_model(kv[1]), 9)))


def signed(d):
    if d["point"] != d["point"]:      # NaN: no items of this type
        return "--"
    return f"{d['point']:+.2f}" + ("$^*$" if d["differs"] else "")


def ratio_cell(r):
    return f"{r['point']:.2f} {ci2(r['ci95'])}" + ("$^*$" if r["differs"] else "")


def abl_table(abl):
    head = ["Ablation", "Model", "Seeds", "Score", "Ref.", "Ratio [95\\% CI]"] + [h for _, h in ABL_DIFFS]
    lines = ["\\begin{tabular}{lllccc" + "c" * len(ABL_DIFFS) + "}", "\\toprule", " & ".join(head) + " \\\\",
             "\\midrule"]
    last = None
    for name, g in abl_rows(abl["main"]["groups"]):
        arm = g["arm"].split("-")[0]
        if last is not None and arm != last:
            lines.append("\\midrule")
        last = arm
        cells = [abl_label(name, g), abl_model(g), str(len(g["seeds"])), num(g["point"]["score"]),
                 num(g["reference"]["score"]), ratio_cell(g["ratio"])] + [signed(g["diff"][k]) for k, _ in ABL_DIFFS]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def abl_t42_table(abl):
    head = ["Ablation", "Model", "Seeds", "Score", "Ref.", "Ratio [95\\% CI]", "T2 later p.", "T3 later p."]
    lines = ["\\begin{tabular}{lllccccc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for name, g in abl_rows(abl["t42"]["groups"]):
        later = [f"{num(g['point'][k])} vs {num(g['reference'][k])}" + ("$^*$" if g["diff"][k]["differs"] else "")
                 for k in ("T2 later page", "T3 later page")]
        cells = [abl_label(name, g), abl_model(g), str(len(g["seeds"])), num(g["point"]["score"]),
                 num(g["reference"]["score"]), ratio_cell(g["ratio"])] + later
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def lr_tex(x):
    if x is None:
        return "--"
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def abl_change(g):
    s = g["settings"]
    if g["arm"] == "A1":
        return f"{int(s['subset']):,} trajectories"
    if g["arm"] == "A2":
        return "base checkpoint"
    if g["arm"] == "A4":
        return "full fine-tuning" if s.get("full") else f"LoRA rank {s['rank']}"
    if g["arm"] == "A9":
        return "Falcon-H1 1.5B-Deep"
    if g["arm"] == "P2":
        return "multi-page training data"
    if g["arm"] == "A3-bm25":
        return "BM25 only"
    if g["arm"] == "A3-gold":
        return "gold sections first"
    if g["arm"] == "A5":
        return "JSON-schema decoding"
    if g["arm"].startswith("A6"):
        return f"step limit {s['step_limit']}"
    if g["arm"].startswith("P1"):
        return f"pages of {int(s.get('page_chars', 16000)):,} characters"
    return "--"


def abl_setup_table(rows):
    """rows: results/abl/runs.jsonl. One line per ablation group (learning-rate runs are counted
    in the total only); GPU-hours are seed means."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        if r["kind"] != "lr":
            by[re.sub(r"-s\d+$", "", r["job"])].append(r)
    head = ["Ablation", "Model", "Change", "lr", "Seeds", "Train h", "Eval h"]
    lines = ["\\begin{tabular}{lllcccc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    groups = {k: {"arm": v[0]["arm"], "model": v[0]["model_id"], "settings": v[0]["settings"], "rows": v}
              for k, v in by.items()}
    for name, g in abl_rows(groups):
        rs = g["rows"]
        tr = [r["gpu_hours"].get("train", 0) for r in rs]
        ev = [sum(v for k, v in r["gpu_hours"].items() if k != "train") for r in rs]
        lines.append(" & ".join([abl_label(name, g), abl_model(g), abl_change(g), lr_tex(g["settings"].get("lr")),
                                 str(len(rs)), num(sum(tr) / len(rs)) if any(tr) else "--",
                                 num(sum(ev) / len(rs))]) + " \\\\")
    total = sum(sum(r.get("gpu_hours", {}).values()) for r in rows)
    lr_total = sum(sum(r.get("gpu_hours", {}).values()) for r in rows if r["kind"] == "lr")
    lines += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{Total GPU-hours of recorded runs: {total:.0f} ({lr_total:.0f} of them "
              f"learning-rate runs)}} \\\\", "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def abl_a1_table(abl):
    a1 = abl["main"]["a1"]
    lines = ["\\begin{tabular}{llc}", "\\toprule", "Subset & Comparison & Value [95\\% CI] \\\\", "\\midrule"]
    for i, (n, v) in enumerate(sorted(a1.items(), key=lambda kv: int(kv[0]))):
        if i:
            lines.append("\\midrule")
        for m, r in v["ratio"].items():
            lines.append(f"{int(n):,} & ratio {short(m)} & {ratio_cell(r)} \\\\")
        for pair, r in v["larger_minus_smaller"].items():
            a, b = pair.split(" - ")
            lines.append(f"{int(n):,} & {short(a)} $-$ {short(b)} & {signed(r)[:5]} {ci2(r['ci95'])}"
                         + ("$^*$" if r["differs"] else "") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def seed_range(per_seed, key):
    vals = [r[key] for r in per_seed]
    return str(vals[0]) if min(vals) == max(vals) else f"{min(vals)}--{max(vals)}"


def abl_a3_table(abl):
    groups = abl["main"]["groups"]
    head = ["Ablation", "Model", "Type", "Found any", "Found first", "Verbatim first", "Searches"]
    lines = ["\\begin{tabular}{lllcccc}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    a3 = abl["main"]["a3"]
    order = [k for k, _ in abl_rows({k: groups[k] for k in a3})]
    for i, gname in enumerate(order):
        v, g = a3[gname], groups[gname]
        if i:
            lines.append("\\midrule")
        for k in ("T2", "T2 para", "T3", "T4"):
            a, r = v["arm"][k], v["reference"][k]
            cells = [f"{num(a[x])} / {num(r[x])}" for x in ("found_any", "found_first", "verbatim_first", "searches")]
            lines.append(" & ".join([abl_label(gname, g), abl_model(g), "Para." if k == "T2 para" else k] + cells) + " \\\\")
        au, ar = v["arm"]["T2 para abstain unread"]["per_seed"], v["reference"]["T2 para abstain unread"]["per_seed"]
        lines.append(" & ".join([abl_label(gname, g), abl_model(g), "Para.",
                                 f"\\multicolumn{{4}}{{l}}{{abstain unread {seed_range(au, 'abstain_unread')} of "
                                 f"{seed_range(au, 'gold_seen')} / {seed_range(ar, 'abstain_unread')} of "
                                 f"{seed_range(ar, 'gold_seen')}}}"]) + " \\\\")
        tu, tr = v["arm"]["T3 reads"]["per_seed"], v["reference"]["T3 reads"]["per_seed"]
        lines.append(" & ".join([abl_label(gname, g), abl_model(g), "T3",
                                 f"\\multicolumn{{4}}{{l}}{{all read {seed_range(tu, 'all_read')} / {seed_range(tr, 'all_read')}; "
                                 f"one section reread {seed_range(tu, 'one_section_reread')} / "
                                 f"{seed_range(tr, 'one_section_reread')} (of {tu[0]['n']})}}"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def abl_a5_table(abl, summary):
    b = abl["main"]["a5_bound"]
    lines = ["\\begin{tabular}{lccc}", "\\toprule", "Model & Failed & With invalid step & Share \\\\", "\\midrule"]
    fam = {m: (summary["models"][m]["family"], summary["models"][m]["params"]) for m in summary["models"]}
    for m, v in sorted(b["m3_seed0"].items(), key=lambda kv: fam.get(kv[0], ("", 0))):
        lines.append(f"{short(m)} & {v['failed']} & {v['with_invalid']} & {num(v['share'])} \\\\")
    lines.append("\\midrule")
    for gname, v in sorted(b["a5_runs"].items()):
        lines.append(f"{short(gname.replace('A5-', '').replace(' (constrained)', ''))}, constrained & {v['failed']} & "
                     f"{v['with_invalid']} & {num(v['share'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def main(argv):
    t42, seeds, frontier = flag(argv, "--t42"), flag(argv, "--seeds"), flag(argv, "--frontier")
    taxonomy, abl, hybrid = flag(argv, "--taxonomy"), flag(argv, "--abl"), flag(argv, "--hybrid")
    baselines, reliability = flag(argv, "--baselines"), flag(argv, "--reliability")
    opts = ("--t42", "--seeds", "--frontier", "--taxonomy", "--abl", "--hybrid", "--baselines", "--reliability")
    argv = [a for i, a in enumerate(argv) if a not in opts and (i == 0 or argv[i - 1] not in opts)]
    if len(argv) != 3:
        print(__doc__)
        return 2
    summary = json.load(open(argv[1]))
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with_lab = all("lab" in m for m in summary["models"].values())
    (out / "main_results.tex").write_text(f"% Generated by scripts/paper_tables.py from {argv[1]}. Do not edit.\n"
                                          + (ext_table(summary) if with_lab else main_table(summary)))
    (out / "other_metrics.tex").write_text(
        f"% Generated by scripts/paper_tables.py from {argv[1]}. Do not edit.\n" + other_table(summary))
    print(f"main_results.tex, other_metrics.tex: {len(summary['models'])} models")
    head = lambda src: f"% Generated by scripts/paper_tables.py from {src}. Do not edit.\n"  # noqa: E731
    if "marks" in summary:
        rel = json.load(open(reliability)) if reliability else None
        src = argv[1] + (f" and {reliability}" if reliability else "")
        (out / "reliability.tex").write_text(head(src) + reliability_table(summary, rel))
        (out / "seed_flips.tex").write_text(head(argv[1]) + seed_flip_table(summary))
        print(f"reliability.tex, seed_flips.tex: {len(summary['marks'])} models")
    if t42:
        st = json.load(open(t42))
        (out / "transfer.tex").write_text(head(t42) + transfer_table(st))
        (out / "paging.tex").write_text(head(t42) + paging_table(st))
        print(f"transfer.tex, paging.tex: {len(st['models'])} models; ceiling {'in' if st.get('ceiling') else 'not run'}")
    if frontier:
        (out / "frontier.tex").write_text(head(frontier) + frontier_table(json.load(open(frontier)), summary))
        print("frontier.tex")
    if hybrid:   # the knees come from the frontier summary
        knees = json.load(open(frontier))["knees"]["all"]
        (out / "hybrid.tex").write_text(head(hybrid) + hybrid_table(json.load(open(hybrid)), [knees[k] for k in sorted(knees)]))
        print("hybrid.tex")
    if baselines:
        b = json.load(open(baselines))
        (out / "baselines.tex").write_text(head(baselines) + baselines_table(b))
        (out / "b1.tex").write_text(head(baselines) + b1_table(b))
        print("baselines.tex, b1.tex")
    if taxonomy:
        (out / "taxonomy.tex").write_text(head(taxonomy) + taxonomy_table(json.load(open(taxonomy)), summary))
        print("taxonomy.tex")
    if abl:
        a = json.load(open(abl))
        (out / "ablations.tex").write_text(head(abl) + abl_table(a))
        (out / "ablations_t42.tex").write_text(head(abl) + abl_t42_table(a))
        runs = [json.loads(x) for x in open(Path(abl).with_name("runs.jsonl"), encoding="utf-8") if x.strip()]
        (out / "ablation_setup.tex").write_text(head(abl) + abl_setup_table(runs))
        (out / "ablation_a1.tex").write_text(head(abl) + abl_a1_table(a))
        (out / "ablation_a3.tex").write_text(head(abl) + abl_a3_table(a))
        (out / "ablation_a5.tex").write_text(head(abl) + abl_a5_table(a, summary))
        print(f"ablations.tex, ablations_t42.tex: {len(a['main']['groups'])} + {len(a['t42']['groups'])} groups")
    if seeds:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent))
        from m4_analysis import ALL_PARAMS
        rows = [dict(json.loads(line), params=ALL_PARAMS[json.loads(line)["model_id"]])
                for line in open(seeds, encoding="utf-8") if line.strip()]
        (out / "seeds.tex").write_text(head(seeds) + seeds_table(rows))
        print(f"seeds.tex: {len(rows)} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
