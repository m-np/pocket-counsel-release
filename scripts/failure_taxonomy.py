#!/usr/bin/env python3
"""Failure taxonomy per model size (docs/paper-skeleton-v0.md, error analysis; descriptive).

Usage (local, no GPU; M3 logs in $PC_DATA/runs/m3):
    python3 -I scripts/failure_taxonomy.py

Reads results/m3/runs.jsonl (all 51 jobs: 17 models x 3 seeds), the frozen test items, and
each job's step logs. Writes results/errors/summary.json and results/errors/report.md.

Each failed test item (success_recovered false; T2 to T5 with the paraphrased T2 subset,
479 items) gets exactly one cause: the first rule below that applies. The rules were written
on 2026-11-22, before any count was computed (docs/decisions.md).

1. bad format: no accepted final call, and at least one step failed to parse or broke the
   tool schema (valid is false).
2. step-limit loop: no accepted final call; every step was valid (the run used its steps
   without ending, or hit the context budget).
3. false answer: the item must be abstained on (gold action abstain), and the run answered.
4. over-abstain: the item is answerable, and the run abstained.
   From here on the run answered an answerable item.
5. wrong section: the answer cites none of the required sections.
6. missing hop: it cites some but not all required sections (only possible with 2 or more).
7. wrong tool: it cites a section that it never opened with read_section (it answered
   from the search hits instead of reading).
8. wrong value: the claims do not match the gold claims (scoring.check_answer).
9. unsupported claim: a claim's value is in none of the cited sections.

An item that fails none of these would be a scoring gap; the script counts it as "other"
(expected 0). Per model: the seed mean of each cause's share of all 479 items (the shares
and the success rate sum to 1), and the same per task type. "First to fall" per family:
for each cause, the smallest size whose share is at most half that of the family's smallest
model (descriptive; no interval).
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_analysis as M  # noqa: E402
from m3_runner import run_id, test_items  # noqa: E402
from scoring import (check_answer, evidence_recall, final_call, read_before_cite, success_recovered,  # noqa: E402
                     support_texts, unsupported_claims)

CAUSES = ["bad format", "step-limit loop", "false answer", "over-abstain", "wrong section", "missing hop",
          "wrong tool", "wrong value", "unsupported claim", "other"]
TYPES = ["T2", "T2 para", "T3", "T4", "T5"]
OUT = M.ROOT / "results" / "errors"


def cause(traj, gold, texts):
    """None if the item passes (success_recovered), else its failure cause."""
    if success_recovered(traj, gold, texts):
        return None
    call = final_call(traj)
    if call is None:
        return "bad format" if any(not s["valid"] for s in traj) else "step-limit loop"
    answered = call["name"] == "answer_with_citations"
    if gold["action"] == "abstain":
        return "false answer" if answered else "other"
    if not answered:
        return "over-abstain"
    args = call["arguments"]
    recall = evidence_recall(args["citations"], gold)
    if recall == 0:
        return "wrong section"
    if recall < 1:
        return "missing hop"
    if not read_before_cite(traj, args["citations"]):
        return "wrong tool"
    if not check_answer(args["claims"], gold):
        return "wrong value"
    if unsupported_claims(args["claims"], args["citations"], texts):
        return "unsupported claim"
    return "other"


def shares(causes, kinds):
    """{cause: share of items} overall and per type, for one job (causes: list, None = pass)."""
    n = len(causes)
    out = {"all": {c: sum(x == c for x in causes) / n for c in CAUSES}}
    out["all"]["pass"] = sum(x is None for x in causes) / n
    for t in TYPES:
        idx = [i for i, k in enumerate(kinds) if k == t]
        out[t] = {c: sum(causes[i] == c for i in idx) / len(idx) for c in CAUSES}
        out[t]["pass"] = sum(causes[i] is None for i in idx) / len(idx)
    return out


def seed_mean(per_job):
    keys = per_job[0]
    return {g: {c: float(np.mean([j[g][c] for j in per_job])) for c in keys[g]} for g in keys}


def first_to_fall(models, per_model):
    """{cause: smallest model whose share is at most half the smallest model's, or None}."""
    out = {}
    base = per_model[models[0]]["all"]
    for c in CAUSES:
        if base[c] == 0:
            out[c] = None
            continue
        out[c] = next((m for m in models[1:] if per_model[m]["all"][c] <= base[c] / 2), None)
    return out


def analyse(pc):
    pc = Path(pc)
    manifest = json.load(open(M.ROOT / "eval" / "test_manifest_v0.json"))
    items = test_items(pc / "items", manifest)
    kinds = [M.kind(it) for it in items]
    texts = support_texts(F_load(pc / "sections" / "sections_v0.jsonl"))
    rows = F_load(M.ROOT / "results" / "m3" / "runs.jsonl")
    by_model = defaultdict(list)
    for r in rows:
        trajs = defaultdict(list)
        for s in F_load(pc / "runs" / "m3" / f"{run_id(r['job'])}.steps.jsonl"):
            trajs[s["item_id"]].append(s)
        causes = [cause(sorted(trajs[it["item_id"]], key=lambda s: s["step"]), it["gold"], texts) for it in items]
        by_model[r["model_id"]].append(shares(causes, kinds))
    models = sorted(by_model, key=lambda m: (M.FAMILY[m], M.ALL_PARAMS[m]))
    per_model = {m: seed_mean(by_model[m]) for m in models}
    fams = defaultdict(list)
    for m in models:
        fams[M.FAMILY[m]].append(m)
    return {"items": len(items), "causes": CAUSES,
            "models": {m: {"family": M.FAMILY[m], "params": M.ALL_PARAMS[m], "seeds": len(by_model[m]),
                           "shares": per_model[m]} for m in models},
            "first_to_fall": {f: first_to_fall(ms, per_model) for f, ms in fams.items()}}


def F_load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def report(s):
    cs = [c for c in CAUSES if c != "other"]
    L = ["# Failure taxonomy (generated by scripts/failure_taxonomy.py)", "",
         f"Share of all {s['items']} test items (T2 to T5 with paraphrased T2), seed mean; one cause per failed "
         "item, first rule that applies (see the script). Pass + causes = 1.", "",
         "| Model | Size | Pass | " + " | ".join(cs) + " | other |", "|---|---|---|" + "---|" * (len(cs) + 1)]
    for m, v in s["models"].items():
        a = v["shares"]["all"]
        L.append(f"| {M.short(m)} | {v['params'] / 1e9:.2f}B | {a['pass']:.2f} | " +
                 " | ".join(f"{a[c]:.3f}" for c in cs) + f" | {a['other']:.3f} |")
    L += ["", "## First to fall (smallest size with at most half the smallest model's share)", ""]
    for f, v in s["first_to_fall"].items():
        L.append(f"- {f}: " + "; ".join(f"{c}: {M.short(m) if m else '-'}" for c, m in v.items() if c != "other"))
    L += ["", "## Per type (share of the type's items)", ""]
    for t in TYPES:
        L += [f"### {t}", "", "| Model | Pass | " + " | ".join(cs) + " |", "|---|---|" + "---|" * len(cs)]
        for m, v in s["models"].items():
            a = v["shares"][t]
            L.append(f"| {M.short(m)} | {a['pass']:.2f} | " + " | ".join(f"{a[c]:.3f}" for c in cs) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv):
    pc = os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data"))
    s = analyse(pc)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    (OUT / "report.md").write_text(report(s), encoding="utf-8")
    print(report(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
