#!/usr/bin/env python3
"""Review item B2 (2026-12-06, post hoc): T3 success by chapter scope and by answer page.

Usage (local, no GPU; logs in $PC_DATA/runs):
    python3 -I scripts/t3_strata.py [OUT.json]

Title 42 T3 items mostly compare sections of two chapters; main-test T3 items compare sections
of one chapter. This splits the T3 items of both tests by scope (same or cross chapter) and by
answer page (t42_analysis.answer_page), so the page effect can be read inside each scope.
Success is success_recovered, pooled over the models of at least 1.5B (as tab:paging) and all 17.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_analysis as M  # noqa: E402
import t42_analysis as T  # noqa: E402

PAGES = ("page 1", "later page", "not found")
MIN_PARAMS = 1.5e9


def scope(item, unit_of):
    return "same" if len({unit_of[s] for s in item["gold"]["required"]}) == 1 else "cross"


def strata(items, rec, jobs, unit_of, texts):
    """{scope: {page: {items, runs, success, all_fail}}} over the T3 items; rec is jobs x items."""
    key = [(scope(it, unit_of), T.answer_page(it, texts)) if it["type"] == "T3" else None for it in items]
    out = {}
    for sc in ("same", "cross"):
        out[sc] = {}
        for pg in PAGES:
            idx = [i for i, k in enumerate(key) if k == (sc, pg)]
            if idx:
                r = np.asarray(rec)[np.ix_(jobs, idx)].astype(float)
                out[sc][pg] = {"items": len(idx), "runs": len(jobs), "success": float(r.mean()),
                               "items_failed_in_all_runs": int((r.sum(axis=0) == 0).sum()),
                               "item_success": [round(float(x), 3) for x in r.mean(axis=0)]}
    return out


def main(argv):
    out_path = Path(argv[1]) if len(argv) > 1 else T.RESULTS / "t3_strata.json"
    pc = os.environ.get("PC_DATA", str(M.ROOT.parent / "pocket-counsel-data"))
    main_d, t42_d, _ = T.load_all(pc, 1)
    res = {"min_params_large": MIN_PARAMS}
    for name, d, path in (("main", main_d, Path(pc) / "sections" / "sections_v0.jsonl"),
                          ("t42", t42_d, Path(pc) / T.T42_SECTIONS)):
        rows = T.load_jsonl(path)
        texts, units = {r["section_id"]: r["text"] for r in rows}, {r["section_id"]: r["unit_id"] for r in rows}
        large = [m for m in d.models if M.ALL_PARAMS[m] >= MIN_PARAMS]
        res[name] = {"large_models": large}
        for pool, ms in (("large", large), ("all", d.models)):
            res[name][pool] = strata(d.items, d.rec, [j for m in ms for j in d.jobs_of[m]], units, texts)
    out_path.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for name in ("main", "t42"):
        for pool in ("large", "all"):
            for sc, pgs in res[name][pool].items():
                for pg, v in pgs.items():
                    print(f"{name:5}{pool:6}{sc:6}{pg:11} items {v['items']:3} runs {v['runs']} success {v['success']:.3f}"
                          f" failed in all runs {v['items_failed_in_all_runs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
