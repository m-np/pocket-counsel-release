import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import baseline_analysis as A  # noqa: E402
import paper_tables as P  # noqa: E402


def test_score_is_type_balanced_and_seed_mean():
    kind = np.array(["T2", "T2", "T3", "T4", "T5", "T2 para"])
    rows = np.array([[1, 0, 1, 0, 1, 1], [1, 1, 1, 0, 1, 0]], dtype=float)
    # seed 0: T2 0.5, T3 1, T4 0, T5 1 -> 0.625; seed 1: 1, 1, 0, 1 -> 0.75; T2 para is outside the score
    assert A.score(rows, kind, np.ones(6)) == (0.625 + 0.75) / 2
    assert A.per_type(rows[0], kind)["score"] == 0.625 and A.per_type(rows[0], kind)["T2 para"] == 1.0


def test_tables_render():
    pt = {k: 0.5 for k in ("T2", "T2 para", "T3", "T4", "T5", "score")}
    arm = lambda g: {"point": pt, "ci95": [0.4, 0.6], "gain": {"point": g, "ci95": [g - 0.1, g + 0.1]},  # noqa: E731
                     "valid_calls": 0.9, "cut_off": 0.0}
    model = lambda fam, n: {"family": fam, "params": n, "trained": {"point": pt, "ci95": [0.4, 0.6]},  # noqa: E731
                            "agent": arm(0.3), "rtr": arm(0.6), "best": "agent"}
    b = {"c2": {"Qwen/Qwen2.5-3B-Instruct": model("Qwen2.5", 3), "Qwen/Qwen2.5-0.5B-Instruct": model("Qwen2.5", 0.5),
                "google/gemma-3-1b-it": model("Gemma 3", 1)},
         "b1": {"models": {"Qwen/Qwen2.5-3B-Instruct": {
             g: {"eval_hours": 1.0, "solved": 300, "usd_per_solved_100": 0.002, "break_even_utilization": 0.2}
             for g in ("A6000", "A100")} | {"same_outputs": 0.97}}}}
    t = P.baselines_table(b)
    rows = [x for x in t.splitlines() if x.endswith("\\\\") and not x.startswith("Model")]
    assert len(rows) == 3 and t.count("\\midrule") == 2      # one row per model, a rule between families
    assert rows[0].startswith("gemma-3-1b") and rows[1].startswith("Qwen2.5-0.5B")    # family, then size
    assert all(r.endswith("0.30 [0.20, 0.40] \\\\") for r in rows)      # gain of the better setting only
    assert "20\\% / 20\\%" in P.b1_table(b) and "0.97" in P.b1_table(b)


def test_c2_covers_all_17_models_once():
    import m4_analysis as M
    assert sorted(A.C2_MODELS) == sorted(M.ALL_PARAMS) and set(A.C2_FIRST) <= set(A.C2_MODELS)
    assert {A.tag_of(m) for m in A.C2_FIRST} == {"baselines-a100"}
    assert sum(A.tag_of(m) == "baselines-rest" for m in A.C2_MODELS) == 13
