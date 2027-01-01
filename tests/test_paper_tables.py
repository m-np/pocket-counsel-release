import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_tables import OTHER_COLS, main_table, other_table, size, tex  # noqa: E402


def model(family, params, score):
    return {"family": family, "params": params,
            "point": {"score": score, "T1": 0.9, "T2": 0.8, "T3": 1.0, "T4": 0.25, "T5": 0.5,
                      "citation support": 0.99},
            "ci95": {"score": [score - 0.05, score + 0.05]}}


def test_size_labels():
    assert size(140248512) == "140M" and size(1554863488) == "1.6B" and size(521411104) == "521M"
    assert size(999885952) == "1.0B"


def test_tex_escapes():
    assert tex("a_b & 5%") == "a\\_b \\& 5\\%"


def test_main_table_groups_by_family_and_sorts_by_size():
    s = {"models": {"org/B-3B": model("Fam_B", 3e9, 0.874), "org/A-1B": model("FamA", 1e9, 0.7),
                    "org/A-140M": model("FamA", 140e6, 0.612)}}
    t = main_table(s).splitlines()
    rows = [line for line in t if line.endswith("\\\\")][1:]
    assert rows[0].startswith("FamA & A-140M & 140M & 0.612 [0.562, 0.662]")
    assert rows[1].startswith(" & A-1B & 1.0B")
    assert rows[2].startswith("Fam\\_B & B-3B")
    assert t.count("\\midrule") == 2 and t[-1] == "\\end{tabular}"


def test_other_table_one_row_per_model_and_dash_for_missing():
    m = model("FamA", 1e9, 0.7)
    m["point"].update({"answer correct": 0.786, "mean steps": 3.49})
    t = other_table({"models": {"org/A-1B-Instruct": m}}).splitlines()
    row = [line for line in t if line.startswith("A-1B")][0]
    cells = row.rstrip(" \\").split(" & ")
    assert len(cells) == len(OTHER_COLS) + 1 and cells[1] == "0.79" and cells[-1] == "3.49" and cells[2] == "--"


def _t42_summary(ceiling=None):
    m = {"family": "F", "lab": "L", "params": 5e8,
         "main": {"score": 0.8}, "t42": {"score": 0.6, "T2": 0.7, "T3": 0.5, "T4": 0.3, "T5": 0.9},
         "t42_ci95": {"score": [0.55, 0.65]}}
    return {"models": {"org/M-0.5B-Instruct": m},
            "x1": {"org/M-0.5B-Instruct": {"ratio": 0.75, "ci95": [0.7, 0.8]}},
            "x1c": {"org/M-0.5B-Instruct": {"ratio": 0.987}},
            "x6": {"org/M-0.5B-Instruct": {"gold_found": 0.97}},
            "post_hoc_paging": {"t42_counts": {"T2": {"page 1": 3, "later page": 2}, "T3": {"page 1": 1, "later page": 1}},
                                "t42": {"org/M-0.5B-Instruct": {"T2": {"page 1": {"success": 0.9}},
                                                                "T3": {"later page": {"success": 0.2}}}}},
            "ceiling": ceiling}


def test_transfer_table_rows_and_ceiling():
    import paper_tables as P
    t = P.transfer_table(_t42_summary())
    row = [line for line in t.splitlines() if line.startswith("M-0.5B")][0]
    assert row == "M-0.5B & 0.800 & 0.600 [0.55, 0.65] & 0.75 [0.70, 0.80] & 0.70 & 0.50 & 0.30 & 0.90 & 0.987 & 0.97 \\\\"
    assert "gpt-6.1-sol" not in t
    t2 = P.transfer_table(_t42_summary({"score": 0.95, "types": {"T2": 1.0, "T3": 0.9, "T4": 0.9, "T5": 1.0}}))
    assert "gpt-6.1-sol (gold given) & -- & 0.950 & -- & 1.00 & 0.90 & 0.90 & 1.00 & -- & -- \\\\" in t2


def test_paging_table_missing_cells():
    import paper_tables as P
    t = P.paging_table(_t42_summary())
    assert "T2 p.~1 ($n$=3) & T2 later ($n$=2)" in t
    assert "M-0.5B & 0.90 & -- & -- & 0.20 \\\\" in t


def test_flags_removed_from_argv(tmp_path, monkeypatch):
    import json
    import paper_tables as P
    calls = {}
    monkeypatch.setattr(P, "main_table", lambda s: "m\n")
    monkeypatch.setattr(P, "other_table", lambda s: "o\n")
    monkeypatch.setattr(P, "transfer_table", lambda s: calls.setdefault("t", "t\n"))
    monkeypatch.setattr(P, "paging_table", lambda s: "p\n")
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"models": {}}))
    assert P.main(["x", str(f), str(tmp_path / "out"), "--t42", str(f)]) == 0
    assert (tmp_path / "out" / "transfer.tex").exists() and not (tmp_path / "out" / "ext_results.tex").exists()


def test_reliability_table_marks_and_seed_consistency():
    import paper_tables as P
    mk = {t: {"rec_lower": v, "A": v >= 0.7, "Y": t != "T4"} for t, v in [("T2", 0.87), ("T3", 0.9), ("T4", 0.39), ("T5", 0.94)]}
    mk["T3"]["Y"] = False
    s = {"models": {"org/F-3B-Instruct": {**model("Falcon-H1", 3e9, 0.87), "lab": "TII"}},
         "marks": {"org/F-3B-Instruct": {"types": mk}},
         "seed_consistency": {"org/F-3B-Instruct": {"T4": {"all": 0.46, "some": 0.28, "none": 0.26}}}}
    row = [line for line in P.reliability_table(s).splitlines() if line.startswith("F-3B")][0]
    assert row == ("F-3B & 3.0B & 0.87\\,\\checkmark & 0.90\\textsuperscript{Y} & 0.39\\textsuperscript{AY} & 0.94\\,\\checkmark"
                   " & 0.46 & 0.28 & 0.26 \\\\")


def test_main_uses_lab_table_and_writes_reliability(tmp_path):
    import json
    import paper_tables as P
    m = {**model("FamA", 1e9, 0.7), "lab": "LabA"}
    m["point"].update({k: 0.5 for k, _ in OTHER_COLS})
    mk = {t: {"rec_lower": 0.5, "A": False, "Y": True} for t in ("T2", "T3", "T4", "T5")}
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"models": {"org/A-1B": m}, "marks": {"org/A-1B": {"types": mk}},
                             "seed_consistency": {"org/A-1B": {t: {"all": 0.1, "some": 0.2, "none": 0.7} for t in mk}}}))
    assert P.main(["x", str(f), str(tmp_path / "out")]) == 0
    assert "LabA & A-1B" in (tmp_path / "out" / "main_results.tex").read_text()
    assert (tmp_path / "out" / "reliability.tex").exists()
    assert "A-1B & 1.0B & 0.20 & 0.20 & 0.20 & 0.20 \\\\" in (tmp_path / "out" / "seed_flips.tex").read_text()


def test_frontier_table_bold_when_cheaper_and_dagger_on_knee():
    import paper_tables as P
    s = {"models": {"org/F-3B-Instruct": model("Falcon-H1", 3e9, 0.87), "org/F-1B-Instruct": model("Falcon-H1", 1e9, 0.8)}}
    h = lambda c: {"usd_per_solved": {"0.1": 0.05, "0.5": 0.01, "1.0": 0.005},  # noqa: E731
                   "cheaper": {"0.1": False, "0.5": c, "1.0": True}, "break_even_utilization": 0.476}
    x = {"point": 0.9, "ci95": [0.86, 0.95]}
    f = {"frontier": {"model": "gpt-6.1-sol", "usd_per_solved": 0.0105},
         "x": {"all": {m: x for m in s["models"]}, "closed-book fail": {m: x for m in s["models"]}},
         "h4": {"org/F-3B-Instruct": h(False), "org/F-1B-Instruct": h(True)},
         "knees": {"all": {"Falcon-H1": "org/F-3B-Instruct"}}}
    lines = P.frontier_table(f, s).splitlines()
    assert lines[4].startswith("gpt-6.1-sol & -- & 1 & 1 & 0.0105 & 0.0105 & 0.0105 & --")
    rows = [line for line in lines if line.startswith("F-")]
    assert rows[0] == ("F-1B & 1.0B & 0.90 [0.86, 0.95] & 0.90 [0.86, 0.95] & 0.0500 & \\textbf{0.0100} & "
                       "\\textbf{0.0050} & 48\\% \\\\")
    assert rows[1].startswith("F-3B$^\\dagger$ & 3.0B") and "& 0.0100 &" in rows[1]


def test_taxonomy_table_percent_and_drops_all_zero_causes():
    import paper_tables as P
    s = {"models": {"org/F-3B-Instruct": model("Falcon-H1", 3e9, 0.87), "org/F-1B-Instruct": model("Falcon-H1", 1e9, 0.8)}}
    causes = ["bad format", "wrong value", "unsupported claim"]
    sh = lambda p, f, v: {"all": {"pass": p, "bad format": f, "wrong value": v, "unsupported claim": 0.0}}  # noqa: E731
    t = {"causes": causes, "models": {"org/F-3B-Instruct": {"shares": sh(0.9, 0.0, 0.1)},
                                       "org/F-1B-Instruct": {"shares": sh(0.8, 0.05, 0.15)}}}
    lines = P.taxonomy_table(t, s).splitlines()
    assert lines[2] == "Model & Size & Pass & Format & Wrong val. \\\\"
    assert lines[4] == "F-1B & 1.0B & 80.0 & 5.0 & 15.0 \\\\"
    assert lines[5] == "F-3B & 3.0B & 90.0 & 0.0 & 10.0 \\\\"


def _abl_group(arm, model, seeds, differs=False, ref_model=None):
    d = {"point": 0.05, "ci95": [0.01, 0.09], "differs": differs}
    keys = ["T2", "T2 para", "T3", "T4", "T5", "T2 later page", "T3 later page"]
    return {"arm": arm, "model": model, "reference_model": ref_model, "seeds": seeds,
            "point": {"score": 0.8, "T2 later page": 0.7, "T3 later page": 0.6},
            "reference": {"score": 0.75, "T2 later page": 0.4, "T3 later page": 0.3},
            "ratio": {"point": 1.07, "ci95": [1.01, 1.12], "differs": differs},
            "diff": {k: dict(d) for k in keys}}


def test_abl_table_orders_arms_labels_and_marks():
    import paper_tables as P
    groups = {"A4-full-MobileLLM-R1-140M": _abl_group("A4", "facebook/MobileLLM-R1-140M", [0, 1, 2]),
              "A1-Falcon-H1-1.5B-Instruct-n2000": _abl_group("A1", "tiiuae/Falcon-H1-1.5B-Instruct", [0, 1, 2], True),
              "A2-Falcon-H1-1.5B-Base": _abl_group("A2", "tiiuae/Falcon-H1-1.5B-Base", [0],
                                                   ref_model="tiiuae/Falcon-H1-1.5B-Instruct")}
    groups["A4-full-MobileLLM-R1-140M"]["diff"]["T2 para"]["point"] = float("nan")
    t = P.abl_table({"main": {"groups": groups}})
    rows = [r for r in t.splitlines() if r.endswith("\\\\") and not r.startswith("Ablation")]
    assert [r.split(" & ")[0] for r in rows] == ["Data 2,000", "Base ckpt.", "Full FT"]
    assert rows[0].split(" & ")[5] == "1.07 [1.01, 1.12]$^*$" and "+0.05$^*$" in rows[0]
    assert rows[1].split(" & ")[1] == "Falcon-H1-1.5B"          # base row named after its reference
    assert rows[2].split(" & ")[7] == "--"                       # NaN difference
    assert t.count("\\midrule") == 3                              # header + one per arm change


def test_abl_t42_table_later_page_cells():
    import paper_tables as P
    g = _abl_group("P1-page16k", "Qwen/Qwen2.5-3B-Instruct", [0], True)
    row = [r for r in P.abl_t42_table({"t42": {"groups": {"P1-page16k-Qwen2.5-3B-Instruct": g}}}).splitlines()
           if r.startswith("16k")][0]
    assert row.split(" & ")[6:] == ["0.70 vs 0.40$^*$", "0.60 vs 0.30$^*$ \\\\"]


def test_abl_setup_table_groups_seeds_and_totals_hours():
    import paper_tables as P
    run = lambda job, kind, h, **s: {"job": job, "arm": job.split("-")[0] if kind != "lr" else "A4", "kind": kind,  # noqa: E731
                                     "model_id": "facebook/MobileLLM-R1-140M", "settings": s, "gpu_hours": h}
    rows = [run(f"A4-r4-MobileLLM-R1-140M-s{i}", "train", {"train": 1.0, "eval": 0.5}, rank=4, lr=2e-4)
            for i in range(3)] + [run("lr-A4-full-MobileLLM-R1-140M-1e-05-s0", "lr", {"train": 0.25})]
    t = P.abl_setup_table(rows)
    body = [r for r in t.splitlines() if r.startswith("LoRA")]
    assert body == ["LoRA r4 & MobileLLM-R1-140M & LoRA rank 4 & $2\\times10^{-4}$ & 3 & 1.00 & 0.50 \\\\"]
    assert "Total GPU-hours of recorded runs: 5 (0 of them" in t


def test_seed_range():
    import paper_tables as P
    assert P.seed_range([{"x": 3}, {"x": 3}], "x") == "3"
    assert P.seed_range([{"x": 5}, {"x": 2}, {"x": 4}], "x") == "2--5"


def test_hybrid_table_bold_when_cheaper_than_frontier():
    import paper_tables as P
    x = {"escalated": 0.15, "score": 0.934, "score_ci95": [0.9, 0.96], "minus": {"random": {"point": 0.06, "ci95": [0.03, 0.08]}},
         "by_type": {"T4": 0.78, "T2 para": 0.2}, "usd_per_solved": {"0.5": 0.0142, "1.0": 0.0081}}
    h = {"frontier": {"usd_per_solved": 0.0105},
         "models": {"org/F-3B": {"small": {"score": 0.86, "usd_per_solved": {"0.5": 0.0045, "1.0": 0.0023}}, "policies": {"disagree": x}}}}
    t = P.hybrid_table(h, ["org/F-3B"])
    assert " & disagree & 0.15 & 0.934 [0.90, 0.96] & 0.06 [0.03, 0.08] & 0.78 & 0.20 & 0.0142 & \\textbf{0.0081} " in t
