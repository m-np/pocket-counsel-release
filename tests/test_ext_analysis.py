import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m4_analysis as M  # noqa: E402
from ext_analysis import analyse, report, shared_loso  # noqa: E402


def test_family_names_cover_every_model():
    assert {M.family(m) for m in M.ALL_PARAMS} == {"MobileLLM-R1", "Falcon-H1", "SmolLM2", "Qwen2.5", "Gemma 3"}
    with pytest.raises(KeyError):
        M.family("org/Other-1B")


def test_shared_fit_is_exact_for_a_shared_slope():
    pts = [(f, x, a + 0.05 * x) for f, a in (("A", 0.1), ("B", -0.2)) for x in (18.0, 19.0, 20.0)]
    assert shared_loso(pts, "log-linear") < 1e-20
    assert shared_loso(pts, "saturating") > 0
    sat = [(f, x, 1 - math.exp(a - 0.3 * x)) for f, a in (("A", 5.0), ("B", 5.5)) for x in (18.0, 19.0, 20.0)]
    assert shared_loso(sat, "saturating") < 1e-20 < shared_loso(sat, "log-linear")
    with pytest.raises(ValueError):
        shared_loso([("A", 1.0, 0.5), ("A", 2.0, 0.6), ("B", 1.0, 0.5)], "log-linear")


MODELS = ["facebook/MobileLLM-R1-140M", "facebook/MobileLLM-R1-360M", "facebook/MobileLLM-R1-950M",
          "tiiuae/Falcon-H1-1.5B-Instruct", "tiiuae/Falcon-H1-3B-Instruct", "tiiuae/Falcon-H1-7B-Instruct",
          "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
          "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
          "Qwen/Qwen2.5-3B-Instruct", "google/gemma-3-270m-it", "google/gemma-3-1b-it", "google/gemma-3-4b-it"]


def toy():
    """Five families, three sizes each, two seeds; success rises with size inside a family."""
    units = [f"u{i}" for i in range(6)]
    items = [{"item_id": f"{t}-{u}", "type": t, "template_id": "x", "unit_id": u, "held_out_template": u == "u0"}
             for t in ("T2", "T3", "T4", "T5") for u in units]
    t1 = [{"item_id": f"T1-{u}", "type": "T1", "unit_id": u} for u in units]
    rows, per_job = [], []
    for m in MODELS:
        rank = sorted((x for x in MODELS if M.FAMILY[x] == M.FAMILY[m]), key=M.ALL_PARAMS.get).index(m)
        for s in (0, 1):
            rows.append({"model_id": m, "seed": s})
            per_job.append({it["item_id"]: {"rec": int(int(it["unit_id"][1]) < 3 + rank), "strict": 1, "claims": 1,
                                             "unsup": 0} for it in items})
    return M.Data(rows, items, t1, per_job, [{it["item_id"]: 1 for it in t1} for _ in rows])


def test_analyse_structure_and_majority_rules():
    s = analyse(toy(), draws=50)
    assert s["provisional"] and set(s["missing_models"]) == {"tiiuae/Falcon-H1-0.5B-Instruct",
                                                             "Qwen/Qwen2.5-7B-Instruct"}
    assert len(s["e1"]["per_family"]) == 5 and set(s["e1"]["shared_loso_mse"]) == {"log-linear", "saturating"}
    assert s["e1"]["supported"] == (s["e1"]["shared_saturating_better"]
                                    and s["e1"]["families_saturating_better"] >= 3)
    assert set(s["e2"]["Falcon-H1"]) == {"largest", "vs 3B"} and set(s["e2"]["Qwen2.5"]) == {"largest"}
    assert list(s["e2"]["Falcon-H1"]["vs 3B"]["score"]["ratio_ci95"])[-1] == "tiiuae/Falcon-H1-3B-Instruct"
    # T1 and citation support are 1 everywhere: both knees at the smallest size, a tie, so T1 is not first
    e3 = s["e3"]["per_family"]["Qwen2.5"]
    assert e3["knees"]["T1"] == e3["knees"]["citation support"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert not any(v["t1_first"] for v in s["e3"]["per_family"].values()) and not s["e3"]["supported"]
    assert set(s["e4"]) == set(MODELS) & {"HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
                                         "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
                                         "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
                                         "google/gemma-3-270m-it", "google/gemma-3-1b-it"}
    assert s["models"]["google/gemma-3-4b-it"]["lab"] == "Google"
    assert "PROVISIONAL" in report(s) and "E3 supported: False" in report(s)
    assert np.isclose(s["models"]["facebook/MobileLLM-R1-950M"]["point"]["T2"], 5 / 6)
