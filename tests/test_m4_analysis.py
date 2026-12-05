import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m4_analysis import Data, bootstrap, interval, item_record, kind, knee, loso, measures, predict  # noqa: E402

TEXTS = {"18 USC 1": "shall be imprisoned not more than 5 years"}


def step(n, call, result):
    return {"step": n, "valid": True, "parsed_call": call, "tool_result": result}


def answer(claims, cites):
    return {"name": "answer_with_citations", "arguments": {"claims": claims, "citations": cites}}


READ = step(1, {"name": "read_section", "arguments": {"section_id": "18 USC 1"}},
            {"tool": "read_section", "section_id": "18 USC 1"})


def test_kind():
    assert kind({"type": "T2", "template_id": "t2.para"}) == "T2 para"
    assert kind({"type": "T2", "template_id": "t2.prison.1"}) == "T2"


def test_item_record_counts_unsupported_claims():
    gold = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"],
            "optional": []}
    ok = [READ, step(2, answer([{"slot": "max_prison_years", "value": 5}], ["18 USC 1"]), {"accepted": True})]
    bad = [READ, step(2, answer([{"slot": "max_prison_years", "value": 7}], ["18 USC 1"]), {"accepted": True})]
    core = lambda r: {k: r[k] for k in ("rec", "strict", "claims", "unsup")}  # noqa: E731
    assert core(item_record({"gold": gold}, ok, TEXTS)) == {"rec": 1, "strict": 1, "claims": 1, "unsup": 0}
    assert core(item_record({"gold": gold}, bad, TEXTS)) == {"rec": 0, "strict": 0, "claims": 1, "unsup": 1}


def test_near_miss_minimum_zero_is_not_unsupported():
    gold = {"action": "abstain", "read_first": ["18 USC 1"]}
    zero = [READ, step(2, answer([{"slot": "min_prison_years", "value": 0}], ["18 USC 1"]), {"accepted": True})]
    one = [READ, step(2, answer([{"slot": "min_prison_years", "value": 1}], ["18 USC 1"]), {"accepted": True})]
    r = item_record({"gold": gold}, zero, TEXTS)
    assert (r["rec"], r["strict"], r["claims"], r["unsup"]) == (1, 1, 0, 0)
    assert r["x"]["false-answer rate"] == (0, 1)        # a passing near-miss answer is not a false answer
    assert item_record({"gold": gold}, one, TEXTS)["unsup"] == 1


def toy(rec_by_model, units=("u1", "u2", "u3", "u4")):
    """Two models in one family, 2 seeds each; items: one per (type, unit)."""
    items, per_job, rows = [], [], []
    for t in ("T2", "T3", "T4", "T5"):
        for u in units:
            items.append({"item_id": f"{t}-{u}", "type": t, "template_id": "x", "unit_id": u})
    t1 = [{"item_id": f"T1-{u}", "type": "T1", "unit_id": u} for u in units]
    for m, rec in rec_by_model.items():
        for s in (0, 1):
            rows.append({"model_id": m, "seed": s})
            per_job.append({it["item_id"]: {"rec": rec, "strict": rec, "claims": 1, "unsup": 0} for it in items})
    return Data(rows, items, t1, per_job, [{it["item_id"]: 1 for it in t1} for _ in rows])


def test_measures_equal_type_weight_and_t1():
    d = toy({"facebook/MobileLLM-R1-140M": 1, "facebook/MobileLLM-R1-950M": 1})
    d.rec[0, d.kind == "T4"] = 0          # seed 0 of 140M fails all T4
    m = measures(d, d.jobs_of["facebook/MobileLLM-R1-140M"], np.ones(16), np.ones(4))
    assert m["T4"] == 0.5 and math.isclose(m["score"], (1 + 1 + 0.5 + 1) / 4) and m["T1"] == 1
    assert m["citation support"] == 1


def test_knee_and_bootstrap_paired():
    d = toy({"facebook/MobileLLM-R1-140M": 1, "facebook/MobileLLM-R1-950M": 1})
    boot = bootstrap(d, 50)
    k, ratios = knee(["facebook/MobileLLM-R1-140M", "facebook/MobileLLM-R1-950M"], boot, "score")
    assert k == "facebook/MobileLLM-R1-140M" and ratios["facebook/MobileLLM-R1-140M"] == [1.0, 1.0]
    d = toy({"facebook/MobileLLM-R1-140M": 0, "facebook/MobileLLM-R1-950M": 1})
    boot = bootstrap(d, 50)
    assert knee(["facebook/MobileLLM-R1-140M", "facebook/MobileLLM-R1-950M"], boot, "score")[0] == \
        "facebook/MobileLLM-R1-950M"


def test_interval_levels():
    x = np.arange(10001) / 10000
    assert interval(x, 0.95) == pytest.approx([0.025, 0.975])
    assert interval(x, 0.975) == pytest.approx([0.0125, 0.9875])


def test_curves():
    xs = [math.log(s) for s in (1e8, 1e9, 1e10)]
    lin = [0.5 + 0.1 * x for x in xs]
    assert loso(xs, lin, "log-linear") == pytest.approx(0, abs=1e-12)
    sat = [1 - math.exp(1 - 0.2 * x) for x in xs]
    assert loso(xs, sat, "saturating") == pytest.approx(0, abs=1e-12)
    assert loso(xs, sat, "log-linear") > 0
    assert predict([0, 1], [0.5, 0.75], 2, "saturating") == pytest.approx(0.875)


def test_other_metrics_per_item():
    from m4_analysis import other_metrics
    gold = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}],
            "required": ["18 USC 1", "18 USC 2"], "optional": []}
    bad_read = dict(READ, valid=False)
    call = answer([{"slot": "max_prison_years", "value": 5}], ["18 USC 1", "18 USC 9"])
    traj = [bad_read, READ, dict(step(3, call, {"accepted": True}), tokens={"prompt": 10, "completion": 2})]
    x = other_metrics(gold, traj, call, 0)
    assert x["answer correct"] == (1, 1) and x["evidence recall"] == (0.5, 1)
    assert x["evidence precision"] == (0.5, 1) and x["wrong-citation rate"] == (1, 2)
    assert x["invalid-call rate"] == (1, 3) and x["over-abstention"] == (0, 1)
    assert x["mean steps"] == (3, 1) and x["mean tokens"] == (12, 1)
    assert x["search bypass"] == (0.5, 1)              # 18 USC 1 read, never shown by search
    abst = {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}
    y = other_metrics(gold, [step(1, abst, {"accepted": True})], abst, 0)
    assert y["over-abstention"] == (1, 1) and y["evidence precision"] == (0.0, 0)
    z = other_metrics({"action": "abstain"}, [step(1, call, {"accepted": True})], call, 0)
    assert z["false-answer rate"] == (1, 1) and z["answer correct"] == (0, 0)


def test_measures_pool_other_metrics_over_scored_types():
    d = toy({"facebook/MobileLLM-R1-140M": 1, "facebook/MobileLLM-R1-950M": 1})
    n = len(d.items)
    d.xnum = {"answer correct": np.zeros((4, n)), "mean steps": np.full((4, n), 2.0)}
    d.xden = {"answer correct": np.ones((4, n)), "mean steps": np.ones((4, n))}
    d.xnum["answer correct"][:, d.kind == "T2"] = 1
    m = measures(d, d.jobs_of["facebook/MobileLLM-R1-140M"], np.ones(n), np.ones(4))
    assert m["answer correct"] == 0.25 and m["answer correct T2"] == 1 and m["answer correct T3"] == 0
    assert m["mean steps"] == 2 and "mean steps T2" not in m
