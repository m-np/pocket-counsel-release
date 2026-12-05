import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import abl_analysis as A  # noqa: E402
import m4_analysis as M  # noqa: E402


def test_group_of_strips_seed_only():
    assert A.group_of("A1-MobileLLM-R1-140M-n2000-s2") == "A1-MobileLLM-R1-140M-n2000"
    assert A.group_of("A4-r64-Falcon-H1-1.5B-Instruct-s0") == "A4-r64-Falcon-H1-1.5B-Instruct"


def test_reference_of_base_and_deep_is_post_trained_model():
    assert A.ref_model("tiiuae/Falcon-H1-1.5B-Deep-Instruct") == "tiiuae/Falcon-H1-1.5B-Instruct"
    assert A.ref_model("facebook/MobileLLM-R1-140M-base") == "facebook/MobileLLM-R1-140M"
    assert A.ref_model("tiiuae/Falcon-H1-3B-Instruct") == "tiiuae/Falcon-H1-3B-Instruct"


def _data(rec, kind, t1=None, claims=None, unsup=None):
    rec = np.array(rec, dtype=float)
    n_jobs, n = rec.shape
    t1 = np.zeros((n_jobs, 0)) if t1 is None else np.array(t1, dtype=float)
    return SimpleNamespace(rec=rec, strict=rec.copy(), kind=np.array(kind), t5a=np.zeros(n, bool),
                           claims=np.zeros_like(rec) if claims is None else np.array(claims, float),
                           unsup=np.zeros_like(rec) if unsup is None else np.array(unsup, float),
                           t1=t1, xnum={}, xden={}, unit=np.arange(n), unit_t1=np.arange(t1.shape[1]), n_units=n,
                           items=[{}] * n, t1_items=[{}] * t1.shape[1])


def test_fast_matches_m4_measures():
    d = _data([[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]], ["T2", "T2 para", "T3", "T4", "T5", "T5"],
              t1=[[1, 0], [1, 1]], claims=[[2, 0, 1, 1, 0, 0]] * 2, unsup=[[1, 0, 0, 0, 0, 0]] * 2)
    w, w1 = np.array([1, 2, 1, 1, 3, 1.0]), np.array([1, 2.0])
    full = M.measures(d, [0, 1], w, w1)
    fast = A.fast(d, [0, 1], w, w1)
    for k in A.FAST:
        assert fast[k] == pytest.approx(full[k], nan_ok=True)


def test_fast_extra_mask_and_nan_without_t1():
    d = _data([[1, 0, 1, 1]], ["T2", "T2", "T3", "T4"])
    out = A.fast(d, [0], np.ones(4), np.zeros(0), {"T2 later page": np.array([False, True, False, False])})
    assert out["T2 later page"] == 0.0
    assert math.isnan(out["T1"]) and math.isnan(out["T5"])


def test_compare_identical_arm_and_reference_gives_ratio_one():
    d = _data([[1, 0, 1, 1, 1], [1, 0, 1, 1, 1]], ["T2", "T2", "T3", "T4", "T5"])
    boot = A.compare(d, {"g": ([0], [1])}, draws=20)
    r = boot["g"]["ratio"]
    assert np.allclose(r[~np.isnan(r)], 1.0) and (~np.isnan(r)).sum() > 0   # a draw may lose a type: nan
    assert np.allclose(boot["g"]["T3"][~np.isnan(boot["g"]["T3"])], 0.0)


def test_compare_pairs_seeds_by_position():
    # arm seed a == ref seed a, but seeds differ from each other; paired draws give ratio 1 every time
    d = _data([[1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]], ["T2", "T3", "T4", "T5"])
    boot = A.compare(d, {"g": ([0, 1], [2, 3])}, draws=50)
    r = boot["g"]["ratio"]
    assert np.allclose(r[~np.isnan(r)], 1.0) and (~np.isnan(r)).sum() > 0


def test_verdict_differs_only_when_interval_excludes_null():
    assert A.verdict(1.1, np.array([1.05, 1.1, 1.2]), 1.0)["differs"]
    assert not A.verdict(1.0, np.array([0.9, 1.0, 1.1]), 1.0)["differs"]


def _call(step, name, args, result=None):
    if result is None and name in ("abstain", "answer_with_citations"):
        result = {"accepted": True}
    return {"step": step, "parsed_call": {"name": name, "arguments": args}, "tool_result": result, "valid": True}


def test_abstain_unread_counts_only_items_where_gold_was_seen():
    items = [{"item_id": i, "gold": {"required": ["S1"]}} for i in "abc"]
    hit = {"hits": [{"section_id": "S1"}]}
    trajs = {"a": [_call(1, "search", {"query": "q"}, hit), _call(2, "abstain", {"reason": "x"})],          # seen, unread
             "b": [_call(1, "search", {"query": "q"}, hit), _call(2, "read_section", {"section_id": "S1"}, {}),
                   _call(3, "abstain", {"reason": "x"})],                                                  # seen, read
             "c": [_call(1, "search", {"query": "q"}, {"hits": [{"section_id": "S9"}]}),
                   _call(2, "abstain", {"reason": "x"})]}                                                  # not seen
    assert A.abstain_unread(trajs, items) == {"n": 3, "gold_seen": 2, "abstain_unread": 1}


def test_later_page_reads():
    trajs = {"a": [_call(1, "read_section", {"section_id": "S1"}), _call(2, "read_section", {"section_id": "S1", "page": 2})],
             "b": [_call(1, "search", {"query": "q"}), _call(2, "read_section", {"section_id": "S2", "page": 1})]}
    assert A.later_page_reads(trajs) == (1, 3)


def test_invalid_bound_counts_failed_items_with_an_invalid_step():
    d = _data([[0, 0, 1, 0]], ["T2", "T3", "T4", "T5"])
    d.xnum = {"invalid-call rate": np.array([[1, 0, 2, 0]], float)}
    assert A.invalid_bound(d, {"m": 0}) == {"m": {"failed": 3, "with_invalid": 1, "share": 1 / 3}}


def test_records_scores_infra_failed_items_as_failed(monkeypatch):
    monkeypatch.setattr(A.M, "item_record", lambda it, traj, texts: {"rec": int(bool(traj))})
    items = [{"item_id": "a"}, {"item_id": "b"}]
    out = A.records({"a": [{"step": 1}]}, items, {}, "job", {"a": "answered", "b": "infra_failed"})
    assert out == {"a": {"rec": 1}, "b": {"rec": 0}}
    with pytest.raises(ValueError):
        A.records({"a": [{"step": 1}]}, items, {}, "job", {"a": "answered", "b": "answered"})


def test_stack_appends_jobs_and_nan_t1_for_eval_only_rows():
    base = SimpleNamespace(items=[{"item_id": "x"}], t1_items=[{"item_id": "t"}], kind=np.array(["T2"]),
                           t5a=np.array([False]), unit=np.array([0]), unit_t1=np.array([0]), n_units=1,
                           rows=[{}], rec=np.array([[1.0]]), strict=np.array([[1.0]]), claims=np.array([[0.0]]),
                           unsup=np.array([[0.0]]), t1=np.array([[1.0]]),
                           xnum={"m": np.array([[2.0]])}, xden={"m": np.array([[1.0]])})
    rec = {"x": {"rec": 0, "strict": 0, "claims": 1, "unsup": 1, "x": {"m": (3, 4)}}}
    c = A.stack(base, [rec, rec], [None, {"t": 0}])
    assert c.n_base == 1 and c.rec.tolist() == [[1], [0], [0]]
    assert c.xden["m"].tolist() == [[1], [4], [4]]
    assert math.isnan(c.t1[1, 0]) and c.t1[2, 0] == 0


def test_a1_pairs_orders_by_size_and_differences_draws():
    rows = [{"job": "A1-MobileLLM-R1-140M-n2000-s0", "model_id": "facebook/MobileLLM-R1-140M"},
            {"job": "A1-Falcon-H1-1.5B-Instruct-n2000-s0", "model_id": "tiiuae/Falcon-H1-1.5B-Instruct"}]
    gs = {"A1-MobileLLM-R1-140M-n2000": {"ratio": {"point": 0.8}},
          "A1-Falcon-H1-1.5B-Instruct-n2000": {"ratio": {"point": 1.0}}}
    boot = {"A1-MobileLLM-R1-140M-n2000": {"ratio": np.array([0.8, 0.7, 0.9])},
            "A1-Falcon-H1-1.5B-Instruct-n2000": {"ratio": np.array([1.0, 1.0, 1.0])}}
    out = A.a1_pairs(gs, boot, rows)
    pair = out["2000"]["larger_minus_smaller"]["tiiuae/Falcon-H1-1.5B-Instruct - facebook/MobileLLM-R1-140M"]
    assert pair["point"] == pytest.approx(0.2) and pair["differs"]
    assert out["4000"] == {"ratio": {}, "larger_minus_smaller": {}}


def test_multi_hop_reads_counts_full_reads_and_rereads():
    items = [{"item_id": i, "gold": {"required": ["S1", "S2"]}} for i in "abc"]
    trajs = {"a": [_call(1, "read_section", {"section_id": "S1"}, {}), _call(2, "read_section", {"section_id": "S2"}, {})],
             "b": [_call(1, "read_section", {"section_id": "S1"}, {}), _call(2, "read_section", {"section_id": "S1"}, {})],
             "c": [_call(1, "read_section", {"section_id": "S1"}, {})]}
    assert A.multi_hop_reads(trajs, items) == {"n": 3, "all_read": 1, "one_section_reread": 1}
