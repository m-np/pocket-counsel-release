import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t42_analysis as X  # noqa: E402


def test_spearman():
    assert X.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert X.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert X.spearman([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)
    assert X.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(math.sqrt(3) / 2)   # ties get average ranks
    assert math.isnan(X.spearman([1, 1, 1], [1, 2, 3]))


def test_rises():
    assert X.rises([0.1, 0.2, 0.3])
    assert not X.rises([0.1, 0.3, 0.3])
    assert not X.rises([0.2, 0.1])


class FakeData:
    def __init__(self, units, t1_units=()):
        self.items = [{"unit_id": u, "item_id": f"i{n}"} for n, u in enumerate(units)]
        self.t1_items = [{"unit_id": u, "item_id": f"t{n}"} for n, u in enumerate(t1_units)]
        names = X.unit_names(self)
        self.unit = np.array([names.index(u) for u in units])
        self.unit_t1 = np.array([names.index(u) for u in t1_units], dtype=int)


def test_weights_follow_unit_names_across_data():
    # The control Data has no T1 items, so its unit index differs from the main one; weights
    # must still follow the same unit draw (paired items).
    main = FakeData(["a", "b", "b"], t1_units=["c"])
    ctl = FakeData(["a", "b", "b"])
    counts = {"a": 2, "b": 0, "c": 1}
    w, w1 = X.weights(main, counts)
    assert list(w) == [2, 0, 0] and list(w1) == [1]
    wc, wc1 = X.weights(ctl, counts)
    assert list(wc) == [2, 0, 0] and len(wc1) == 0


def test_unit_names_t5a_items_are_own_clusters():
    d = FakeData([])
    d.items = [{"unit_id": None, "item_id": "t5a-1"}, {"unit_id": "/ch1", "item_id": "x"}]
    assert X.unit_names(d) == ["/ch1", "t5a-1"]


def test_draw_counts_sum():
    rng = np.random.default_rng(0)
    c = X.draw_counts(rng, ["a", "b", "c"])
    assert sum(c.values()) == 3 and set(c) == {"a", "b", "c"}


def item(t, req, src="", action="answer"):
    return {"item_id": f"{t}-{req[0]}", "type": t, "gold": {"action": action, "required": req}, "source_text": src}


def step(n, name, hits=None):
    return {"step": n, "parsed_call": {"name": name}, "tool_result": {"hits": [{"section_id": h} for h in hits or []]}}


def test_retrieval_stats():
    items = [item("T2", ["42 USC 1"]), item("T3", ["42 USC 2", "42 USC 3"]), item("T5", ["x"], action="abstain")]
    steps = {"T2-42 USC 1": [step(2, "search", ["42 USC 1"]), step(1, "search", ["18 USC 5", "42 USC 9"])],
             "T3-42 USC 2": [step(1, "search", ["15 USC 1"]), step(2, "read_section")]}
    r = X.retrieval_stats(steps, items)
    assert r == {"n": 2, "gold_found": 0.5, "first_search_t42_any": 0.5, "first_search_t42_top": 0.0}


def test_answer_page(monkeypatch):
    monkeypatch.setattr(X, "PAGE_CHARS", 40)
    secs = {"A": "short text fine of not more than $5000.", "B": "x" * 45 + " fined $1000 only"}
    assert X.answer_page(item("T2", ["A"], "fine of not more than $5,000"), {"A": "fine of not more than $5,000 ok"}) == "page 1"
    assert X.answer_page(item("T2", ["B"], "fined $1000"), secs) == "later page"
    assert X.answer_page(item("T2", ["A"], "never there"), secs) == "not found"
    assert X.answer_page(item("T3", ["A", "B"], "$5000 | fined $1000"), {"A": "$5,000", "B": secs["B"]}) == "later page"


def test_long_share(monkeypatch):
    monkeypatch.setattr(X, "PAGE_CHARS", 10)
    items = [item(t, [s]) for t, s in [("T2", "A"), ("T2", "B"), ("T3", "A"), ("T4", "B")]]
    assert X.long_share(items, {"A": "x" * 5, "B": "x" * 11}) == {"T2": 0.5, "T3": 0.0, "T4": 1.0}


def test_t4_lowest():
    point = {"m1": {"T2": 0.8, "T3": 0.9, "T4": 0.2, "T5": 0.7}, "m2": {"T2": 0.2, "T3": 0.6, "T4": 0.9, "T5": 0.7}}
    out = X.t4_lowest(point, {"F": ["m1", "m2"], "G": ["m1"]})
    assert out["F"]["means"]["T4"] == pytest.approx(0.55) and out["F"]["means"]["T2"] == pytest.approx(0.5)
    assert not out["F"]["t4_lowest"]
    assert out["G"]["t4_lowest"]
