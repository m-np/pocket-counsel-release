import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import frontier_analysis as F  # noqa: E402


def test_closed_book_latest_file_wins_and_disagreements_counted():
    old = [{"item_id": "a", "pass": True}, {"item_id": "b", "pass": False}]
    new = [{"item_id": "a", "pass": False}, {"item_id": "c", "pass": True}]
    out, disagree = F.closed_book_pass([old, new])
    assert out == {"a": False, "b": False, "c": True}
    assert disagree == 1


def test_closed_book_same_file_last_record_wins():
    out, disagree = F.closed_book_pass([[{"item_id": "a", "pass": True}, {"item_id": "a", "pass": False}]])
    assert out == {"a": False} and disagree == 0


def test_api_cost_uses_registered_prices():
    steps = [{"tokens": {"prompt": 1_000_000, "completion": 0}}, {"tokens": {"prompt": 0, "completion": 1_000_000}}]
    assert F.api_cost(steps) == (1_000_000, 1_000_000, 12.0)


def test_solved_counts_score_types_and_paraphrased_t2_not_t1():
    kinds = np.array(["T2", "T2 para", "T3", "T4", "T5", "T1"])
    assert F.solved(np.array([1, 1, 1, 0, 1, 1.0]), kinds) == 4


def test_h4_verdicts_per_utilization():
    v = F.h4_verdicts(1.0, 100, 0.02, price=1.0, utils=(0.1, 0.5, 1.0))
    assert v["usd_per_solved"] == {"0.1": 0.1, "0.5": 0.02, "1.0": 0.01}
    assert v["cheaper"] == {"0.1": False, "0.5": False, "1.0": True}   # equal is not cheaper
    assert v["break_even_utilization"] == 0.5


def test_score_only_equal_weight_and_nan_when_type_missing():
    d = SimpleNamespace(kind=np.array(["T2", "T3", "T4", "T5", "T5"]), rec=np.array([[1, 0, 1, 1, 0.0]]))
    assert F.score_only(d, [0], np.ones(5)) == (1 + 0 + 1 + 0.5) / 4
    assert math.isnan(F.score_only(d, [0], np.array([1, 1, 1, 0, 0.0])))


def _search(step, query, hits):
    return {"step": step, "parsed_call": {"name": "search", "arguments": {"query": query}},
            "tool_result": {"hits": [{"section_id": h} for h in hits]}}


def test_search_stats_any_first_verbatim_and_count():
    items = [{"item_id": "a", "question": "What is X?", "gold": {"required": ["S1"]}},
             {"item_id": "b", "question": "What is Y?", "gold": {"required": ["S2"]}}]
    trajs = {"a": [_search(2, "other words", ["S1"]), _search(1, " what is x? ", ["S9"])],   # unsorted on purpose
             "b": [{"step": 1, "parsed_call": {"name": "read_section", "arguments": {}}, "tool_result": {}}]}
    s = F.search_stats(trajs, items)
    assert s == {"n": 2, "found_any": 0.5, "found_first": 0.0, "verbatim_first": 0.5, "searches": 1.0}


def test_search_stats_ignores_failed_search_calls():
    items = [{"item_id": "a", "question": "Q", "gold": {"required": ["S1"]}}]
    trajs = {"a": [{"step": 1, "parsed_call": {"name": "search", "arguments": {"query": "Q"}}, "tool_result": None}]}
    assert F.search_stats(trajs, items)["searches"] == 0
