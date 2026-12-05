import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fastpath_check import calls_by_item, mismatches, pick, speed  # noqa: E402

S = {"name": "search", "arguments": {"query": "q"}}
A = {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}


def row(iid, step, call, toks=10, ms=1000.0):
    return {"item_id": iid, "step": step, "parsed_call": call, "tokens": {"completion": toks}, "latency_ms": ms}


def test_pick_takes_first_five_per_type_by_id():
    items = [{"item_id": f"{t}-{i}", "type": t, "split": "dev"} for t in ("T1", "T2", "T3", "T4", "T5")
             for i in range(7, 0, -1)]
    items.append({"item_id": "T2-0", "type": "T2", "split": "test"})
    got = pick(items)
    assert len(got) == 20 and not any(it["type"] == "T1" or it["split"] == "test" for it in got)
    assert [it["item_id"] for it in got[:5]] == [f"T2-{i}" for i in range(1, 6)]


def test_calls_are_ordered_by_step():
    assert calls_by_item([row("a", 2, A), row("a", 1, S)]) == {"a": [S, A]}


def test_mismatch_on_different_call_or_missing_item():
    a = calls_by_item([row("a", 1, S), row("a", 2, A), row("b", 1, A)])
    assert mismatches(a, a) == []
    b = calls_by_item([row("a", 1, S), row("a", 2, None), row("b", 1, A)])
    assert mismatches(a, b) == ["a"]
    assert mismatches(a, {"a": a["a"]}) == ["b"]


def test_speed_is_tokens_per_second():
    assert speed([row("a", 1, S, 30, 1000.0), row("a", 2, A, 10, 1000.0)]) == 20.0
    assert speed([]) is None
