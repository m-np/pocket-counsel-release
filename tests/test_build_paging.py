import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_paging import add_repeats, repeat_id, sequential_plan  # noqa: E402

S = {"name": "search", "arguments": {"query": "q"}}
A = {"name": "answer_with_citations", "arguments": {"claims": [], "citations": ["x"]}}


def read(sid, page=None):
    return {"name": "read_section", "arguments": {"section_id": sid, **({"page": page} if page else {})}}


def test_later_page_read_becomes_pages_in_order():
    plan, changed = sequential_plan([S, read("a", 3), A])
    assert changed and plan == [S, read("a"), read("a", 2), read("a", 3), A]


def test_page_one_plans_are_unchanged():
    plan = [S, read("a"), A]
    assert sequential_plan(plan) == (plan, False)


def test_plan_over_step_limit_keeps_direct_read():
    plan = [S, read("a", 4), S, read("b", 4), A]          # 2 x 4 reads + 2 searches + answer = 11 > 8
    assert sequential_plan(plan) == (plan, False)
    assert sequential_plan(plan, step_limit=11)[1]


def test_add_repeats_only_for_rewritten_ids_in_each_subset():
    subsets = {"note": "x", "2000": ["a", "b"], "4000": ["a", "b", "c"]}
    out = add_repeats(subsets, {"b", "c"}, 2)
    assert out["note"] == "x"
    assert out["2000"] == ["a", "b", repeat_id("b", 1), repeat_id("b", 2)]
    assert out["4000"][3:] == ["b#p1", "b#p2", "c#p1", "c#p2"]
