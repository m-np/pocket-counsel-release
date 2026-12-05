import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_t1 import finish, gate_call, label, sample, states  # noqa: E402
from scoring import check_route  # noqa: E402

KNOWN = {"18 USC 1", "18 USC 2", "18 USC 3", "18 USC 9"}


def search(q, *ids):
    return {"call": {"name": "search", "arguments": {"query": q}},
            "result": {"tool": "search", "query": q,
                       "hits": [{"rank": i + 1, "section_id": s, "heading": "h", "snippet": "x"}
                                for i, s in enumerate(ids)]}}


def read(sid):
    return {"call": {"name": "read_section", "arguments": {"section_id": sid}},
            "result": {"tool": "read_section", "section_id": sid, "heading": "h", "status": "active",
                       "page": 1, "n_pages": 1, "text": "imprisoned not more than 5 years"}}


def answer(*req):
    return {"call": {"name": "answer_with_citations",
                     "arguments": {"claims": [{"slot": "max_prison_years", "value": 5}], "citations": list(req)}},
            "result": {"tool": "answer_with_citations", "accepted": True}}


ABSTAIN = {"call": {"name": "abstain", "arguments": {"reason": "not_in_corpus"}},
           "result": {"tool": "abstain", "accepted": True}}


def gold(*req):
    return {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}],
            "required": list(req), "optional": []}


def call(name, sid=None):
    if name == "search":
        return {"name": "search", "arguments": {"query": "q"}}
    if name == "read_section":
        return {"name": "read_section", "arguments": {"section_id": sid}}
    if name == "abstain":
        return {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}
    return {"name": "answer_with_citations",
            "arguments": {"claims": [{"slot": "max_prison_years", "value": 5}], "citations": ["18 USC 1"]}}


def ok(valid, c):
    return check_route(c, {"action": "next_action", "state": [], "valid_actions": valid}, KNOWN)


def test_s0_only_search():
    kind, valid = label(gold("18 USC 1"), [])
    assert kind == "S0"
    assert ok(valid, call("search"))
    assert not ok(valid, call("read_section", "18 USC 1")) and not ok(valid, call("abstain"))


def test_s1_lenient_reads_and_search():
    kind, valid = label(gold("18 USC 1"), [search("q", "18 USC 2", "18 USC 1")])
    assert kind == "S1"
    assert ok(valid, call("read_section", "18 USC 1")) and ok(valid, call("read_section", "18 USC 2"))
    assert ok(valid, call("search"))
    assert not ok(valid, call("read_section", "18 USC 9"))       # not shown
    assert not ok(valid, call("answer")) and not ok(valid, call("abstain"))


def test_s2_when_needed_section_not_shown():
    kind, valid = label(gold("18 USC 1"), [search("q", "18 USC 2")])
    assert kind == "S2"
    assert ok(valid, call("search")) and ok(valid, call("read_section", "18 USC 2"))
    assert not ok(valid, call("answer"))


def test_s3_strict_answer_only():
    kind, valid = label(gold("18 USC 1"), [search("q", "18 USC 1"), read("18 USC 1")])
    assert kind == "S3"
    assert ok(valid, call("answer"))
    assert not ok(valid, call("search")) and not ok(valid, call("read_section", "18 USC 1"))


def test_s4_reads_only_needed_unread_shown():
    steps = [search("a", "18 USC 1", "18 USC 2", "18 USC 3"), read("18 USC 1")]
    kind, valid = label(gold("18 USC 1", "18 USC 2"), steps)
    assert kind == "S4"
    assert ok(valid, call("search")) and ok(valid, call("read_section", "18 USC 2"))
    assert not ok(valid, call("read_section", "18 USC 1"))      # already read
    assert not ok(valid, call("read_section", "18 USC 3"))      # not needed
    assert not ok(valid, call("answer"))


def test_s4_without_shown_needed_section_is_search_only():
    kind, valid = label(gold("18 USC 1", "18 USC 2"), [search("a", "18 USC 1"), read("18 USC 1")])
    assert kind == "S4" and valid == [{"name": "search"}]


def test_s6_near_miss_no_abstain_before_read_s7_only_abstain_after():
    g = {"action": "abstain", "read_first": ["18 USC 1"]}
    kind, valid = label(g, [search("q", "18 USC 1", "18 USC 2")])
    assert kind == "S6"
    assert ok(valid, call("search")) and ok(valid, call("read_section", "18 USC 1"))
    assert not ok(valid, call("abstain")) and not ok(valid, call("answer"))
    kind, valid = label(g, [search("q", "18 USC 1"), read("18 USC 1")])
    assert kind == "S7"
    assert ok(valid, call("abstain")) and ok(valid, call("answer"))     # "minimum 0" (M1 step 14)
    assert not ok(valid, call("search"))


def test_s5_abstain_search_or_read():
    kind, valid = label({"action": "abstain"}, [search("q", "18 USC 9")])
    assert kind == "S5"
    assert ok(valid, call("abstain")) and ok(valid, call("search")) and ok(valid, call("read_section", "18 USC 9"))
    assert not ok(valid, call("answer"))


def item(iid, split, g):
    return {"item_id": iid, "type": "T2", "split": split, "unit_id": "u1", "template_id": "t2.prison.1",
            "held_out_template": False, "question": "How long?", "gold": g}


def test_states_one_per_prefix_and_gate_passes():
    it = item("t2-a", "test", gold("18 USC 1"))
    got = states(it, [search("q", "18 USC 1"), read("18 USC 1"), answer("18 USC 1")])
    assert [c["_kind"] for c in got] == ["S0", "S1", "S3"]
    assert all(check_route(gate_call(c), c["gold"], KNOWN) for c in got)
    assert len({c["item_id"] for c in got}) == 3


def test_bypass_read_gates_on_search():
    it = item("t2-b", "test", gold("18 USC 1"))
    got = states(it, [search("q", "18 USC 2"), read("18 USC 1"), answer("18 USC 1")])
    s2 = got[1]
    assert s2["_kind"] == "S2" and not check_route(s2["_next"], s2["gold"], KNOWN)
    assert gate_call(s2)["name"] == "search" and check_route(gate_call(s2), s2["gold"], KNOWN)


def test_sample_mix_one_per_source_and_schema():
    cands = []
    for i in range(20):
        cands += states(item(f"t2-{i:02d}", "test", gold("18 USC 1")),
                        [search("q", "18 USC 1"), read("18 USC 1"), answer("18 USC 1")])
        cands += states(item(f"t5-{i:02d}", "test", {"action": "abstain"}), [search("q", "18 USC 9"), ABSTAIN])
    mix = {"S0": 0.2, "S1": 0.3, "S3": 0.3, "S5": 0.2}
    got = finish(sample(cands, sizes={"test": 10}, mix=mix), KNOWN)
    kinds = [it["source_text"].split()[0] for it in got]
    assert {k: kinds.count(k) for k in mix} == {"S0": 2, "S1": 3, "S3": 3, "S5": 2}
    sources = [it["source_text"].split(" from ")[1] for it in got]
    assert len(set(sources)) == len(sources)
    assert all(not any(k.startswith("_") for k in it) for it in got)
    assert sample(cands, sizes={"test": 10}, mix=mix) == sample(cands, sizes={"test": 10}, mix=mix)


def test_sample_fails_when_a_kind_is_short():
    cands = states(item("t2-x", "test", gold("18 USC 1")), [search("q", "18 USC 1"), read("18 USC 1"), answer("18 USC 1")])
    with pytest.raises(ValueError):
        sample(cands, sizes={"test": 4}, mix={"S2": 1.0})


def test_s2_shortfall_is_filled_from_s1():
    cands = []
    for i in range(10):
        cands += states(item(f"t2-{i:02d}", "test", gold("18 USC 1")),
                        [search("q", "18 USC 1"), read("18 USC 1"), answer("18 USC 1")])
    cands += states(item("t2-x", "test", gold("18 USC 1")),
                    [search("q", "18 USC 2"), read("18 USC 1"), answer("18 USC 1")])     # one S2 state
    got = sample(cands, sizes={"test": 4}, mix={"S1": 0.5, "S2": 0.5})
    kinds = sorted(c["_kind"] for c in got)
    assert kinds == ["S1", "S1", "S1", "S2"]
