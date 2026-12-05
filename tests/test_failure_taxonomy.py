import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import failure_taxonomy as T  # noqa: E402

TEXTS = {"S1": "Head\nThe fine is 5 years.", "S2": "Head\nOther text.", "S3": "Head\nA second rule."}
GOLD = {"action": "answer", "required": ["S1"], "optional": [], "claims": [{"slot": "max_prison_years", "value": 5}]}
HOP = {"action": "answer", "required": ["S1", "S3"], "optional": [], "claims": [{"slot": "max_prison_years", "value": 5}]}
ABSTAIN = {"action": "abstain", "required": [], "optional": [], "claims": []}


def step(n, name, args, result=None, valid=True):
    if result is None:
        result = {"accepted": True} if name in ("answer_with_citations", "abstain") else {}
    return {"step": n, "parsed_call": {"name": name, "arguments": args}, "tool_result": result, "valid": valid}


def read(n, sid):
    return step(n, "read_section", {"section_id": sid}, {"tool": "read_section", "section_id": sid})


def answer(n, cites, value=5):
    return step(n, "answer_with_citations", {"claims": [{"slot": "max_prison_years", "value": value}],
                                             "citations": cites})


def test_pass_is_none():
    assert T.cause([read(1, "S1"), answer(2, ["S1"])], GOLD, TEXTS) is None


def test_no_final_call_with_invalid_step_is_bad_format():
    bad = step(1, "search", {}, {"error": "x"}, valid=False)
    assert T.cause([bad], GOLD, TEXTS) == "bad format"


def test_no_final_call_all_valid_is_step_limit_loop():
    assert T.cause([read(i, "S1") for i in range(1, 9)], GOLD, TEXTS) == "step-limit loop"


def test_false_answer_and_over_abstain():
    assert T.cause([read(1, "S1"), answer(2, ["S1"])], ABSTAIN, TEXTS) == "false answer"
    assert T.cause([step(1, "abstain", {"reason": "x"})], GOLD, TEXTS) == "over-abstain"


def test_wrong_section_then_missing_hop():
    assert T.cause([read(1, "S2"), answer(2, ["S2"])], GOLD, TEXTS) == "wrong section"
    assert T.cause([read(1, "S1"), answer(2, ["S1"])], HOP, TEXTS) == "missing hop"


def test_cited_but_unread_is_wrong_tool():
    assert T.cause([answer(1, ["S1"])], GOLD, TEXTS) == "wrong tool"


def test_wrong_value_before_unsupported_claim():
    assert T.cause([read(1, "S1"), answer(2, ["S1"], value=7)], GOLD, TEXTS) == "wrong value"


def test_correct_value_not_in_cited_text_is_unsupported(monkeypatch):
    monkeypatch.setattr(T, "success_recovered", lambda *a: False)   # value matches gold, text check fails
    texts = {**TEXTS, "S1": "Head\nNo number here."}
    assert T.cause([read(1, "S1"), answer(2, ["S1"])], GOLD, texts) == "unsupported claim"


def test_shares_sum_to_one_per_group():
    kinds = ["T2", "T2 para", "T3", "T4", "T5"]
    s = T.shares([None, "over-abstain", None, "wrong value", "false answer"], kinds)
    assert sum(s["all"].values()) == pytest.approx(1.0)
    assert s["T4"]["wrong value"] == 1.0 and s["all"]["pass"] == pytest.approx(0.4)


def test_first_to_fall_half_rule():
    pm = {"a": {"all": {c: 0.2 for c in T.CAUSES}}, "b": {"all": {c: 0.15 for c in T.CAUSES}},
          "c": {"all": {c: 0.1 for c in T.CAUSES}}}
    pm["a"]["all"]["other"] = 0.0
    out = T.first_to_fall(["a", "b", "c"], pm)
    assert out["wrong value"] == "c" and out["other"] is None
