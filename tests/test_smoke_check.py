import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from smoke_check import check_item, cost  # noqa: E402

ANSWER = {"gold": {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 20}],
                   "citations": ["18 USC 1341"]}}
ABSTAIN = {"gold": {"action": "abstain"}}


def call(claims, citations):
    return {"name": "answer_with_citations", "arguments": {"claims": claims, "citations": citations}}


def test_right_answer_passes_and_extra_citation_is_allowed():
    c = call([{"slot": "max_prison_years", "value": 20}], ["18 USC 1341", "18 USC 1343"])
    assert check_item(ANSWER, "answered", c)[0]


def test_wrong_value_missing_citation_and_wrong_status_fail():
    assert not check_item(ANSWER, "answered", call([{"slot": "max_prison_years", "value": 30}], ["18 USC 1341"]))[0]
    assert not check_item(ANSWER, "answered", call([{"slot": "amount_usd", "value": 20}], ["18 USC 1341"]))[0]
    assert not check_item(ANSWER, "answered", call([{"slot": "max_prison_years", "value": 20}], ["18 USC 1343"]))[0]
    assert not check_item(ANSWER, "abstained", None)[0]
    assert not check_item(ANSWER, "step_limit", None)[0]


def test_abstain_items():
    assert check_item(ABSTAIN, "abstained", None)[0]
    assert not check_item(ABSTAIN, "answered", call([], []))[0]


def test_cost():
    assert cost([{"tokens": {"prompt": 1_000_000, "completion": 100_000}}]) == 3.0
