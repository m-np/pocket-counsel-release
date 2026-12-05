import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_run import summarize  # noqa: E402

TEXTS = {"18 USC 1": "imprisoned not more than 5 years"}
GOLD = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"], "optional": []}
ITEM = {"item_id": "a", "type": "T2", "template_id": "t2.prison.1", "gold": GOLD}


def step(n, call, result, valid=True):
    return {"item_id": "a", "step": n, "parsed_call": call, "valid": valid, "tool_result": result,
            "tokens": {"prompt": 1000, "completion": 100}}


def test_summarize_pass_and_cost():
    steps = [step(1, {"name": "read_section", "arguments": {"section_id": "18 USC 1"}},
                  {"tool": "read_section", "section_id": "18 USC 1"}),
             step(2, {"name": "answer_with_citations", "arguments": {
                 "claims": [{"slot": "max_prison_years", "value": 5}], "citations": ["18 USC 1"]}},
                  {"tool": "answer_with_citations", "accepted": True})]
    rows = summarize([ITEM], steps, {"a": {"status": "answered"}}, TEXTS)
    r = rows["T2"]
    assert (r["n"], r["rec"], r["strict"], r["steps"], r["limit"]) == (1, 1, 1, 2, 0)
    assert abs(r["cost"] - 0.006) < 1e-9


def test_items_not_run_are_skipped():
    assert summarize([ITEM], [], {}, TEXTS) == {}
