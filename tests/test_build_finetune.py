import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adapters import SYSTEM_PROMPT  # noqa: E402
from build_finetune import build, example, train_section_ids  # noqa: E402

SEARCH = {"name": "search", "arguments": {"query": "q"}}
READ = {"name": "read_section", "arguments": {"section_id": "18 USC 1"}}
ANSWER = {"name": "answer_with_citations",
          "arguments": {"claims": [{"slot": "max_prison_years", "value": 5}], "citations": ["18 USC 1"]}}
ITEM = {"item_id": "a", "type": "T2", "split": "train", "question": "How long?"}
TRAIN = {"18 USC 1", "18 USC 2"}


def step(n, call, result):
    return {"item_id": "a", "step": n, "raw_output": json.dumps(call), "parsed_call": call, "valid": True,
            "tool_result": result}


def good():
    return [step(1, SEARCH, {"tool": "search", "hits": [{"section_id": "18 USC 2"}]}),
            step(2, READ, {"tool": "read_section", "section_id": "18 USC 1", "text": "t"}),
            step(3, ANSWER, {"tool": "answer_with_citations", "accepted": True})]


def test_example_has_the_agent_message_order():
    m = example(ITEM, good(), TRAIN)["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert m[0]["content"] == SYSTEM_PROMPT and m[1]["content"] == "How long?"
    assert json.loads(m[2]["content"]) == SEARCH and json.loads(m[-1]["content"]) == ANSWER


def test_build_sorts_steps_and_needs_a_trajectory():
    ex = build([ITEM], list(reversed(good())), TRAIN)[0]
    assert json.loads(ex["messages"][2]["content"]) == SEARCH
    with pytest.raises(ValueError, match="no trajectory"):
        build([ITEM], [], TRAIN)


def test_rejects_test_section_in_search_or_read():
    s = good()
    s[0]["tool_result"]["hits"].append({"section_id": "18 USC 9"})
    with pytest.raises(ValueError, match="rule 3"):
        example(ITEM, s, TRAIN)
    s = good()
    s[1]["tool_result"]["section_id"] = "18 USC 9"
    with pytest.raises(ValueError, match="rule 3"):
        example(ITEM, s, TRAIN)


def test_rejects_non_train_item():
    with pytest.raises(ValueError, match="not a train item"):
        example({**ITEM, "split": "test"}, good(), TRAIN)


def test_rejects_invalid_step():
    s = good()
    s[1]["valid"] = False
    with pytest.raises(ValueError, match="invalid step"):
        example(ITEM, s, TRAIN)


def test_rejects_output_that_does_not_parse_back():
    s = good()
    s[0]["raw_output"] = "not json"
    with pytest.raises(ValueError, match="parse back"):
        example(ITEM, s, TRAIN)


def test_rejects_missing_or_early_final_call():
    with pytest.raises(ValueError, match="final call"):
        example(ITEM, good()[:2], TRAIN)
    s = good()
    s[1] = step(2, ANSWER, {"tool": "answer_with_citations", "accepted": True})
    with pytest.raises(ValueError, match="final call"):
        example(ITEM, s, TRAIN)


def test_train_section_ids_keep_train_units_only():
    rows = [{"section_id": "a", "unit_id": "u1"}, {"section_id": "b", "unit_id": "u2"},
            {"section_id": None, "unit_id": "u1"}]
    assert train_section_ids(rows, {"u1": "train", "u2": "test"}) == {"a"}


def test_dev_split_accepts_dev_items_only():
    dev = {**ITEM, "split": "dev"}
    assert example(dev, good(), TRAIN, "dev")["item_id"] == "a"
    with pytest.raises(ValueError, match="not a dev item"):
        example(ITEM, good(), TRAIN, "dev")
