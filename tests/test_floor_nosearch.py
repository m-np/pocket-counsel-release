import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from floor_nosearch import TOOLS, batches, messages, tally  # noqa: E402

GOLD = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"],
        "optional": []}
T2 = {"item_id": "t2-a", "type": "T2", "split": "test", "template_id": "t2.prison.1", "question": "How long?",
      "gold": GOLD}
T5 = {"item_id": "t5b-a", "type": "T5", "t5_kind": "B", "split": "test", "template_id": "t5b.min.1",
      "question": "Minimum?", "gold": {"action": "abstain", "read_first": ["18 USC 1"]}}


def call(name, args):
    return json.dumps({"name": name, "arguments": args})


def test_only_answer_and_abstain_tools_and_closed_prompt():
    assert sorted(t["function"]["name"] for t in TOOLS) == ["abstain", "answer_with_citations"]
    m = messages(T2)
    assert m[0]["role"] == "system" and "no tools to search" in m[0]["content"] and m[1]["content"] == "How long?"


def test_batches():
    assert [len(b) for b in batches(list(range(5)), 2)] == [2, 2, 1]


def test_tally_scores_value_only_and_abstain():
    raws = [call("answer_with_citations", {"claims": [{"slot": "max_prison_years", "value": 5}], "citations": []}),
            "<think>unclosed"]
    passed, total, rows = tally([T2, T5], raws)
    assert dict(passed) == {"T2": 1, "T5B": 0} and dict(total) == {"T2": 1, "T5B": 1}
    assert rows[1]["call"] is None
    passed, _, _ = tally([T5], [call("abstain", {"reason": "detail_absent"})])
    assert passed["T5B"] == 1
