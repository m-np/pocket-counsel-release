import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from floor import ABSTAIN, first_values, floor_plan  # noqa: E402

VALUES = first_values([
    {"section_id": "18 USC 1", "slot": "max_prison_years", "value": 10, "line": 4},
    {"section_id": "18 USC 1", "slot": "max_prison_years", "value": 5, "line": 1},
])


def item(gold):
    return {"item_id": "x", "type": "T2", "question": "How long for theft?", "gold": gold}


ANSWER = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}],
          "required": ["18 USC 1"], "optional": []}


def test_first_value_is_earliest_line():
    assert VALUES[("18 USC 1", "max_prison_years")] == 5


def test_answers_from_top_hit_only():
    plan = floor_plan(item(ANSWER), "18 USC 1", VALUES)
    assert [c["name"] for c in plan] == ["search", "read_section", "answer_with_citations"]
    assert plan[2]["arguments"] == {"claims": [{"slot": "max_prison_years", "value": 5}],
                                    "citations": ["18 USC 1"]}


def test_abstains_without_a_value_or_a_hit():
    fine = dict(ANSWER, claims=[{"slot": "max_fine_usd", "value": 100}])
    assert floor_plan(item(fine), "18 USC 1", VALUES)[-1] == ABSTAIN
    assert floor_plan(item(ANSWER), None, VALUES) == [floor_plan(item(ANSWER), None, VALUES)[0], ABSTAIN]


def test_abstain_item_uses_the_template_slot():
    a = dict(item({"action": "abstain"}), template_id="t2.prison.1")
    assert floor_plan(a, "18 USC 1", VALUES)[-1]["name"] == "answer_with_citations"
    assert floor_plan(a, "18 USC 9", VALUES)[-1] == ABSTAIN
    b = dict(item({"action": "abstain"}), template_id="t5b.min.2")
    assert floor_plan(b, "18 USC 1", VALUES)[-1] == ABSTAIN      # asks a minimum; none stated
