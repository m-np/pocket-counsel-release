import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from schemas import validator  # noqa: E402
from tag_distractors import slot_values, tag  # noqa: E402

ITEM = {"item_id": "t2-x", "type": "T2", "split": "test", "unit_id": "u", "template_id": "t2.prison.1",
        "held_out_template": False, "question": "q?",
        "gold": {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 10}],
                 "required": ["18 USC 1"], "optional": []}}
VALS = slot_values([
    {"section_id": "18 USC 2", "slot": "max_prison_years", "value": 5},
    {"section_id": "18 USC 3", "slot": "max_prison_years", "value": 10},       # same value: not a distractor
    {"section_id": "18 USC 4", "slot": "max_fine_usd", "value": 5000},         # other slot: not a distractor
    {"section_id": "18 USC 5", "slot": "max_prison_years", "value": 10},
    {"section_id": "18 USC 5", "slot": "max_prison_years", "value": 20},       # holds gold value too: skip
])


def test_distractor_below_gold():
    got = tag(ITEM, ["18 USC 1", "18 USC 2", "18 USC 3", "18 USC 4", "18 USC 5"], VALS)
    assert got["distractors"] == ["18 USC 2"] and got["distractor_above_gold"] is False
    assert validator("item").is_valid(got)


def test_distractor_above_gold_and_gold_missing():
    assert tag(ITEM, ["18 USC 2", "18 USC 1"], VALS)["distractor_above_gold"] is True
    missing = tag(ITEM, ["18 USC 3", "18 USC 4"], VALS)
    assert missing["distractors"] == [] and missing["distractor_above_gold"] is True


def test_other_types_unchanged():
    t5 = {"item_id": "t5-x", "type": "T5"}
    assert tag(t5, [], VALS) is t5
