import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from para_t2 import build, problems, subject_of  # noqa: E402

TEMPLATES = [{"id": "t2.prison.1", "text": "How long can a person be imprisoned for {s}?"},
             {"id": "t2.deadline.3", "text": "For {s}, how much time is allowed {prep} {event}?"}]
GOLD = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}],
        "required": ["18 USC 1"], "optional": []}


def item(iid, q, t="t2.prison.1", split="test"):
    return {"item_id": iid, "type": "T2", "split": split, "unit_id": "u", "template_id": t,
            "held_out_template": False, "question": q, "gold": GOLD}


def test_subject_of():
    assert subject_of("How long can a person be imprisoned for drive-by shooting?", TEMPLATES[0]["text"]) == "drive-by shooting"
    assert subject_of("For timber set afire, how much time is allowed after notice?", TEMPLATES[1]["text"]) == "timber set afire"


def test_problems_catch_reused_words_by_stem():
    assert problems("drive-by shooting", "firing from a moving car") == []
    assert problems("drive-by shooting", "shootings from a car")
    assert problems("Major fraud against the United States", "cheating the United States government") == []
    assert problems("x", "the section on theft")


def test_build_replaces_only_subject_and_marks_held_out():
    items = [item("t2-a", "How long can a person be imprisoned for drive-by shooting?"),
             item("t2-b", "How long can a person be imprisoned for theft?", split="train")]
    out, bad = build(items, TEMPLATES, {"t2-a": "firing at people from a moving car", "t2-b": "stealing"})
    assert bad == [("t2-b", "not a T2 test item")]
    assert out[0]["question"] == "How long can a person be imprisoned for firing at people from a moving car?"
    assert out[0]["template_id"] == "t2.para" and out[0]["held_out_template"] and out[0]["gold"] == GOLD
    assert out[0]["item_id"] != "t2-a"
