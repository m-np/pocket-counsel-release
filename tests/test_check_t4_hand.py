import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_t4_hand import problems, to_item  # noqa: E402
from schemas import validator  # noqa: E402

TEXTS = {"18 USC 1": "minnesota all indian country, except the red lake reservation.",
         "18 USC 2": "a shared sentence appears here.", "18 USC 3": "a shared sentence appears here."}
SPLIT = {"18 USC 1": "test", "18 USC 2": "dev", "18 USC 3": "train"}


def draft(**kw):
    return dict({"section_id": "18 USC 1", "question": "Does Minnesota have jurisdiction?", "slot": "applies",
                 "value": "no", "quote": "except the Red Lake Reservation"}, **kw)


def test_good_draft_passes():
    assert problems(draft(), TEXTS, SPLIT) == []


def test_quote_must_be_in_section():
    assert problems(draft(quote="except the Warm Springs Reservation"), TEXTS, SPLIT) == ["quote not in section"]


def test_quote_must_be_unique():
    assert "quote also in another section" in problems(draft(section_id="18 USC 2", quote="a shared sentence"), TEXTS, SPLIT)


def test_train_section_fails():
    d = draft(section_id="18 USC 3", quote="appears here")
    assert "train section" in problems(d, TEXTS, SPLIT)


def test_banned_word_fails():
    assert "banned word" in problems(draft(question="Under this section, does it apply?"), TEXTS, SPLIT)


def test_item_is_valid_and_marks_wordings():
    t = to_item(draft(), {"18 USC 1": "u"}, SPLIT)
    d = to_item(draft(section_id="18 USC 2", quote="x"), {"18 USC 2": "u"}, SPLIT)
    assert validator("item").is_valid(t) and t["held_out_template"] and not d["held_out_template"]
