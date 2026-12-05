import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from floor_plain import first_line, judge_reply, parse_plain  # noqa: E402


def item(slot, value):
    return {"gold": {"action": "answer", "claims": [{"slot": slot, "value": value}], "required": ["x"], "optional": []}}


T5 = {"gold": {"action": "abstain", "read_first": ["x"]}}


def test_first_line_drops_thinking_and_later_lines():
    assert first_line("<think>hmm 3 years</think>\n5 years\nbecause 9 years") == "5 years"
    assert first_line("") == ""


def test_parse_values():
    assert parse_plain("max_prison_years", "5 years") == 5
    assert parse_plain("max_prison_years", "5.") == 5
    assert parse_plain("max_prison_years", "life imprisonment") == "life"
    assert parse_plain("max_prison_years", "$5000") is None
    assert parse_plain("max_fine_usd", "$250000") == 250000
    assert parse_plain("deadline", "30-day period") == {"number": 30, "unit": "days"}
    assert parse_plain("applies", "no, it does not") == "no"
    assert parse_plain("applies", "maybe") is None


def test_judge_reply():
    assert judge_reply(item("max_prison_years", 5), "Five years")[0]
    assert not judge_reply(item("max_prison_years", 5), "10 years")[0]
    assert not judge_reply(item("max_prison_years", 5), "unknown")[0]
    assert judge_reply(item("max_fine_usd", 1000000), "$1,000,000")[0]
    assert judge_reply(item("max_fine_usd", 5000000), "$5 million")[0]
    assert judge_reply(item("amount_usd", 1000), "$1,000")[0]
    assert judge_reply(item("deadline", {"number": 30, "unit": "days"}), "thirty days")[0]
    assert judge_reply(item("applies", "yes"), "Yes")[0]
    assert judge_reply(T5, "Unknown")[0]
    assert not judge_reply(T5, "2 years")[0]


def test_first_line_skips_a_bare_answer_label():
    assert first_line("**Answer:**\n\n5 years\nmore") == "5 years"
    assert first_line("**Answer:** unknown") == "unknown"


def test_no_unknown_prompt_and_items():
    from floor_plain import SYSTEM, SYSTEM_NO_UNKNOWN, messages, select
    assert "unknown" in SYSTEM and "unknown" not in SYSTEM_NO_UNKNOWN.lower()
    assert messages({"question": "Q"}, SYSTEM_NO_UNKNOWN)[0]["content"] == SYSTEM_NO_UNKNOWN
    its = [{"split": "test", "type": t} for t in ("T1", "T2", "T3", "T4", "T5")] + [{"split": "dev", "type": "T2"}]
    assert [it["type"] for it in select(its)] == ["T2", "T3", "T4", "T5"]
    assert [it["type"] for it in select(its, no_unknown=True)] == ["T2", "T3", "T4"]
