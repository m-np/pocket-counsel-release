import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from conditions import cases  # noqa: E402
from gen_items import gen_t4  # noqa: E402
from schemas import validator  # noqa: E402

T4 = json.loads((ROOT / "eval" / "templates_t4_v0.json").read_text())["templates"]


def got(text):
    return {c["condition"]: c["value"] for c in cases(text)}


def test_threshold_below_limit():
    text = "shall be fined under this title or imprisoned not more than ten years, or both; but if the " \
           "amount embezzled does not exceed $1,000, he shall be fined under this title or imprisoned " \
           "not more than one year, or both."
    assert got(text) == {"the amount or value involved is $500": 1, "the amount or value involved is $5,000": 10}


def test_threshold_above_limit():
    text = "imprisoned not more than 1 year, or both; but if the value involved exceeds $1,000, " \
           "imprisoned not more than 5 years."
    assert got(text) == {"the amount or value involved is $5,000": 5, "the amount or value involved is $500": 1}


def test_harm_tiers_and_no_harm():
    text = "imprisoned not more than one year, or both; and if bodily injury results from the acts, " \
           "imprisoned not more than ten years, or both; and if death results from the acts, " \
           "imprisoned for any term of years or for life."
    assert got(text) == {"no one is injured": 1, "bodily injury results": 10, "a death results": "life"}


def test_harm_value_before_marker():
    text = "imprisoned not more than 20 years, or both, or imprisoned for any term of years or for life, " \
           "if death results."
    assert got(text)["a death results"] == "life"


def test_repeat_offense():
    text = "(1) in the case of a first offense, imprisoned not more than one year, or both; and " \
           "(2) in the case of a second or subsequent offense, imprisoned not more than 3 years."
    assert got(text) == {"it is a repeat offense": 3, "it is a first offense": 1}


def test_other_offense_gives_exception_case_only():
    text = "(a) imprisoned not more than 5 years, and if death results, imprisoned for life. " \
           "(b) A different offense: imprisoned not more than 2 years."
    assert got(text) == {"a death results": "life"}


def test_condition_with_two_values_is_dropped():
    text = "(a) imprisoned not more than 1 year, and if death results, imprisoned not more than 10 years. " \
           "(b) imprisoned not more than 2 years, and if death results, imprisoned not more than 20 years."
    assert cases(text) == []


def test_no_condition():
    assert cases("imprisoned not more than 5 years") == []


def test_items_share_template_and_differ_in_gold():
    text = "imprisoned not more than ten years; but if the amount does not exceed $1,000, imprisoned not more than one year."
    secs = [{"section_id": "18 USC 641", "unit_id": "u", "heading": "Public money or records", "text": text}]
    items = gen_t4(secs, {"u": {"heading": "THEFT"}}, [], T4, {"u": "test"})
    assert len(items) == 2
    assert len({it["template_id"] for it in items}) == 1
    assert {it["gold"]["claims"][0]["value"] for it in items} == {1, 10}
    assert all(validator("item").is_valid(it) for it in items)


def test_train_repeats_each_case_in_every_shared_wording():
    text = "imprisoned not more than ten years; but if the amount does not exceed $1,000, imprisoned not more than one year."
    secs = [{"section_id": "18 USC 641", "unit_id": "u", "heading": "Public money or records", "text": text}]
    items = gen_t4(secs, {"u": {"heading": "THEFT"}}, [], T4, {"u": "train"})
    assert len({it["question"] for it in items}) == len(items) == 2 * 4 + 2
    assert {it["template_id"] for it in items} >= {"t4.case.1", "t4.case.2", "t4.case.3", "t4.case.4", "t4.train.1"}
    assert len({it["item_id"] for it in items}) == len(items)


def test_train_only_wording_stays_out_of_dev_and_test():
    text = "imprisoned not more than ten years; but if the amount does not exceed $1,000, imprisoned not more than one year."
    secs = [{"section_id": f"18 USC {n}", "unit_id": "u", "heading": f"Public money case {''.join(chr(97 + int(d)) for d in str(n))}x", "text": text} for n in range(40)]
    for split in ("dev", "test"):
        items = gen_t4(secs, {"u": {"heading": "THEFT"}}, [], T4, {"u": split})
        assert len(items) == 80 and not any(it["template_id"] == "t4.train.1" for it in items)


def test_held_out_templates_only_in_test():
    text = "imprisoned not more than ten years; but if the amount does not exceed $1,000, imprisoned not more than one year."
    secs = [{"section_id": f"18 USC {n}", "unit_id": "u", "heading": f"Public money case {''.join(chr(97 + int(d)) for d in str(n))}x", "text": text} for n in range(30)]
    items = gen_t4(secs, {"u": {"heading": "THEFT"}}, [], T4, {"u": "train"})
    assert items and not any(it["held_out_template"] for it in items)


def test_year_and_a_day_is_dropped():
    assert cases("imprisoned not more than 1 year and 1 day, or both; and if death results, imprisoned for life.") == []


def test_repeat_needs_a_clean_rule():
    text = "(a) imprisoned not more than 10 years. (b) imprisoned not more than 1 year, and for a second or " \
           "subsequent offense imprisoned not more than 3 years."
    assert not any(c["family"] == "repeat" for c in cases(text))


def test_threshold_needs_a_clean_rule():
    text = "(a) imprisoned not more than 15 years. (b) imprisoned not more than 10 years; but if the amount does " \
           "not exceed $5,000, imprisoned not more than one year."
    assert cases(text) == []
