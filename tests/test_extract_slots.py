import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from extract_slots import anchor, extract, lead_ins, level, scan_line  # noqa: E402
from scoring import normalize  # noqa: E402


def slots(text):
    return [(s, v) for s, v, _ in scan_line(normalize(text))]


@pytest.mark.parametrize("text, expected", [
    ("shall file not later than 30 days after notice", [("deadline", {"number": 30, "unit": "days"})]),
    ("within thirty days after receipt", [("deadline", {"number": 30, "unit": "days"})]),
    ("before the end of the 60-day period", [("deadline", {"number": 60, "unit": "days"})]),
    ("not later than 1 year after", [("deadline", {"number": 1, "unit": "years"})]),
    ("within 5 business days", [("deadline", {"number": 5, "unit": "days"})]),
    ("shall be fined not more than $5,000", [("max_fine_usd", 5000)]),
    ("a fine not exceeding $100,000,000 if a corporation", [("max_fine_usd", 100000000)]),
    ("a civil penalty of not more than $10,000", [("amount_usd", 10000)]),
    ("subject to a penalty not to exceed $500", [("amount_usd", 500)]),
    ("imprisoned not more than five years", [("max_prison_years", 5)]),
    ("imprisonment for not more than 20 years", [("max_prison_years", 20)]),
    ("imprisoned for any term of years or for life", [("max_prison_years", "life")]),
    ("imprisoned not less than 2 years", [("min_prison_years", 2)]),
    ("the fee is $1,500", [("amount_usd", 1500)]),
    ("shall be fined under this title", []),
    ("for a period of not more than 5 years after", []),
    ("life insurance within the meaning of", []),
    ("the 2 parties", []),
])
def test_scan_line(text, expected):
    assert slots(text) == expected


def test_fine_and_prison_in_one_line():
    got = slots("shall be fined not more than $250,000, imprisoned not more than 5 years, or both")
    assert ("max_fine_usd", 250000) in got and ("max_prison_years", 5) in got
    assert not any(s == "amount_usd" for s, _ in got)


def test_extract_skips_unusable_and_counts_distinct_values():
    rows = [{"section_id": "15 USC 1", "title": 15, "unit_id": "u", "heading": "h", "status": "active",
             "text": "(a) imprisoned not more than 5 years\n(b) imprisoned not more than 10 years"},
            {"section_id": "15 USC 2", "title": 15, "unit_id": "u", "heading": "h", "status": "active",
             "text": "(a) not later than 30 days\n(b) not later than 30 days"},
            {"section_id": "15 USC 3", "title": 15, "unit_id": "u", "heading": "h", "status": "repealed",
             "text": "within 9 days"}]
    out = extract(rows, {"u": "test"})
    assert {s["section_id"] for s in out} == {"15 USC 1", "15 USC 2"}
    assert [s["distinct_in_section"] for s in out if s["section_id"] == "15 USC 1"] == [2, 2]
    assert [s["distinct_in_section"] for s in out if s["section_id"] == "15 USC 2"] == [1, 1]
    assert out[1]["label"] == "(b)" and out[0]["split"] == "test"


def anchor_of(text):
    line = normalize(text)
    span = next(sp for slot, _, sp in scan_line(line) if slot == "deadline")
    return anchor(line, line.index(span) + len(span))


@pytest.mark.parametrize("text, expected", [
    ("not later than 30 days after receiving a complaint, the Secretary", ("after", "receiving a complaint", False)),
    ("not later than 6 months after the date of the first filing (within the meaning", ("after", "the date of the first filing", False)),
    ("within 180 days after September 26, 1973, submit", ("after", "september 26", True)),
    ("within 30 days after the date of enactment of this Act", ("after", "the date of enactment of this act", True)),
    ("within 10 days after (A) the date of the last action or (B) later", ("after", "the date of the last action", False)),
    ("shall act within 30 days.", (None, None, False)),
    ("within 90 days after the occurrence thereof: Provided, That", ("after", "the occurrence thereof", False)),
])
def test_anchor(text, expected):
    assert anchor_of(text) == expected


def test_level_letter_or_roman():
    assert level("a", {}) == 1 and level("1", {}) == 2 and level("A", {}) == 3
    assert level("i", {}) == 4 and level("ii", {}) == 4 and level("I", {}) == 5
    assert level("i", {1: "h"}) == 1 and level("I", {3: "H"}) == 3
    assert level("v", {1: "h"}) == 4


def test_lead_ins_follow_nesting():
    lines = ["No action may be commenced after the earlier of—",
             "(1) six years after the breach, or",
             "(2) three years after the earliest date—",
             "(A) on which the plaintiff had knowledge; or",
             "(B) on which a report was filed;",
             "(h) Eighth—",
             "(i) Ninth—",
             "(1) first item",
             "(i) roman item"]
    got = lead_ins(lines)
    assert got[0] == [] and got[1] == [lines[0]]
    assert got[3] == got[4] == [lines[0], lines[2]]
    assert got[5] == [lines[0]]
    assert got[7] == [lines[0], lines[6]]
    assert got[8] == [lines[0], lines[6]]


def test_extract_adds_lead_and_anchor():
    rows = [{"section_id": "15 USC 1", "title": 15, "unit_id": "u", "heading": "h", "status": "active",
             "text": "(a) The Secretary shall—\n(1) act not later than 30 days after receiving a complaint; and"}]
    [s] = extract(rows, {"u": "train"})
    assert s["lead"] == ["(a) The Secretary shall—"]
    assert (s["anchor_prep"], s["anchor"], s["fixed_date"]) == ("after", "receiving a complaint", False)


def test_count_only_values_make_sections_ambiguous():
    import extract_slots as ex
    rows = [{"section_id": s, "title": "18", "unit_id": "u", "heading": "h", "status": "active", "text": t}
            for s, t in [
                ("15 USC 1", "punished by fine not exceeding $100,000,000 if a corporation, or, if any other "
                             "person, $1,000,000, or by imprisonment not exceeding 10 years"),
                ("18 USC 1368", "imprisoned not more than 1 year. If the offense disables the animal, the maximum "
                                "term of imprisonment shall be 10 years."),
                ("18 USC 36", "shall be punished by a term of no more than 25 years, by fine under this title. "
                              "be punished by death or imprisonment for any term of years or for life"),
                ("18 USC 9", "shall be fined not more than $5,000 or imprisoned not more than 2 years, or both")]]
    got = {(f["section_id"], f["slot"]): f["distinct_in_section"] for f in ex.extract(rows, {"u": "test"})}
    assert got[("15 USC 1", "max_fine_usd")] == 2
    assert got[("18 USC 1368", "max_prison_years")] == 2
    assert got[("18 USC 36", "max_prison_years")] == 2
    assert got[("18 USC 9", "max_fine_usd")] == 1 and got[("18 USC 9", "max_prison_years")] == 1
    assert not any(f["value"] in (1000000, 25) and f["slot"] != "amount_usd" for f in ex.extract(rows, {"u": "test"}))


def test_multiplied_maximum_makes_section_ambiguous():
    import extract_slots as ex
    rows = [{"section_id": "18 USC 506", "title": "18", "unit_id": "u", "heading": "h", "status": "active",
             "text": "(a) shall be imprisoned not more than 5 years.\n(b) the penalties shall be two times the "
                     "maximum fine, and 3 times the maximum term of imprisonment, or both"}]
    got = [f for f in ex.extract(rows, {"u": "dev"}) if f["slot"] == "max_prison_years"]
    assert [f["value"] for f in got] == [5] and got[0]["distinct_in_section"] == 2
