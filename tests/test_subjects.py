import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from subjects import Subjects, case_words, core  # noqa: E402

SECTIONS = [
    {"section_id": "18 USC 2312", "unit_id": "c1", "heading": "Transportation of stolen vehicles"},
    {"section_id": "29 USC 629", "unit_id": "c2", "heading": "Criminal penalties"},
    {"section_id": "15 USC 50", "unit_id": "c3", "heading": "Criminal penalties"},
    {"section_id": "15 USC 51", "unit_id": "c3", "heading": "Criminal penalties"},
    {"section_id": "15 USC 60", "unit_id": "c3", "heading": "Theft of trade secrets"},
    {"section_id": "15 USC 61", "unit_id": "c4", "heading": "Theft of trade secrets."},
    {"section_id": "15 USC 70", "unit_id": "c3", "heading": "Reports to the Federal Trade Commission"},
    {"section_id": "15 USC 80", "unit_id": "c4", "heading": "Bribery"},
]
UNITS = {"c1": {"heading": "STOLEN PROPERTY"}, "c2": {"heading": "AGE DISCRIMINATION IN EMPLOYMENT"},
         "c3": {"heading": "FEDERAL TRADE COMMISSION"}, "c4": {"heading": "MISC"}}
SLOTS = [
    {"section_id": "29 USC 629", "unit_id": "c2", "slot": "max_prison_years"},
    {"section_id": "15 USC 50", "unit_id": "c3", "slot": "max_fine_usd"},
    {"section_id": "15 USC 60", "unit_id": "c3", "slot": "max_fine_usd"},
    {"section_id": "15 USC 70", "unit_id": "c3", "slot": "deadline", "anchor": "receiving a report"},
    {"section_id": "15 USC 60", "unit_id": "c3", "slot": "deadline", "anchor": "receiving a report"},
    {"section_id": "15 USC 50", "unit_id": "c3", "slot": "deadline", "anchor": "a hearing"},
    {"section_id": "15 USC 80", "unit_id": "c4", "slot": "max_prison_years"},
    {"section_id": "15 USC 61", "unit_id": "c4", "slot": "max_prison_years"},
]
S = Subjects(SECTIONS, UNITS, SLOTS)


def row(sid, slot="max_prison_years", **kw):
    r = next(x for x in SECTIONS if x["section_id"] == sid)
    return dict(r, slot=slot, **kw)


def test_unique_heading_alone():
    kind, sub = S.subject(row("18 USC 2312"))
    assert kind == "heading" and sub["s"] == "transportation of stolen vehicles"


def test_chapter_alone_when_chapter_has_one_section_with_the_slot():
    kind, sub = S.subject(row("29 USC 629"))
    assert kind == "chapter" and sub["chapter"] == "age discrimination in employment"


def test_heading_shared_in_chapter_is_dropped():
    assert S.subject(row("15 USC 50", "max_fine_usd"))[0] is None


def test_shared_heading_in_chapter_with_other_values_is_dropped():
    assert S.subject(row("15 USC 60", "max_fine_usd"))[0] is None
    assert S.chapter("c3") == "Federal Trade Commission"


def test_one_word_heading_is_not_used_alone():
    assert S.subject(row("15 USC 80"))[0] is None


def test_chapter_case():
    assert S.subject(row("15 USC 70"))[1]["s"] == "reports to the Federal Trade Commission"
    assert case_words("FEDERAL TRADE COMMISSION; PROMOTION OF EXPORT TRADE") == "Federal Trade Commission"
    assert case_words("LABOR-MANAGEMENT REPORTING AND DISCLOSURE PROCEDURE") == \
        "labor-management reporting and disclosure procedure"
    assert case_words("PROTECTION OF UNITED STATES PRESIDENT") == "protection of United States President"


def test_generic_first_part():
    sec = SECTIONS + [{"section_id": "15 USC 90", "unit_id": "c4", "heading": "Penalties; exceptions"}]
    r = dict(sec[-1], slot="max_prison_years")
    assert Subjects(sec, UNITS, SLOTS).subject(r)[0] is None


def test_core_cuts_at_semicolon_and_penalty_tail():
    assert core("Unlawful acts; penalties.") == "Unlawful acts"
    assert core("Possession prohibited; exceptions") == "Possession prohibited"
    assert core("False statements, penalty") == "False statements"
    assert core("Penalties") == "Penalties"


def test_uniqueness_is_checked_on_the_cut_heading():
    sec = SECTIONS + [{"section_id": "15 USC 91", "unit_id": "c1", "heading": "Transportation of stolen vehicles; exceptions"}]
    r = dict(sec[0], slot="max_prison_years")
    assert Subjects(sec, UNITS, SLOTS).subject(r)[0] is None


def test_state_names_keep_capitals():
    assert case_words("ALASKA NATURAL GAS PIPELINE") == "Alaska natural gas pipeline"


def test_deadline_needs_clean_anchor():
    base = row("18 USC 2312", "deadline", anchor_prep="after", fixed_date=False)
    assert S.deadline_subject(dict(base, anchor="receiving a complaint"))[0] == "heading"
    assert S.deadline_subject(dict(base, anchor=None))[0] is None
    assert S.deadline_subject(dict(base, anchor="september 26", fixed_date=True))[0] is None
    assert S.deadline_subject(dict(base, anchor="such notice"))[0] is None
    assert S.deadline_subject(dict(base, anchor="entering into such agreement"))[0] is None
    assert S.deadline_subject(dict(base, anchor="the occurrence thereof"))[0] is None
    assert S.deadline_subject(dict(base, anchor="the entry of a final"))[0] is None
    assert S.deadline_subject(dict(base, anchor="said payment shall become due"))[0] is None
    assert S.deadline_subject(dict(base, anchor="the date under subparagraph (a)"))[0] is None


def test_deadline_chapter_step_needs_unique_event():
    shared = row("15 USC 60", "deadline", anchor="receiving a report", anchor_prep="after", fixed_date=False)
    assert S.deadline_subject(shared)[0] is None
    kind, sub = S.deadline_subject(dict(row("15 USC 50", "deadline"), anchor="a hearing",
                                        anchor_prep="before", fixed_date=False))
    assert kind == "chapter" and sub["prep"] == "before"
    of = dict(row("18 USC 2312", "deadline"), anchor="the filing", anchor_prep="of", fixed_date=False)
    assert S.deadline_subject(of)[1]["prep"] == "after"


def test_lower_first_keeps_proper_starts():
    from subjects import lower_first
    assert lower_first("Theft of livestock") == "theft of livestock"
    assert lower_first("HOME Investment Trust Funds") == "HOME Investment Trust Funds"
    assert lower_first("Palo Alto Battlefield") == "Palo Alto Battlefield"
    assert lower_first("Penalty for failure") == "penalty for failure"



def test_vague_subjects():
    from subjects import Subjects
    heads = ["Penalties for violations", "Sexual abuse", "Aggravated sexual abuse", "Sexual abuse of a minor",
             "Bank fraud", "Bank entries", "Fraud by wire", "Drive-by shooting",
             "Postmaster as lottery agent 11 Section catchline was not amended"]
    secs = [{"section_id": f"18 USC {i}", "unit_id": "u", "heading": h} for i, h in enumerate(heads)]
    s = Subjects(secs, {"u": {"heading": "CRIMES"}})
    assert s.vague("heading", {"h": "Penalties for violations"}) == "no topic word"
    assert s.vague("heading", {"h": "Sexual abuse"}) == "inside other headings"
    assert s.vague("heading", {"h": "Bank fraud"}) is None
    assert s.vague("heading", {"h": "Drive-by shooting"}) is None
    assert s.vague("heading", {"h": heads[-1]}) == "note in heading"
    assert s.vague("chapter", {"h": "Drive-by shooting"}) == "chapter subject"   # all chapter subjects (M1 step 16)
    assert s.vague("heading", {"h": "Drive-by shooting", "anchor": "the later of-"}) == "event cut off"
