import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_sections.py"
FIXTURE = ROOT / "tests" / "data" / "sections_fixture.xml"


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("sections") / "sections.jsonl"
    subprocess.run([sys.executable, "-I", str(SCRIPT), str(out), str(FIXTURE)],
                   capture_output=True, text=True, check=True)
    return {r["uslm_id"]: r for r in map(json.loads, out.read_text().splitlines())}


def test_rows_found_and_quoted_section_skipped(rows):
    assert list(rows) == ["/us/usc/t97/s1", "/us/usc/t97/s2a–1", "/us/usc/t97/s3",
                          "/us/usc/t97/s4...9", "/us/usc/t97/s10 /us/usc/t97/s11",
                          "/us/usc/t97/s12"]


def test_ids_units_and_status(rows):
    s1, s2 = rows["/us/usc/t97/s1"], rows["/us/usc/t97/s2a–1"]
    assert (s1["section_id"], s1["title"], s1["unit_id"]) == ("97 USC 1", 97, "/us/usc/t97/ch1")
    assert s2["section_id"] == "97 USC 2a-1"
    assert s1["status"] == "active" and s1["is_definition"]
    assert not s2["is_definition"]
    assert rows["/us/usc/t97/s3"]["status"] == "repealed"
    assert rows["/us/usc/t97/s3"]["unit_id"] == "/us/usc/t97/ch2"


def test_unaddressable_entries_have_no_id(rows):
    assert rows["/us/usc/t97/s4...9"]["section_id"] is None
    assert rows["/us/usc/t97/s10 /us/usc/t97/s11"]["section_id"] is None
    assert rows["/us/usc/t97/s10 /us/usc/t97/s11"]["status"] == "omitted"


def test_text_lines_keep_structure(rows):
    assert rows["/us/usc/t97/s1"]["text"].splitlines() == [
        "In this chapter—",
        "(1) the term “filer” has the meaning given in section 2(a); and",
        "(2) see also this section and section 5 of title 98.",
    ]
    assert rows["/us/usc/t97/s2a–1"]["text"].splitlines() == [
        "(a) In general A filer shall—",
        "(1) file not later than 30 days after notice; and",
        "(2) pay the fee under section 1 of this title (not section 77 of this title, see section 3 of title 98),",
        "(3) (A) keep records;",
        "(B) show them,",
        "except as provided in chapter 2.",
        "(b) Fees:",
        "Kind | Fee",
        "Basic | $1,500",
    ]


def test_notes_source_credit_and_heading_excluded(rows):
    text = rows["/us/usc/t97/s1"]["text"]
    assert "Amendment note" not in text and "Quoted" not in text and "Pub. L." not in text
    assert "Definitions" not in text and "§" not in text


def test_refs_out(rows):
    # subsection ref -> section; self ref dropped; other title kept; notes ignored
    assert rows["/us/usc/t97/s1"]["refs_out"] == ["97 USC 2", "98 USC 5"]
    assert rows["/us/usc/t97/s2a–1"]["refs_out"] == []   # chapter refs are not sections


def test_refs_text(rows):
    # tagged refs are not repeated; bare "section 2(a)" skipped (not positive law)
    assert rows["/us/usc/t97/s1"]["refs_text"] == []
    # 97 USC 77 dropped: title 97 was parsed and has no section 77.
    # 98 USC 3 kept: title 98 was not parsed, so it cannot be checked.
    assert rows["/us/usc/t97/s2a–1"]["refs_text"] == ["97 USC 1", "98 USC 3"]


def test_rule_stub_has_empty_text(rows):
    r = rows["/us/usc/t97/s12"]
    assert r["status"] == "active" and r["text"] == "" and r["n_chars"] == 0


def test_n_chars(rows):
    assert all(r["n_chars"] == len(r["text"]) for r in rows.values())


sys.path.insert(0, str(ROOT / "scripts"))
from build_sections import text_refs  # noqa: E402


@pytest.mark.parametrize("text, positive, expected", [
    # "of this title", with subsection lists that are not sections
    ("pursuant to any order issued under section 3363(b), (c), (d), or (g) of this title,",
     False, {"15 USC 3363"}),
    # list of sections, en dashes mapped to hyphens
    ("pursuant to section 78f, 78o–3, or 78q–1 of this title", False,
     {"15 USC 78f", "15 USC 78o-3", "15 USC 78q-1"}),
    ("sections 1681 through 1681x of this title", False, {"15 USC 1681", "15 USC 1681x"}),
    # en dash range vs section number with a dash
    ("payable under sections 9304–9308 of title 31", False, {"31 USC 9304", "31 USC 9308"}),
    ("see section 694–1 of this title", False, {"15 USC 694-1"}),
    # other title
    ("as defined in section 409(k)(1) of title 42", False, {"42 USC 409"}),
    # an Act's own section number is skipped, the U.S.C. cite is kept
    ("section 12 of the Securities Exchange Act of 1934 (15 U.S.C. 78l)", False, {"15 USC 78l"}),
    ("section 3 of this Act", True, set()),
    ("section 5 of such Act", True, set()),
    # U.S.C. note is not a section
    ("(15 U.S.C. 78l note)", False, set()),
    ("(29 U.S.C. 1001(a)(2))", False, {"29 USC 1001"}),
    # bare "section N": this title only in positive-law titles
    ("(as defined in section 2331)", True, {"15 USC 2331"}),
    ("(as defined in section 2331)", False, set()),
    ("Section 1028A and section 1029 apply", True, {"15 USC 1028A", "15 USC 1029"}),
    # "subsection" is not "section"
    ("under subsection (a) of this section", True, set()),
    ("not later than 30 days after notice", True, set()),
])
def test_text_refs(text, positive, expected):
    assert text_refs(text, 15, positive) == expected
