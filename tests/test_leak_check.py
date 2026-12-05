import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leak_check import grams, overlap, report, result_texts, words  # noqa: E402

BOILER = "shall be fined under this title or imprisoned not more than five years or both"


def test_words_and_grams():
    ws = words("Whoever, in 18 U.S.C. 1001-A, LIES")
    assert ws == ["whoever", "in", "18", "u", "s", "c", "1001", "a", "lies"]
    assert len(grams(words(BOILER))) == len(words(BOILER)) - 12
    assert grams(["a"] * 5) == set()


def test_overlap_share_and_longest_run():
    train = grams(words("intro text " + BOILER + " outro"))
    ws = words("A new offense. Whoever does it " + BOILER + ". Then other words follow here.")
    share, run, start = overlap(ws, train)
    assert run == len(words(BOILER))
    assert " ".join(ws[start:start + run]) == " ".join(words(BOILER))
    assert 0 < share < 1


def test_no_overlap():
    assert overlap(words("one two three"), grams(words(BOILER))) == (0.0, 0, 0)
    assert overlap(words(BOILER), set())[0] == 0.0


def test_report_counts_and_examples():
    train = grams(words(BOILER))
    lines, rows = report("test", [("a", "x " + BOILER), ("b", "nothing shared here at all")], train)
    assert lines[0] == "test: 2 documents, 1 share a 13-gram with train"
    assert any("a: 15 words" in line for line in lines)


def test_result_texts():
    s = {"tool": "search", "hits": [{"section_id": "18 USC 1", "heading": "H", "snippet": "s"}]}
    r = {"tool": "read_section", "section_id": "18 USC 2", "heading": "H2", "text": "t"}
    assert result_texts(s) == [("18 USC 1", "H s")]
    assert result_texts(r) == [("18 USC 2", "H2 t")]
    assert result_texts({"tool": "abstain", "accepted": True}) == []
