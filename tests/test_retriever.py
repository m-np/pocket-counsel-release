import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from retriever import (Retriever, build, chunk_text, evaluate, question_results,  # noqa: E402
                       rank_order, report, rrf, snippet, split_long, tokenize)
from schemas import validator  # noqa: E402


class FakeEncoder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    def encode(self, texts, **kw):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t.replace("Represent this sentence for searching relevant passages: ", "")):
                out[i, zlib.crc32(tok.encode()) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


ROWS = [
    {"section_id": "15 USC 1", "heading": "Filing deadline", "status": "active",
     "text": "(a) A filer shall file not later than 30 days after notice."},
    {"section_id": "15 USC 2", "heading": "Fees", "status": "active",
     "text": "(a) The fee is $1,500.\n(b) The fee for a late filing is $3,000."},
    {"section_id": "18 USC 1001", "heading": "Statements or entries generally", "status": "active",
     "text": "Whoever makes a false statement shall be imprisoned not more than 5 years."},
    {"section_id": "18 USC 3002", "heading": "Courts always open—(Rule)", "status": "active", "text": ""},
    {"section_id": "15 USC 3", "heading": "Repealed", "status": "repealed", "text": ""},
    {"section_id": None, "heading": "Repealed", "status": "repealed", "text": ""},
    {"section_id": "29 USC 1681c-1", "heading": "Long section", "status": "active",
     "text": "\n".join(f"({i}) pension plan rule number {i} applies to every employer." for i in range(60))},
]


@pytest.fixture(scope="module")
def ret(tmp_path_factory):
    d = tmp_path_factory.mktemp("ret")
    sections = d / "sections.jsonl"
    sections.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    build(sections, d / "index", encoder=FakeEncoder())
    return Retriever(sections, d / "index", encoder=FakeEncoder())


def test_tokenize_keeps_section_numbers():
    assert tokenize("See section 1681c–1 and 78o-3, Fee: $1,500.") == \
        ["see", "section", "1681c-1", "and", "78o-3", "fee", "1", "500"]


def test_chunks_respect_size_and_keep_all_words():
    text = "\n".join(["short line"] * 5 + ["word " * 700 + "end. tail"])
    chunks = chunk_text(text, size=300)
    assert all(len(c) <= 300 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    assert chunk_text("a\nb") == ["a\nb"]
    assert all(len(p) <= 50 for p in split_long("x" * 120, 50))


def test_rank_order_and_rrf():
    assert rank_order([1.0, 2.0, 2.0], ["c", "b", "a"]) == [2, 1, 0]
    fused = rrf([[0, 1, 2], [1, 0]], k=60)
    assert fused[0] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 63)
    assert set(rrf([[0, 1, 2]], depth=2)) == {0, 1}


def test_documents_exclude_inactive_empty_and_unaddressable(ret):
    assert ret.ids == ["15 USC 1", "15 USC 2", "18 USC 1001", "29 USC 1681c-1"]
    assert len(set(ret.chunk_doc)) == 4 and len(ret.chunk_body) > 4   # long section has chunks


def test_search_shape_and_hits(ret):
    res = ret.search("deadline to file after notice")
    assert validator("results").is_valid(res)
    assert res["hits"][0]["section_id"] == "15 USC 1"
    assert [h["rank"] for h in res["hits"]] == [1, 2, 3, 4]   # only 4 documents
    assert len({h["section_id"] for h in res["hits"]}) == len(res["hits"])
    assert ret.search("false statement imprisoned", mode="bm25")["hits"][0]["section_id"] == "18 USC 1001"
    assert all(len(h["snippet"]) <= 300 for h in res["hits"])


def test_search_is_deterministic(ret):
    assert ret.search("late filing fee") == ret.search("late filing fee")


def test_snippet_is_best_chunk(ret):
    hit = next(h for h in ret.search("pension plan rule number 59 employer")["hits"]
               if h["section_id"] == "29 USC 1681c-1")
    assert "59" in hit["snippet"]


def test_evaluate(ret):
    qs = [{"qid": "q1", "question": "deadline to file after notice", "gold": ["15 USC 1"]},
          {"qid": "q2", "question": "zzz unrelated", "gold": ["99 USC 1"]}]
    recall, misses = evaluate(ret, qs)
    assert recall["fused"] == pytest.approx(0.5) and [m[0] for m in misses] == ["q2"]


def test_index_refuses_changed_sections(ret, tmp_path):
    sections = tmp_path / "sections.jsonl"
    sections.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    build(sections, tmp_path / "index", encoder=FakeEncoder())
    sections.write_text("".join(json.dumps(r) + "\n" for r in ROWS[:3]))
    with pytest.raises(SystemExit):
        Retriever(sections, tmp_path / "index", encoder=FakeEncoder())


def test_snippet_starts_at_matching_line():
    body = "(1) alpha beta\n(2) gamma delta\n(3) gamma epsilon"
    assert snippet(body, "gamma delta") == "(2) gamma delta\n(3) gamma epsilon"
    assert snippet(body, "nothing here") == body
    assert len(snippet("x " * 400, "x", size=50)) == 50


def test_report_breakdown(ret):
    qs = [{"qid": "q1", "style": "plain", "title": 15, "question": "deadline to file after notice",
           "gold": ["15 USC 1"]},
          {"qid": "q2", "style": "legal", "title": 18, "question": "zzz unrelated", "gold": ["18 USC 1001", "99 USC 1"]}]
    res = question_results(ret, qs)
    assert res[0]["rank"]["fused"] == 1 and res[0]["found"]["fused"] == 1
    assert res[1]["found"]["fused"] == 0.5   # 99 USC 1 can never be found
    text = "\n".join(report(res))
    assert "<-- fused miss" in text and "style plain" in text and "title 18" in text
    assert text.splitlines()[-5].startswith("all")


def test_restrict_hides_other_sections_and_keeps_order(ret):
    full = [h["section_id"] for h in ret.search("deadline to file after notice")["hits"]]
    ret.restrict(["15 USC 2", "18 USC 1001"])
    try:
        got = [h["section_id"] for h in ret.search("deadline to file after notice")["hits"]]
        assert set(got) == {"15 USC 2", "18 USC 1001"}
        assert got == [s for s in full if s in got]
    finally:
        ret.restrict(None)
    assert [h["section_id"] for h in ret.search("deadline to file after notice")["hits"]] == full


def test_gold_first_leads_and_fills_from_fused(ret):
    """A3 gold evidence: given sections take the top ranks in order; fused hits fill the rest."""
    fused = [h["section_id"] for h in ret.search("deadline to file after notice")["hits"]]
    res = ret.search("deadline to file after notice", first=["18 USC 1001", "not a section"])
    ids = [h["section_id"] for h in res["hits"]]
    assert validator("results").is_valid(res)
    assert ids[0] == "18 USC 1001" and ids[1:] == [s for s in fused if s != "18 USC 1001"][:len(ids) - 1]
    assert ret.search("deadline to file after notice", first=[]) == ret.search("deadline to file after notice")
