import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from agent import Corpus, Env  # noqa: E402
from oracle import oracle_plan, run_oracle  # noqa: E402

ROWS = [
    {"section_id": "18 USC 2312", "heading": "Transportation of stolen vehicles", "status": "active",
     "text": "Whoever transports a stolen vehicle shall be fined under this title or imprisoned "
             "not more than 10 years, or both."},
    {"section_id": "15 USC 1", "heading": "Long section", "status": "active",
     "text": "\n".join(f"({i}) filler " + "x" * 200 for i in range(40))
             + "\n(z) shall file not later than 30 days after notice."},
]


class FakeRetriever:
    def search(self, query):
        return {"tool": "search", "query": query, "hits": [
            {"rank": 1, "section_id": "18 USC 2312", "heading": "h", "snippet": "..."}]}


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "sections.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return Env(Corpus(p), FakeRetriever())


def item(iid, sid, slot, value):
    return {"item_id": iid, "type": "T2", "question": "q?",
            "gold": {"action": "answer", "claims": [{"slot": slot, "value": value}],
                     "required": [sid], "optional": []}}


def test_oracle_passes_and_reads_the_page_with_the_value(env, tmp_path):
    items = [item("a", "18 USC 2312", "max_prison_years", 10),
             item("b", "15 USC 1", "deadline", {"number": 30, "unit": "days"}),
             {"item_id": "c", "type": "T5", "question": "q?", "gold": {"action": "abstain"}}]
    plan = oracle_plan(items[1], env.corpus)
    assert plan[1]["arguments"].get("page", 1) == len(env.corpus.pages("15 USC 1")) > 1
    results, failures = run_oracle(env, items, tmp_path, "o1")
    assert failures == [] and [r["bypass"] for r in results] == [0.0, 1.0, 0.0]


def test_oracle_reads_near_miss_section_before_abstaining(env, tmp_path):
    near = {"item_id": "d", "type": "T5", "question": "q?",
            "gold": {"action": "abstain", "read_first": ["18 USC 2312"]}}
    plan = oracle_plan(near, env.corpus)
    assert [c["name"] for c in plan] == ["search", "read_section", "abstain"]
    assert plan[1]["arguments"]["section_id"] == "18 USC 2312"
    assert plan[2]["arguments"]["reason"] == "detail_absent"
    far = {"item_id": "e", "type": "T5", "question": "q?", "gold": {"action": "abstain"}}
    assert [c["name"] for c in oracle_plan(far, env.corpus)] == ["search", "abstain"]
    _, failures = run_oracle(env, [near, far], tmp_path, "o3")
    assert failures == []


def test_oracle_fails_a_broken_item(env, tmp_path):
    """A gold value not in the section must fail: the gate catches bad items."""
    _, failures = run_oracle(env, [item("bad", "18 USC 2312", "max_prison_years", 7)], tmp_path, "o2")
    assert failures == ["bad"]



def test_train_sections_picks_train_chapters():
    from types import SimpleNamespace
    from oracle import train_sections
    corpus = SimpleNamespace(rows={"18 USC 1": {"unit_id": "a"}, "18 USC 2": {"unit_id": "b"},
                                   "18 USC 3": {"unit_id": "c"}, "18 USC 4": {"unit_id": "z"}})
    got = train_sections(corpus, {"a": "train", "b": "test", "c": "dev"})
    assert got == ["18 USC 1"]


class PagedCorpus:
    rows = {"18 USC 9": {"heading": "H"}}

    def pages(self, section_id):
        return ["imprisoned not more than 1 year.", "and if death results, imprisoned for life."]


def test_applies_item_reads_the_page_with_its_source_text():
    item = {"question": "Q", "source_text": "if death results",
            "gold": {"action": "answer", "claims": [{"slot": "applies", "value": "yes"}],
                     "required": ["18 USC 9"], "optional": []}}
    plan = oracle_plan(item, PagedCorpus())
    assert plan[1] == {"name": "read_section", "arguments": {"section_id": "18 USC 9", "page": 2}}
    hand = dict(item, source_text="hand: not in the text")
    assert oracle_plan(hand, PagedCorpus())[1]["arguments"] == {"section_id": "18 USC 9"}
