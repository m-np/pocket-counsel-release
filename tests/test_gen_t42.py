import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_items import item_id  # noqa: E402
from gen_t42 import dev_t5a_sections, keep, needed  # noqa: E402


def t5a(sid, slot, split):
    return {"item_id": item_id("T5A", sid, slot), "t5_kind": "A", "split": split}


OUTSIDE = [{"section_id": "42 USC 1", "title": 42}, {"section_id": "42 USC 2", "title": 42},
           {"section_id": "26 USC 1", "title": 26}, {"section_id": None, "title": 42}]


def test_dev_t5a_sections_recovers_source_sections_of_one_title_and_split():
    items = [t5a("42 USC 1", "deadline", "dev"), t5a("42 USC 2", "max_fine_usd", "train"),
             t5a("26 USC 1", "deadline", "dev"), {"item_id": "t5b-x", "t5_kind": "B", "split": "dev"}]
    assert dev_t5a_sections(items, OUTSIDE) == ["42 USC 1"]
    assert dev_t5a_sections(items, OUTSIDE, split="train") == ["42 USC 2"]
    assert dev_t5a_sections(items, OUTSIDE, title="26") == ["26 USC 1"]


def item(split, required=(), read_first=None, optional=()):
    gold = {"required": list(required), "optional": list(optional)}
    if read_first:
        gold = {"action": "abstain", "read_first": list(read_first)}
    return {"split": split, "gold": gold}


def test_needed_joins_required_optional_and_read_first():
    assert needed(item("test", ["42 USC 1"], optional=["42 USC 2"])) == {"42 USC 1", "42 USC 2"}
    assert needed(item("test", read_first=["42 USC 3"])) == {"42 USC 3"}


def test_keep_only_test_items_wholly_in_title_and_not_excluded():
    a = item("test", ["42 USC 1"])
    b = item("test", ["42 USC 1", "18 USC 1"])        # mixed titles: out
    c = item("train", ["42 USC 1"])                   # not test: out
    d = item("test", ["42 USC 9"])                    # excluded section: out
    e = item("test", read_first=["42 USC 5"])         # T5 B shape: in
    f = item("test", ["18 USC 1"])                    # other title: out
    g = item("test")                                  # no section: out
    assert keep([a, b, c, d, e, f, g], {"42 USC 9"}) == [a, e]


def test_t5a_recheck_drops_items_whose_search_shows_a_similar_heading():
    from gen_t42 import t5a_recheck
    outside = [{"section_id": "7 USC 1", "title": 7, "heading": "Sun grant program"},
               {"section_id": "7 USC 2", "title": 7, "heading": "Herring study"}]
    a = dict(t5a("7 USC 1", "deadline", "test"), question="q1")
    b = dict(t5a("7 USC 2", "deadline", "test"), question="q2")
    c = dict(t5a("7 USC 2", "deadline", "train"), question="q3")      # not test: ignored
    heading = {"42 USC 9": "Sun grant program grants", "42 USC 8": "Medicare"}
    hits = {"q1": ["42 USC 9"], "q2": ["42 USC 8"]}
    kept, dropped = t5a_recheck([a, b, c], outside, hits.get, heading)
    assert kept == [b] and dropped == [a["item_id"]]
