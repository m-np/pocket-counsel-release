import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_items import gen_t5a, gen_t5b, similar, t5a_candidates  # noqa: E402
from schemas import validator  # noqa: E402

T2 = json.loads((ROOT / "eval" / "templates_t2_v0.json").read_text())["templates"]
T5 = json.loads((ROOT / "eval" / "templates_t5_v0.json").read_text())["templates"]
UNITS = {"u1": {"heading": "SLAVERY"}, "u2": {"heading": "MURDER"}}


def sec(sid, heading, text, unit="u1"):
    return {"section_id": sid, "unit_id": unit, "heading": heading, "text": text, "status": "active"}


def prison(sid, heading, value, split="test", unit="u1", slot="max_prison_years"):
    return {"section_id": sid, "unit_id": unit, "split": split, "slot": slot, "value": value, "line": 0,
            "distinct_in_section": 1, "span": f"imprisoned not more than {value} years", "heading": heading}


def test_t5b_only_where_no_minimum_is_stated():
    sections = [sec("18 USC 1587", "Possession of slaves aboard vessel", "imprisoned not more than 4 years"),
                sec("18 USC 1588", "Transportation of slaves", "imprisoned not less than 2 years nor more than 7 years"),
                sec("18 USC 1111", "Murder in the first degree", "shall be imprisoned for life", unit="u2"),
                sec("18 USC 1589", "Forced labor of children", "imprisoned not more than 20 years")]
    slots = [prison("18 USC 1587", "Possession of slaves aboard vessel", 4),
             prison("18 USC 1588", "Transportation of slaves", 7),
             prison("18 USC 1588", "Transportation of slaves", 2, slot="min_prison_years"),
             prison("18 USC 1111", "Murder in the first degree", "life", unit="u2"),
             prison("18 USC 1589", "Forced labor of children", 20, split="train")]
    items = gen_t5b(sections, UNITS, slots, T5)
    assert sorted(it["source_text"] for it in items) == ["imprisoned not more than 20 years",
                                                         "imprisoned not more than 4 years"]
    assert all(it["t5_kind"] == "B" and it["gold"]["action"] == "abstain" for it in items)
    assert sorted(it["gold"]["read_first"] for it in items) == [["18 USC 1587"], ["18 USC 1589"]]
    assert all(validator("item").is_valid(it) for it in items)
    train = [it for it in items if it["split"] == "train"]
    assert not any(it["held_out_template"] for it in train)


OUT = [sec("27 USC 207", "Penalty for brewer failing to keep records", "fined not more than $1,000", unit="o1"),
       sec("27 USC 208", "Failure to file reports", "fined not more than $500", unit="o1"),
       sec("42 USC 9", "Valves on pipelines", "imprisoned not more than 3 years", unit="o2")]
for i, r in enumerate(OUT):
    r["title"] = int(r["section_id"].split()[0])
OUT_UNITS = {"o1": {"heading": "ALCOHOL"}, "o2": {"heading": "PIPES"}}
CORPUS = [sec("29 USC 439", "Violations and penalties", "failure to file reports fined"),
          sec("15 USC 1", "Records", "keep records")]
DF = Counter({"failure": 50, "file": 80, "reports": 90, "penalty": 40, "failing": 10, "keep": 30,
              "records": 60})


def test_t5a_needs_a_rare_heading_word():
    cands = t5a_candidates(OUT, OUT_UNITS, T2, [r["heading"] for r in CORPUS], DF)
    assert sorted(c["row"]["section_id"] for c in cands) == ["27 USC 207", "42 USC 9"]


def test_t5a_drops_similar_search_hit_and_splits_by_title():
    cands = t5a_candidates(OUT, OUT_UNITS, T2, [r["heading"] for r in CORPUS], DF)
    heading = {"15 USC 1": "Records", "18 USC 9": "Valves on pipelines and gas lines"}
    items, title_split = gen_t5a(cands, lambda q: ["18 USC 9"] if "valves" in q.lower() else ["15 USC 1"],
                                 heading)
    assert len(items) == 1 and "brewer" in items[0]["question"]
    assert items[0]["unit_id"] is None and items[0]["t5_kind"] == "A"
    assert set(title_split) == {27}


def test_similar():
    assert similar("Valves on pipelines", "Valves on pipelines and gas lines")
    assert not similar("Penalty for brewer", "Records")


def test_cap_test_keeps_n_test_and_all_other_items():
    from gen_items import cap_test
    items = [{"item_id": f"t5b-{i:03d}", "split": sp} for i, sp in
             enumerate(["test"] * 80 + ["train"] * 10 + ["dev"] * 5)]
    got = cap_test(items, n=50)
    assert sum(it["split"] == "test" for it in got) == 50
    assert sum(it["split"] != "test" for it in got) == 15
    assert got == cap_test(items, n=50)
    assert cap_test(items[:30], n=50) == items[:30]
