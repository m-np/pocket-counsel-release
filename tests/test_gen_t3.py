import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_items import gen_t3_compare, gen_t3_finechain, gen_t3_ref  # noqa: E402
from schemas import validator  # noqa: E402

T2 = json.loads((ROOT / "eval" / "templates_t2_v0.json").read_text())["templates"]
T3 = json.loads((ROOT / "eval" / "templates_t3_v0.json").read_text())["templates"]
UNITS = {"u1": {"heading": "THEFT"}, "u2": {"heading": "SENTENCING"}}


def sec(sid, heading, text, unit="u1"):
    return {"section_id": sid, "unit_id": unit, "heading": heading, "text": text, "status": "active"}


def row(sid, heading, value, split="test", unit="u1", slot="max_prison_years", distinct=1):
    return {"section_id": sid, "title": int(sid.split()[0]), "unit_id": unit, "split": split, "slot": slot,
            "value": value, "line": 0, "distinct_in_section": distinct,
            "span": f"imprisoned not more than {value} years", "heading": heading}


SECTIONS = [sec("18 USC 641", "Public money, property or records", "fined under this title or imprisoned not more than 10 years"),
            sec("18 USC 659", "Interstate or foreign shipments by carrier", "fined under this title or imprisoned not more than 10 years"),
            sec("18 USC 667", "Theft of livestock", "fined under this title or imprisoned not more than 5 years"),
            sec("18 USC 668", "Theft of major artwork", "imprisoned not more than 1 year, or for life if death results"),
            sec("18 USC 669", "Theft or embezzlement in connection with health care", "punished as provided in section 667"),
            sec("18 USC 3571", "Sentence of fine", "(3) for a felony, not more than $250,000; (5) ... $100,000", "u2"),
            sec("18 USC 3559", "Sentencing classification of offenses", "Class E felony", "u2")]
SLOTS = [row("18 USC 641", "Public money, property or records", 10),
         row("18 USC 659", "Interstate or foreign shipments by carrier", 10),
         row("18 USC 667", "Theft of livestock", 5)]
SPLIT = {"u1": "test", "u2": "train"}


def test_compare_needs_different_values():
    items = gen_t3_compare(SECTIONS, UNITS, SLOTS, T3)
    pairs = sorted(sorted(it["gold"]["required"]) for it in items)
    assert pairs == [["18 USC 641", "18 USC 667"], ["18 USC 659", "18 USC 667"]]
    assert all(it["gold"]["claims"][0]["value"] == 10 for it in items)
    assert all(validator("item").is_valid(it) for it in items)


def test_compare_respects_max_uses():
    items = gen_t3_compare(SECTIONS, UNITS, SLOTS, T3, max_uses=1)
    assert len(items) == 1


def test_compare_life_is_longest():
    slots = SLOTS[2:] + [row("18 USC 668", "Theft of major artwork", "life")]
    [it] = gen_t3_compare(SECTIONS, UNITS, slots, T3)
    assert it["gold"]["claims"][0]["value"] == "life"


def test_ref_takes_value_from_referenced_section():
    [it] = gen_t3_ref(SECTIONS, UNITS, SLOTS, T2, SPLIT)
    assert it["gold"]["required"] == ["18 USC 669", "18 USC 667"]
    assert it["gold"]["claims"] == [{"slot": "max_prison_years", "value": 5}]
    assert "theft or embezzlement in connection with health care" in it["question"]


def test_ref_needs_same_split():
    secs = SECTIONS[:4] + [sec("18 USC 3570", "Theft of sentencing records", "punished as provided in section 667", "u2")]
    assert gen_t3_ref(secs, UNITS, SLOTS, T2, {"u1": "test", "u2": "test"}) != []
    assert gen_t3_ref(secs, UNITS, SLOTS, T2, {"u1": "test", "u2": "train"}) == []


def test_finechain_train_only_and_class():
    slots = [dict(s, split="train") for s in SLOTS] + [row("18 USC 668", "Theft of major artwork", 1, "train")]
    items = gen_t3_finechain(SECTIONS, UNITS, slots, T3)
    got = {it["gold"]["required"][0]: it["gold"]["claims"][0]["value"] for it in items}
    assert got == {"18 USC 641": 250000, "18 USC 659": 250000, "18 USC 667": 250000}   # 668 mentions death
    assert all(it["gold"]["required"][1:] == ["18 USC 3571", "18 USC 3559"] for it in items)
    assert gen_t3_finechain(SECTIONS, UNITS, SLOTS, T3) == []                          # test split: none


def test_compare_skips_fine_of_section_fined_under_title():
    secs = [sec("18 USC 641", "Public money, property or records", "fined $5,000; otherwise fined under this title"),
            sec("18 USC 659", "Interstate or foreign shipments by carrier", "fined $9,000"),
            sec("18 USC 667", "Theft of livestock", "fined $1,000")]
    slots = [row("18 USC 641", "Public money, property or records", 5000, slot="max_fine_usd"),
             row("18 USC 659", "Interstate or foreign shipments by carrier", 9000, slot="max_fine_usd"),
             row("18 USC 667", "Theft of livestock", 1000, slot="max_fine_usd")]
    [it] = gen_t3_compare(secs, UNITS, slots, T3)
    assert sorted(it["gold"]["required"]) == ["18 USC 659", "18 USC 667"]
    assert "stated" in it["question"]


def test_compare_has_no_deadlines():
    assert not any(t["slot"] == "deadline" for t in T3)
    slots = [dict(row("18 USC 641", "Public money, property or records", {"number": 30, "unit": "days"}, slot="deadline"),
                  anchor="the notice", anchor_prep="after"),
             dict(row("18 USC 667", "Theft of livestock", {"number": 60, "unit": "days"}, slot="deadline"),
                  anchor="the order", anchor_prep="after")]
    assert gen_t3_compare(SECTIONS, UNITS, slots, T3) == []
