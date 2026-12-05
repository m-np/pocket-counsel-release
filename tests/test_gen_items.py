import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_items import gen_t2  # noqa: E402
from schemas import validator  # noqa: E402

TEMPLATES = json.loads((ROOT / "eval" / "templates_t2_v0.json").read_text())["templates"]
UNITS = {"u1": {"heading": "STOLEN PROPERTY"}, "u2": {"heading": "RIOTS"}, "u3": {"heading": "MISC"}}
SECTIONS = [
    {"section_id": "18 USC 2312", "unit_id": "u1", "heading": "Transportation of stolen vehicles"},
    {"section_id": "18 USC 2313", "unit_id": "u1", "heading": "Sale or receipt of stolen vehicles"},
    {"section_id": "18 USC 2101", "unit_id": "u2", "heading": "Riots"},
    {"section_id": "15 USC 50", "unit_id": "u3", "heading": "Penalties"},
    {"section_id": "15 USC 51", "unit_id": "u3", "heading": "Penalties"},
]


def slot(sid, unit, split, slot="max_prison_years", value=10, line=0, distinct=1, **kw):
    return dict({"section_id": sid, "unit_id": unit, "split": split, "slot": slot, "value": value,
                 "line": line, "distinct_in_section": distinct, "span": "imprisoned not more than 10 years",
                 "heading": next(s["heading"] for s in SECTIONS if s["section_id"] == sid)}, **kw)


SLOTS = [
    slot("18 USC 2312", "u1", "train"),
    slot("18 USC 2312", "u1", "train", line=3),                 # same value again: one item
    slot("18 USC 2313", "u1", "test", value=5),
    slot("18 USC 2101", "u2", "test", value=5),                  # chapter subject
    slot("15 USC 50", "u3", "dev"),                              # generic, shared chapter: dropped
    slot("15 USC 51", "u3", "dev", value=3),
    slot("18 USC 2313", "u1", "test", slot="max_fine_usd", value=1000, distinct=2),   # two values: dropped
    slot("18 USC 2312", "u1", "train", slot="deadline", value={"number": 30, "unit": "days"},
         anchor="receiving notice", anchor_prep="after", fixed_date=False),
]


def items():
    return gen_t2(SECTIONS, UNITS, SLOTS, TEMPLATES)


def test_items_are_valid_and_deduplicated():
    got = items()
    check = validator("item")
    assert all(check.is_valid(it) for it in got)
    keys = sorted((it["gold"]["required"][0], it["gold"]["claims"][0]["slot"]) for it in got)
    # 18 USC 2101 would have a chapter subject ("riots"): dropped since M1 step 16
    assert keys == [("18 USC 2312", "deadline"),
                    ("18 USC 2312", "max_prison_years"), ("18 USC 2313", "max_prison_years")]


def test_questions_use_heading_or_chapter():
    q = {it["gold"]["required"][0] + it["gold"]["claims"][0]["slot"]: it["question"] for it in items()}
    assert "transportation of stolen vehicles" in q["18 USC 2312max_prison_years"]
    assert "18 USC 2101max_prison_years" not in q      # chapter subject dropped (M1 step 16)
    assert "after receiving notice" in q["18 USC 2312deadline"]
    assert all(it["question"][0].isupper() for it in items())


def test_held_out_templates_only_in_test():
    train = gen_t2(SECTIONS, UNITS, [dict(s, split="train") for s in SLOTS], TEMPLATES)
    assert not any(it["held_out_template"] for it in train)
    held = {t["id"] for t in TEMPLATES if t["held_out"]}
    assert all(it["template_id"] not in held for it in train)


def test_test_split_can_draw_held_out_templates():
    secs = SECTIONS + [{"section_id": f"18 USC {n}", "unit_id": "u1", "heading": f"Offense number {''.join(chr(97 + int(d)) for d in str(n))}x"}
                       for n in range(3000, 3060)]
    rows = [{"section_id": s["section_id"], "unit_id": "u1", "split": "test", "slot": "max_prison_years",
             "value": 10, "line": 0, "distinct_in_section": 1, "span": "x", "heading": s["heading"]}
            for s in secs[len(SECTIONS):]]
    got = gen_t2(secs, UNITS, rows, TEMPLATES)
    assert any(it["held_out_template"] for it in got) and not all(it["held_out_template"] for it in got)


def test_deterministic():
    assert items() == items()


def test_fine_dropped_when_section_is_fined_under_title():
    secs = [dict(s) for s in SECTIONS]
    for s in secs:
        if s["section_id"] == "18 USC 2313":
            s["text"] = "fined in accordance with this title, except that the fine shall be not more than $1,000"
    slots = [slot("18 USC 2313", "u1", "test", slot="max_fine_usd", value=1000)]
    assert gen_t2(secs, UNITS, slots, TEMPLATES) == []
    assert len(gen_t2(SECTIONS, UNITS, slots, TEMPLATES)) == 1


def test_fine_dropped_when_section_gives_a_formula():
    secs = [dict(s) for s in SECTIONS]
    for s in secs:
        if s["section_id"] == "18 USC 2313":
            s["text"] = "shall be fined not more than $1,000 or 3 times the value of the thing"
    slots = [slot("18 USC 2313", "u1", "test", slot="max_fine_usd", value=1000)]
    assert gen_t2(secs, UNITS, slots, TEMPLATES) == []


def test_dropping_a_row_changes_no_other_wording():
    secs = SECTIONS + [{"section_id": f"18 USC {n}", "unit_id": "u1",
                        "heading": f"Offense number {''.join(chr(97 + int(d)) for d in str(n))}x"}
                       for n in range(3000, 3030)]
    rows = [{"section_id": s["section_id"], "unit_id": "u1", "split": "test", "slot": "max_prison_years",
             "value": 10, "line": 0, "distinct_in_section": 1, "span": "x", "heading": s["heading"]}
            for s in secs[len(SECTIONS):]]
    full = {it["item_id"]: it["question"] for it in gen_t2(secs, UNITS, rows, TEMPLATES)}
    fewer = {it["item_id"]: it["question"] for it in gen_t2(secs, UNITS, rows[:5] + rows[6:], TEMPLATES)}
    assert len(fewer) == len(full) - 1
    assert all(full[i] == q for i, q in fewer.items())


def test_drop_listed(tmp_path):
    from gen_items import drop_listed
    p = tmp_path / "drop.json"
    p.write_text(json.dumps({"items": {"t2-b": "reason"}}))
    items = [{"item_id": "t2-a"}, {"item_id": "t2-b"}]
    assert drop_listed(items, p) == [{"item_id": "t2-a"}]
    assert drop_listed(items, tmp_path / "missing.json") == items
