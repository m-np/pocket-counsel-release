"""Train expansion: train_only wordings, variants, title pairs, nested subsets."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from gen_items import gen_t2, gen_t3_compare, gen_t5b, nested_subsets, title_pairs  # noqa: E402
from test_gen_items import SECTIONS, SLOTS, TEMPLATES, UNITS  # noqa: E402

T3 = json.loads((ROOT / "eval" / "templates_t3_v0.json").read_text())["templates"]
T5 = json.loads((ROOT / "eval" / "templates_t5_v0.json").read_text())["templates"]
TRAIN_ONLY = {t["id"] for t in TEMPLATES + T3 + T5 if t.get("train_only")}


def test_template_files_have_train_only_wordings():
    assert TRAIN_ONLY
    assert not any(t["held_out"] for t in TEMPLATES + T3 + T5 if t.get("train_only"))


def test_train_only_never_in_base_draw():
    base = gen_t2(SECTIONS, UNITS, SLOTS, TEMPLATES)
    assert not any(it["template_id"] in TRAIN_ONLY for it in base)


def test_adding_train_only_does_not_change_base():
    without = [t for t in TEMPLATES if not t.get("train_only")]
    assert gen_t2(SECTIONS, UNITS, SLOTS, TEMPLATES) == gen_t2(SECTIONS, UNITS, SLOTS, without)


def test_expand_adds_every_train_wording_to_train_items_only():
    base = gen_t2(SECTIONS, UNITS, SLOTS, TEMPLATES)
    full = gen_t2(SECTIONS, UNITS, SLOTS, TEMPLATES, expand=True)
    assert {it["item_id"] for it in base} <= {it["item_id"] for it in full}
    assert [it for it in full if it["split"] != "train"] == [it for it in base if it["split"] != "train"]
    for s in ("max_prison_years", "deadline"):
        want = {t["id"] for t in TEMPLATES if t["slot"] == s and not t["held_out"]}
        got = {it["template_id"] for it in full if it["split"] == "train" and it["gold"]["claims"][0]["slot"] == s}
        assert got == want
    train = [it for it in full if it["split"] == "train"]
    assert not any(it["held_out_template"] for it in train)
    assert len({it["question"] for it in train}) == len(train)
    assert all(it["item_id"].startswith("t2-") for it in train)


def test_t5b_variants_keep_kind_prefix():
    secs = [{"section_id": "18 USC 2312", "unit_id": "u1", "heading": "Transportation of stolen vehicles",
             "text": "imprisoned not more than 10 years"}]
    rows = [dict(SLOTS[0])]
    full = gen_t5b(secs, UNITS, rows, T5, expand=True)
    assert len(full) == sum(not t["held_out"] for t in T5)
    assert all(it["item_id"].startswith("t5b-") for it in full)


def cmp_rows(n, split="train"):
    secs = [{"section_id": f"18 USC {900 + i}", "unit_id": f"u{i % 3}", "heading": f"Offense type {chr(97 + i)}",
             "text": "imprisoned not more than years"} for i in range(n)]
    rows = [{"section_id": s["section_id"], "unit_id": s["unit_id"], "split": split, "title": "18",
             "slot": "max_prison_years", "value": i + 1, "line": 0, "distinct_in_section": 1,
             "span": "x", "heading": s["heading"]} for i, s in enumerate(secs)]
    units = {f"u{i}": {"heading": f"CHAPTER {i}"} for i in range(3)}
    return secs, units, rows


def test_title_pairs_cross_units_and_skip_base_pairs():
    secs, units, rows = cmp_rows(9)
    base = gen_t3_compare(secs, units, rows, T3)
    extra = title_pairs(secs, units, rows, T3, base)
    assert extra and all(it["split"] == "train" for it in extra)
    have = {frozenset(it["gold"]["required"]) for it in base}
    assert not any(frozenset(it["gold"]["required"]) in have for it in extra)
    unit = {s["section_id"]: s["unit_id"] for s in secs}
    assert any(len({unit[s] for s in it["gold"]["required"]}) == 2 for it in extra)


def test_title_pairs_only_in_train():
    secs, units, rows = cmp_rows(9, split="test")
    assert title_pairs(secs, units, rows, T3, []) == []


def test_compare_any_train_wording_reaches_train_only():
    secs, units, rows = cmp_rows(12)
    got = gen_t3_compare(secs, units, rows, T3, max_uses=11, scope="title", any_train_wording=True)
    assert any(it["template_id"] in TRAIN_ONLY for it in got)
    assert not any(it["held_out_template"] for it in got)


def fake(n_by_type):
    items, rank = [], {}
    for t, n in n_by_type.items():
        for i in range(n):
            iid = f"{t.lower()}-{i:04d}"
            items.append({"item_id": iid, "type": t})
            rank[iid] = 0 if i < n // 2 else 2
    return items, rank


def test_subsets_nested_with_shares_and_base_first():
    items, rank = fake({"T2": 300, "T3": 400, "T4": 40, "T5": 260})
    out = nested_subsets(items, rank, (200, 400, 800))
    sets = [set(out[k]) for k in ("200", "400", "800")]
    assert [len(s) for s in sets] == [200, 400, 800]
    assert sets[0] <= sets[1] <= sets[2]
    for s in sets:
        assert sum(i.startswith("t3-") for i in s) == len(s) * 400 // 1000
    assert all(rank[i] == 0 for i in sets[1])     # 400 fits inside the base half (500)


def test_subset_larger_than_train_fails():
    items, rank = fake({"T2": 10})
    with pytest.raises(ValueError):
        nested_subsets(items, rank, (20,))
