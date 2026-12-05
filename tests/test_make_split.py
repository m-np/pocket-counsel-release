import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_split import RATIOS, edge_report, make_split, split_title, usable  # noqa: E402


def rows():
    out = []
    for t in (15, 18):
        for ch in range(30):
            for s in range(1 + ch % 7):
                out.append({"title": t, "unit_id": f"t{t}/ch{ch}", "section_id": f"{t} USC {ch}{s:02d}",
                            "status": "active", "text": "x", "refs_out": [], "refs_text": []})
    out.append({"title": 15, "unit_id": "t15/ch99", "section_id": "15 USC 9999", "status": "repealed",
                "text": "", "refs_out": [], "refs_text": []})
    out.append({"title": 18, "unit_id": "t18/ch98", "section_id": "18 USC 9998", "status": "active",
                "text": "", "refs_out": [], "refs_text": []})
    return out


def test_deterministic_and_seed_matters():
    assert make_split(rows(), 1) == make_split(rows(), 1)
    assert make_split(rows(), 1) != make_split(rows(), 2)


def test_every_usable_chapter_once_and_unusable_left_out():
    units = make_split(rows())
    assert set(units) == {r["unit_id"] for r in usable(rows())}
    assert "t15/ch99" not in units and "t18/ch98" not in units
    assert set(units.values()) == set(RATIOS)


def test_shares_are_close_within_each_title():
    r = usable(rows())
    units = make_split(r)
    for t in (15, 18):
        mine = [x for x in r if x["title"] == t]
        got = Counter(units[x["unit_id"]] for x in mine)
        for s, ratio in RATIOS.items():
            assert abs(got[s] / len(mine) - ratio) < 0.05


def test_one_big_chapter_does_not_tilt_test():
    sizes = {"big": 190, **{f"c{i}": 10 for i in range(20)}}
    out = split_title(sizes, 3)
    assert out["big"] == "train"


def test_edge_report_counts_same_split_and_crossing():
    base = {"status": "active", "text": "x", "title": 15, "refs_text": []}
    r = [{**base, "section_id": "a", "unit_id": "u1", "refs_out": ["b", "c", "z"]},
         {**base, "section_id": "b", "unit_id": "u1", "refs_out": []},
         {**base, "section_id": "c", "unit_id": "u2", "refs_out": []}]
    assert edge_report(r, {"u1": "train", "u2": "test"}) == ({"train": 1}, 1)
