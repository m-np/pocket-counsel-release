import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sample_sections import sample, skeleton  # noqa: E402


def make_rows():
    rows = []
    for t in (15, 18, 29):
        for i in range(10):
            rows.append({"title": t, "section_id": f"{t} USC {i}", "status": "active", "text": "x"})
        rows.append({"title": t, "section_id": f"{t} USC 99", "status": "active", "text": ""})
        rows.append({"title": t, "section_id": f"{t} USC 98", "status": "repealed", "text": ""})
        rows.append({"title": t, "section_id": None, "status": "repealed", "text": ""})
    return rows


def test_sample_composition_and_determinism():
    rows = make_rows()
    a, b = sample(rows, 1), sample(rows, 1)
    assert [r["section_id"] for r in a] == [r["section_id"] for r in b]
    assert len(a) == 20
    active = [r for r in a if r["status"] == "active"]
    assert all(r["text"] for r in active)
    assert sorted({r["title"] for r in active}) == [15, 18, 29]
    assert all(sum(r["title"] == t for r in active) == 6 for t in (15, 18, 29))
    inactive = [r for r in a if r["status"] != "active"]
    assert len(inactive) == 2 and all(r["section_id"] for r in inactive)


def test_skeleton():
    assert skeleton("Lead in\n(a) x\n(1) (A) y\n(b) z") == "(a) (1) (A) (b)"
    assert skeleton("plain") == "(no labels)"


def test_sample_refs_spread_and_context():
    from sample_sections import context, sample_refs
    rows = [{"title": t, "section_id": f"{t} USC {i}", "text": f"see section {i}0 here",
             "refs_text": [f"{t} USC {i}0"]} for t in (15, 18, 29) for i in range(1, 12)]
    pairs = sample_refs(rows, 1)
    assert len(pairs) == 20 and pairs == sample_refs(rows, 1)
    assert [sum(r["title"] == t for r, _ in pairs) for t in (15, 18, 29)] == [7, 7, 6]
    assert all(ref in r["refs_text"] for r, ref in pairs)
    assert context("as defined in section 78o–3 of this title", "15 USC 78o-3") == \
        "as defined in section **78o–3** of this title..."
    assert context("section 178 only", "15 USC 78") == "(number not found in text)"
