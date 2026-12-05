import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from handcheck_sheets import fmt_gold, fmt_value, sample  # noqa: E402


def test_values_show_units():
    assert fmt_value("max_prison_years", 10) == "10 years"
    assert fmt_value("max_prison_years", 1) == "1 year"
    assert fmt_value("max_prison_years", "life") == "life"
    assert fmt_value("max_fine_usd", 250000) == "$250,000"
    assert fmt_value("deadline", {"number": 30, "unit": "days"}) == "30 days"


def test_gold_text():
    assert fmt_gold({"gold": {"action": "abstain"}, "t5_kind": "B"}).startswith("abstain (near miss")
    g = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["x"], "optional": []}
    assert fmt_gold({"gold": g}) == "max_prison_years = 5 years"


def test_sample_share_and_deterministic():
    items = [{"item_id": f"t2-{i:03d}"} for i in range(142)]
    assert len(sample(items, 0.25)) == 36 and sample(items, 0.25) == sample(items, 0.25)
