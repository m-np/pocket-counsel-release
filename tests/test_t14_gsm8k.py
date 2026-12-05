import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t14_gsm8k import boxed, correct, gold, to_number, wilson  # noqa: E402

ANSWER = "She has 3 + 4 = 7 apples.\n#### 1,207"


@pytest.mark.parametrize("text,want", [
    ("so \\boxed{12}.", "12"), ("\\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("no box", None), ("\\boxed{12", None)])
def test_boxed(text, want):
    assert boxed(text) == want


@pytest.mark.parametrize("text,want", [
    ("1,207", 1207.0), ("\\$18", 18.0), ("\\text{12} apples", 12.0), ("-3.5", -3.5), ("2 or 3", None), (None, None)])
def test_to_number(text, want):
    assert to_number(text) == want


def test_gold_and_correct():
    assert gold(ANSWER) == 1207.0
    assert correct("... \\boxed{1207}", ANSWER) and correct("\\boxed{1,207.00}", ANSWER)
    assert not correct("1207", ANSWER) and not correct("\\boxed{1208}", ANSWER)


def test_wilson_contains_rate_and_is_ordered():
    lo, hi = wilson(54, 1319)
    assert lo < 54 / 1319 < hi and 0 < lo < hi < 1
