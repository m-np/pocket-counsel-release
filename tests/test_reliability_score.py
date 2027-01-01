import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reliability_score as R  # noqa: E402

KIND = np.array(["T2", "T2", "T3", "T4", "T5", "T2 para"])
UNIT = np.array([0, 1, 2, 3, 4, 5])


def test_rates_are_type_balanced_and_skip_t2_para():
    rows = np.array([[1, 0, 1, 0, 1, 0], [1, 1, 1, 0, 1, 1]], dtype=float)
    r = R.rates(rows, KIND, np.ones(6))
    assert r["T2"] == 0.75 and r["T3"] == 1.0 and r["T4"] == 0.0 and r["T5"] == 1.0
    assert r["score"] == pytest.approx((0.75 + 1 + 0 + 1) / 4)


def test_reliability_score_is_gap_closed():
    frontier = np.array([1, 1, 1, 1, 1, 0], dtype=float)                 # S = 1
    untrained = {"m": np.array([0, 0, 0, 0, 1, 1], dtype=float)}           # S = 0.25 (abstains well only)
    trained = {"m": np.array([[1, 1, 1, 0, 1, 0]], dtype=float)}           # S = 0.75
    s = R.analyse(trained, untrained, frontier, KIND, UNIT, 6, draws=200)
    o = s["models"]["m"]
    assert o["gap_closed"]["point"] == pytest.approx((0.75 - 0.25) / (1 - 0.25))
    assert o["share_of_frontier"]["T4"]["point"] == 0.0 and o["weakest"] == "T4"
    lo, hi = o["gap_closed"]["ci95"]
    assert lo <= o["gap_closed"]["point"] <= hi


def test_endpoints_untrained_is_0_frontier_is_1():
    frontier = np.array([1, 1, 1, 1, 1, 1], dtype=float)
    base = np.array([1, 0, 0, 0, 1, 0], dtype=float)
    for trained, want in ((base, 0.0), (frontier, 1.0)):
        s = R.analyse({"m": trained[None, :]}, {"m": base}, frontier, KIND, UNIT, 6, draws=50)
        assert s["models"]["m"]["gap_closed"]["point"] == pytest.approx(want)
