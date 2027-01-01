import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_analysis as H  # noqa: E402


def ans(v, cites=("a",)):
    return {"name": "answer_with_citations", "arguments": {"claims": [{"slot": "s", "value": v}], "citations": list(cites)}}


def test_disagree_compares_claims_not_citations():
    k = H.answer_key
    assert not H.disagree([k(ans(5)), k(ans("5", ("b",))), k(ans(5))])
    assert H.disagree([k(ans(5)), k(ans(6)), k(ans(5))])
    assert H.disagree([k(ans(5)), k({"name": "abstain", "arguments": {}}), k(ans(5))])
    assert H.disagree([None, None, None]) and H.disagree([k(ans(5)), None, k(ans(5))])


def test_detector_learns_condition_wording():
    det = H.T4Detector(["what is the term if the amount is 5", "does it apply if no one dies", "what is the fine for x",
                        "what is the deadline for y"], [1, 1, 0, 0])
    assert det("what is the term if the amount is 9") and not det("what is the fine for z")


def test_evaluate_scores_costs_and_random_control():
    kind = np.array(["T2", "T3", "T4", "T5"])
    small, front = np.array([1, 1, 0, 1.0]), np.ones(4)
    w = [np.ones(4)]
    r = H.evaluate(small, front, [0, 0, 1, 0], np.full(4, 0.5), 2.0, 3, kind, w)
    assert r["score"] == 1 and r["escalated"] == 0.25
    assert r["minus"]["small"]["point"] == 0.25 and r["minus"]["frontier"]["point"] == 0
    assert r["minus"]["random"]["point"] == pytest.approx(1 - (0.75 + 0.25 * 0.25))
    assert r["usd_per_solved"]["0.5"] == pytest.approx((H.M.GPU_PRICE * 2 * 3 / 0.5 + 0.5) / 4)
