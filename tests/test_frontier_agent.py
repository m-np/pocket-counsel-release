import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import frontier_agent as F  # noqa: E402


class Log:
    def __init__(self):
        self.steps, self.items = [], []

    def step(self, r):
        self.steps.append(r)

    def item(self, r):
        self.items.append(r)


def test_cost_uses_list_prices():
    steps = [{"tokens": {"prompt": 1_000_000, "completion": 100_000}}]
    assert F.cost(steps) == (1_000_000, 100_000, pytest.approx(3.0))


def test_api_error_retries_and_drops_failed_attempt():
    calls = []

    def run_one(item, buf):
        calls.append(1)
        buf.step({"try": len(calls)})
        if len(calls) < 3:
            raise ConnectionError("reset")
        buf.item({"item_id": item["item_id"]})
        return {"ok": True}
    log = Log()
    assert F.run_one_with_api_retries(run_one, {"item_id": "x"}, log, sleep=lambda s: None) == {"ok": True}
    assert log.steps == [{"try": 3}] and len(log.items) == 1


def test_api_error_stops_after_last_retry():
    def run_one(item, buf):
        raise TimeoutError("api")
    with pytest.raises(TimeoutError):
        F.run_one_with_api_retries(run_one, {"item_id": "x"}, Log(), sleep=lambda s: None)
