import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t3_strata as S  # noqa: E402


def test_strata_split_by_scope_and_page():
    texts = {"a": "imprisoned 5 years", "b": "imprisoned 9 years", "c": "word " * 2000 + "\nimprisoned 9 years"}
    units = {"a": "ch1", "b": "ch1", "c": "ch2"}
    src = "imprisoned 5 years | imprisoned 9 years"
    items = [{"type": "T3", "source_text": src, "gold": {"required": ["a", "b"]}},
             {"type": "T3", "source_text": src, "gold": {"required": ["a", "c"]}},
             {"type": "T2", "source_text": src, "gold": {"required": ["a"]}}]
    out = S.strata(items, np.array([[1, 0, 1], [0, 0, 1], [1, 1, 1]]), [0, 1], units, texts)
    assert out["same"]["page 1"]["success"] == 0.5 and out["same"]["page 1"]["items"] == 1
    assert out["cross"]["later page"]["items_failed_in_all_runs"] == 1   # job 2 is not in the pool
    assert set(out["cross"]) == {"later page"}
