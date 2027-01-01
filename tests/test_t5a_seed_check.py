import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t5a_seed_check as t  # noqa: E402


def _steps(path, rows):
    path.write_text("".join(json.dumps({"item_id": i, "step": k, "parsed_call": {"name": n} if n else None}) + "\n"
                            for i, k, n in rows))


def test_report_counts_final_actions_and_shared_failures(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps(d) + "\n" for d in [
        {"item_id": "a", "type": "T5", "t5_kind": "A"}, {"item_id": "b", "type": "T5", "t5_kind": "A"},
        {"item_id": "c", "type": "T5", "t5_kind": "B"}]))
    _steps(tmp_path / "m3-m-s0-test.steps.jsonl", [("a", 1, "search"), ("a", 2, "abstain"), ("b", 2, "answer_with_citations"), ("b", 1, "search")])
    _steps(tmp_path / "m3-m-s1-test.steps.jsonl", [("a", 1, "search"), ("a", 2, None), ("b", 1, "abstain"), ("c", 1, "search")])
    _steps(tmp_path / "m3-m-s2-test.steps.jsonl", [("a", 1, "abstain"), ("b", 1, "read_section")])
    out = tmp_path / "out.json"
    assert t.main(["x", str(items), str(tmp_path), str(out), "m"]) == 0
    r = json.loads(out.read_text())
    assert r["n_t5a"] == 2
    assert r["m"]["s0"]["final_action"] == {"abstain": 1, "answer_with_citations": 1}
    assert r["m"]["s1"]["final_action"] == {"invalid": 1, "abstain": 1}
    assert r["m"]["not_abstained"] == [1, 1, 1]
    assert r["m"]["shared"] == {"s0&s1": 0, "s0&s2": 1, "s1&s2": 0, "all": 0}
