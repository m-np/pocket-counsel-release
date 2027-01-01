import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import baseline_runner as B  # noqa: E402


def test_jobs_and_revisions():
    from adapters import MODEL_REVISIONS
    assert len(B.jobs("b1")) == 5 and len(B.jobs("pilot")) == len(B.jobs("c2")) == 8
    assert [j[1] for j in B.jobs("c2")] == ["rtr"] * 4 + ["agent"] * 4
    assert all(j[2] in MODEL_REVISIONS for p in B.PHASES for j in B.jobs(p))
    m3 = {r["job"] for r in B.load(B.T.M3_ROWS)}
    assert all(j[0][3:] in m3 for j in B.jobs("b1"))


def test_commands():
    m = "Qwen/Qwen2.5-3B-Instruct"
    b1 = B.command("b1", m, "j", "/d", "test", "/i")
    assert "/d/adapters/m3/Qwen2.5-3B-Instruct-s0/adapter" in b1
    assert B.command("agent", m, "j", "/d", "test", "/i")[4] == "none"
    assert "--tools-in-prompt" in B.command("agent", m, "j", "/d", "test", "/i") and "--tools-in-prompt" not in b1
    assert "scripts/rtr_eval.py" in B.command("rtr", m, "j", "/d", "dev", "/i")


def test_price():
    assert B.price_for("NVIDIA RTX A6000") == 0.35 and B.price_for("x", "0.5") == 0.5
    with pytest.raises(SystemExit):
        B.price_for("NVIDIA L4")


def test_pilot_items_cover_types():
    dev = [{"item_id": f"{t}-{i}", "type": t} for t in ("T2", "T3", "T4", "T5") for i in range(5)]
    got = B.pilot_items(dev)
    assert len(got) == 10 and {x["type"] for x in got} == {"T2", "T3", "T4", "T5"}


def test_projection_and_remaining():
    rows = [{"phase": "pilot", "job": "pilot-rtr-a", "step_hours": 0.1, "n": 10},
            {"phase": "pilot", "job": "pilot-agent-a", "step_hours": 1.0, "n": 10}]
    p = B.project(rows, 100)
    assert p == {"c2-rtr-a": pytest.approx(1.0), "c2-agent-a": pytest.approx(10.0)}
    assert B.remaining(p, [{"job": "c2-rtr-a"}], {"c2-agent-a": 4.0}) == pytest.approx(6.0)


def test_wall_hours_falcon_limit():
    p = {"c2-agent-Falcon": 100.0, "c2-agent-Q": 20.0}
    assert B.wall_hours(p, [], 3) == pytest.approx(100.0)       # one Falcon part at a time
    assert B.wall_hours(p, [{"job": "c2-agent-Falcon"}], 2) == pytest.approx(10.0)


def test_next_part_limits_falcon():
    f, q = ("a", "agent", "tiiuae/Falcon-H1", 0), ("b", "agent", "Qwen", 0)
    assert B.MAX_FALCON == 1
    assert B.next_part([f, q], []) == 0
    assert B.next_part([f, q], [("a", "agent", "tiiuae/Falcon-H1", 1)]) == 1
    assert B.next_part([f], [f]) is None and B.next_part([], []) is None


def test_failed_part_runs_alone():
    f, q, r = ("a", "agent", "tiiuae/Falcon-H1", 0), ("b", "rtr", "Qwen", 1), ("c", "rtr", "Gemma", 0)
    alone = {q}
    assert B.next_part([q, r], [f], alone) == 1          # the retried part waits; others go first
    assert B.next_part([q], [f], alone) is None          # it waits for an idle GPU
    assert B.next_part([q, r], [], alone) == 0           # idle: it starts
    assert B.next_part([r], [q], alone) is None          # and nothing starts beside it


def test_model_sets():
    assert len(set(B.C2_REST) | set(B.C2_MODELS)) == 17 and not set(B.C2_REST) & set(B.C2_MODELS)
    from m4_analysis import ALL_PARAMS
    assert set(B.C2_REST) | set(B.C2_MODELS) == set(ALL_PARAMS)
    from adapters import MODEL_REVISIONS
    assert all(m in MODEL_REVISIONS for m in B.C2_REST)
    B.C2_SET = "rest"
    try:
        assert len(B.jobs("c2")) == 26 and B.jobs("pilot")[0][0] == "pilot-rtr-Qwen2.5-0.5B-Instruct"
    finally:
        B.C2_SET = "four"


def test_pilot_done_only_for_same_workers():
    rows = [{"job": "pilot-x"}, {"job": "c2-x"}]
    assert B.is_done(rows, "pilot-x", "pilot", 1) and not B.is_done(rows, "pilot-x", "pilot", 3)
    assert B.is_done(rows, "c2-x", "c2", 3)


def test_merge_keeps_order_and_drops_out_of_memory(tmp_path):
    import json
    for k, recs in enumerate([[("a", "answered"), ("c", "infra_failed")], [("b", "abstained")]]):
        d = tmp_path / str(k)
        d.mkdir()
        (d / "j.items.jsonl").write_text("".join(json.dumps({"item_id": i, "status": s}) + "\n" for i, s in recs))
        (d / "j.steps.jsonl").write_text("".join(json.dumps({"item_id": i, "step": 1}) + "\n" for i, s in recs if s != "infra_failed"))
    left = B.merge([tmp_path / "0", tmp_path / "1"], tmp_path, "j", [{"item_id": i} for i in "abc"])
    assert left == 1
    assert [r["item_id"] for r in B.load(tmp_path / "j.items.jsonl")] == ["a", "b"]
    assert [r["item_id"] for r in B.load(tmp_path / "j.steps.jsonl")] == ["a", "b"]


def test_tag_separates_paths(monkeypatch):
    monkeypatch.setattr(B, "NAME", "baselines-a100")
    assert "/d/runs/baselines-a100" in B.command("agent", "Qwen/Qwen2.5-3B-Instruct", "j", "/d", "test", "/i")
    calls = []
    monkeypatch.setattr(B, "push_branch", lambda pc, job: calls.append("hf"))
    monkeypatch.setattr(B.M, "sh", lambda cmd, env: calls.append(cmd) or type("R", (), {"returncode": 0})())
    B.sync("j", {"PC_DATA": "/d"})
    assert calls[0] == "hf" and calls[1] == ["git", "add", "results/baselines-a100"]


def test_merge_keeps_items_already_run_alone(tmp_path):
    import json
    def write(d, ends, steps):
        d.mkdir(exist_ok=True)
        (d / "j.items.jsonl").write_text("".join(json.dumps({"item_id": i, "status": s}) + "\n" for i, s in ends))
        (d / "j.steps.jsonl").write_text("".join(json.dumps({"item_id": i, "step": n}) + "\n" for i, n in steps))
    out, part = tmp_path / "out", tmp_path / "part"
    write(part, [("a", "answered"), ("b", "infra_failed"), ("c", "infra_failed")], [("a", 1)])
    write(out, [("a", "answered"), ("b", "abstained")], [("a", 1), ("b", 1), ("b", 2), ("c", 1)])
    for _ in range(2):      # a second restart changes nothing
        assert B.merge([out, part], out, "j", [{"item_id": i} for i in "abc"]) == 1
        assert [(s["item_id"], s["step"]) for s in B.load(out / "j.steps.jsonl")] == [("a", 1), ("b", 1), ("b", 2)]
        assert [r["status"] for r in B.load(out / "j.items.jsonl")] == ["answered", "abstained"]
