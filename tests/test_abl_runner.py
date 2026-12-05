import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import abl_runner as A  # noqa: E402

M3_LR = {A.M140: 2e-4, A.F15: 2e-4, A.F3: 1e-4, A.Q3: 1e-4}


def test_plan_has_every_arm_once_and_unique_jobs():
    jobs = A.plan(M3_LR)
    names = [j for _, j, _ in jobs]
    assert len(names) == len(set(names))
    assert {arm.split("-")[0] for _, _, arm in jobs} == {"A1", "A2", "A3", "A4", "A5", "A6", "A9", "P1"}
    counts = {}
    for phase, _, _ in jobs:
        counts[phase] = counts.get(phase, 0) + 1
    # eval: A5 2, A3 3 + 3, A6 2 + 2, P1 3; lr: 3 x 5 groups; train: A1 12, A2 6, A4 6, A9 3
    assert counts == {"eval": 15, "lr": 15, "train": 27}
    assert [j[1] for j in A.eval_jobs()][:2] == ["A5", "A5"]     # decoder problems show first


def test_train_jobs_settings():
    jobs = {j[0]: j for j in A.train_jobs(M3_LR)}
    a1 = jobs["A1-MobileLLM-R1-140M-n2000-s1"]
    assert a1[4] == {"subset": "2000", "rank": None, "full": False, "lr": 2e-4} and a1[3] == 1
    assert jobs["A4-r64-Falcon-H1-1.5B-Instruct-s0"][4]["rank"] == 64
    assert jobs["A4-full-Falcon-H1-1.5B-Instruct-s0"][4]["lr"] == ("sweep", "A4-full")
    assert jobs["A2-Falcon-H1-1.5B-Base-s2"][4]["lr"] == ("sweep", "A2")
    assert all(j[4]["subset"] == "8000" for j in jobs.values() if j[1] != "A1")


def test_commands_carry_the_ablation_flags():
    cmd = A.train_cmd("/pc", A.F15, "/pc/adapters/abl/x", "8000", 2e-5, 0, full=True)
    assert "--full" in cmd and "--grad-ckpt" in cmd and "--rank" not in cmd
    cmd = A.train_cmd("/pc", A.M140, "/o", "2000", 2e-4, 1, rank=4)
    assert cmd[cmd.index("--rank") + 1] == "4" and cmd[cmd.index("--seed") + 1] == "1" and "2000" in cmd
    ev = A.eval_cmd("/pc", A.F15, "/a", 0, "P1-page16k-x-s0", "/items.jsonl", "t42", ["--page-chars", "16000"])
    assert ev[-4:] == ["--corpus", "t42", "--page-chars", "16000"] and "bge-base-t42" in ev[6]
    ev = A.eval_cmd("/pc", A.M140, "/a", 0, "A5-x-s0", "/items.jsonl", "v0", ["--constrained"])
    assert "--corpus" not in ev and ev[-1] == "--constrained" and ev[ev.index("--run-id") + 1] == "abl-A5-x-s0-test"


def test_best_lr_takes_lowest_dev_loss_and_needs_all_runs(tmp_path):
    group = A.lr_group("A9", A.F15_DEEP)
    assert [j[3] for j in group] == A.LORA_LRS
    for (job, *_), losses in zip(group, [[0.02, 0.015], [0.012, 0.013], [0.03]]):
        d = A.adapter_dir(tmp_path, job)
        d.mkdir(parents=True)
        (d / "train_log.jsonl").write_text("".join(json.dumps({"dev_loss": x}) + "\n" for x in losses))
    assert A.best_lr(tmp_path, "A9", A.F15_DEEP) == (2e-4, 0.012)
    assert A.resolve_lr(tmp_path, A.F15_DEEP, {"lr": ("sweep", "A9")}) == 2e-4
    assert A.resolve_lr(tmp_path, A.F15, {"lr": 1e-4}) == 1e-4
    with pytest.raises(ValueError):
        A.best_lr(tmp_path, "A2", A.F15_BASE)


def test_table_renders_eval_lr_and_train_rows():
    groups = {g: {"recovered": 0.5} for g in A.GROUPS}
    rows = [{"job": "A5-x-s0", "arm": "A5", "kind": "eval", "model_id": A.M140, "seed": 0,
             "settings": {"constrained": True}, "groups": groups, "recovered": 0.5, "gpu_hours": {"eval": 0.4}},
            {"job": "lr-A9-x", "arm": "A9", "kind": "lr", "model_id": A.F15_DEEP, "seed": 0, "settings": {"lr": 1e-4},
             "best_dev_loss": 0.0123, "gpu_hours": {"train": 0.5}},
            {"job": "A1-x", "arm": "A1", "kind": "train", "model_id": A.F15, "seed": 2, "settings": {"subset": "2000"},
             "groups": groups, "recovered": 0.5, "t1": {"accuracy": 0.9}, "gpu_hours": {"train": 1, "eval": 2}}]
    text = A.table(rows)
    assert text.count("\n| ") == 4 and "dev loss 0.01230" in text and "| 0.900 | 3.00 |" in text


def test_v2_plan_order_and_settings():
    jobs = A.plan(M3_LR, v2=True)
    phases = [p for p, _, _ in jobs]
    assert phases.count("v2-train") == 24 and phases.count("v2-eval") == 30
    v2 = A.v2_train_jobs(M3_LR)
    assert [j[1] for j in v2[:6]] == ["P2"] * 6 and v2[6][1] == "A1" and v2[-1][1] == "A4"   # priority order
    assert v2[0][4]["data"] == "p2" and v2[6][2] == A.Q3
    assert {j[3] for j in v2 if j[1] == "A4"} == {1, 2}
    ev = A.eval_jobs(seeds=(1, 2))
    assert all(j[0].endswith(f"-s{j[5]}") for j in ev) and {j[5] for j in ev} == {1, 2}
    assert len({j for _, j, _ in jobs}) == len(jobs)


def test_train_cmd_uses_p2_data_and_qwen_micro():
    cmd = A.train_cmd("/pc", A.Q3, "/o", "8000", 1e-4, 0, data="p2")
    assert cmd[5].endswith("train_p2.jsonl") and cmd[7].endswith("train_subsets_p2.json")
    assert cmd[cmd.index("--micro") + 1] == "1"
    assert A.train_cmd("/pc", A.F15, "/o", "8000", 2e-4, 0)[5].endswith("train_v1.jsonl")


def test_attempt_logs_failure_and_moves_on(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "RESULTS", tmp_path)

    def boom():
        raise SystemExit("failed (1): scripts/train_lora.py")
    A.attempt("A9-x-s0", "train", boom, True, {}, False)
    row = json.loads((tmp_path / "failed.jsonl").read_text())
    assert row["job"] == "A9-x-s0" and "train_lora" in row["error"]
    with pytest.raises(SystemExit):
        A.attempt("A9-x-s0", "train", boom, False, {}, False)


def test_clean_resume_keeps_adapter(tmp_path):
    d = A.adapter_dir(tmp_path, "A4-full-x-s0")
    (d / "resume").mkdir(parents=True)
    (d / "adapter").mkdir()
    A.clean_resume(tmp_path, "A4-full-x-s0")
    assert not (d / "resume").exists() and (d / "adapter").exists()


def test_v2_needs_freeze(monkeypatch, tmp_path):
    monkeypatch.setenv("PC_DATA", str(tmp_path))
    monkeypatch.setattr(A, "V2_FROZEN", False)
    monkeypatch.setattr(A.M, "ensure_test_file", lambda *a, **k: (tmp_path / "x", 0))
    monkeypatch.setattr(A.T, "check_sections", lambda *a: None)
    monkeypatch.setattr(A.T, "t42_items", lambda *a: [])
    with pytest.raises(SystemExit):
        A.main(["abl_runner.py", "--v2", "--no-sync"])


def test_check_p2_rejects_other_files(tmp_path):
    for rel in A.P2_SHA256:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    with pytest.raises(ValueError):
        A.check_p2(tmp_path)


def test_git_push_nothing_to_commit_with_untracked_files_is_not_a_failure(monkeypatch, capsys):
    from types import SimpleNamespace
    calls = []

    def sh(cmd, env):
        calls.append(cmd[1])
        if cmd[1] == "commit":
            return SimpleNamespace(returncode=1, stdout="nothing added to commit but untracked files present", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(A.M, "sh", sh)
    A.git_push("x", {})
    assert calls == ["add", "commit", "pull", "push"]
    assert "results pushed" in capsys.readouterr().out


def test_git_push_real_commit_failure_stops(monkeypatch, capsys):
    from types import SimpleNamespace
    calls = []

    def sh(cmd, env):
        calls.append(cmd[1])
        return SimpleNamespace(returncode=1 if cmd[1] == "commit" else 0, stdout="", stderr="error: bad")
    monkeypatch.setattr(A.M, "sh", sh)
    A.git_push("x", {})
    assert calls == ["add", "commit"] and "git FAILED" in capsys.readouterr().out


def test_deep_model_trains_with_micro_1_and_grad_ckpt():
    cmd = A.train_cmd("/pc", A.F15_DEEP, "/out", "2000", 1e-4, 0)
    assert cmd[cmd.index("--micro") + 1] == "1" and "--grad-ckpt" in cmd
    assert cmd[cmd.index("--batch") + 1] == "8"
