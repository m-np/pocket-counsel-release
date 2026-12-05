import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_runner as M  # noqa: E402
import t42_runner as T  # noqa: E402


def item(i, t="T2"):
    return {"item_id": f"x{i}", "type": t, "split": "test", "question": f"q{i}"}


def manifest(items, sections_text="a\n"):
    return {"items": {it["item_id"]: {"split": "test", "type": it["type"], "sha256": M.sha(M.canon(it))}
                      for it in items},
            "files": {"$PC_DATA/" + T.T42_SECTIONS: M.sha(sections_text)}}


def write(path, items):
    path.write_text("".join(json.dumps(it) + "\n" for it in items))


def test_t42_items_ok_and_sorted(tmp_path):
    items = [item(2), item(1)]
    write(tmp_path / "i.jsonl", items)
    got = T.t42_items(tmp_path / "i.jsonl", manifest(items))
    assert [it["item_id"] for it in got] == ["x1", "x2"]


def test_t42_items_changed_item_fails(tmp_path):
    items = [item(1)]
    m = manifest(items)
    write(tmp_path / "i.jsonl", [dict(item(1), question="other")])
    with pytest.raises(ValueError, match="does not match"):
        T.t42_items(tmp_path / "i.jsonl", m)


def test_t42_items_missing_or_extra_fails(tmp_path):
    items = [item(1), item(2)]
    write(tmp_path / "i.jsonl", items[:1])
    with pytest.raises(ValueError, match="found 1 of 2"):
        T.t42_items(tmp_path / "i.jsonl", manifest(items))
    write(tmp_path / "i.jsonl", items + [item(3)])
    with pytest.raises(ValueError, match="x3"):
        T.t42_items(tmp_path / "i.jsonl", manifest(items))


def test_check_sections(tmp_path):
    (tmp_path / "s.jsonl").write_text("a\n")
    T.check_sections(tmp_path / "s.jsonl", manifest([], "a\n"))
    (tmp_path / "s.jsonl").write_text("b\n")
    with pytest.raises(ValueError, match="not the frozen"):
        T.check_sections(tmp_path / "s.jsonl", manifest([], "a\n"))


ROWS = [{"job": f"M-{n}-s{s}", "model_id": f"org/M-{n}", "seed": s, "adapter_revision": "r"}
        for n in ("a", "b") for s in (0, 1, 2)]


def test_phase_jobs():
    assert [j[0] for j in T.phase_jobs("control", ROWS)] == ["M-a-s0", "M-b-s0"]
    assert len(T.phase_jobs("t42", ROWS)) == 6
    assert T.phase_jobs("t42", ROWS)[0] == ("M-a-s0", {"id": "org/M-a"}, 0, "r")


def test_eval_cmd_uses_four_title_corpus_and_prompt():
    cmd = T.eval_cmd("control", {"id": "org/M"}, 0, "M-s0", "/pc", "/pc/items/test.jsonl")
    assert cmd[3:12] == ["org/M", "/pc/adapters/m3/M-s0/adapter", "/pc/t42/sections_all_t42.jsonl",
                         "/pc/index/bge-base-t42", "/pc/runs/t42", "0", "test", "/pc/items/test.jsonl",
                         "--run-id"]
    assert cmd[12:] == ["control-M-s0-test", "--resume", "--corpus", "t42"]
    assert T.run_id("t42", "M-s0") != T.run_id("control", "M-s0")


def test_floor_cmd_and_settings():
    cmd = T.floor_cmd("org/M", "/o.jsonl", 1, 32, ["--no-unknown"], "/i.jsonl")
    assert cmd[2:] == ["scripts/floor_plain.py", "--no-unknown", "org/M", "/o.jsonl", "1", "32", "/i.jsonl"]
    assert T.FLOOR_MODELS == [("tiiuae/Falcon-H1-3B-Instruct", "falcon-h1-3b", 1, 32),
                              ("facebook/MobileLLM-R1-950M", "mobilellm-r1-950m", 32, 128)]


def test_done_jobs_and_table(tmp_path):
    assert T.done_jobs(tmp_path / "none.jsonl") == set()
    row = {"phase": "t42", "job": "M-s0", "seed": 0, "recovered": 0.5, "infra_failed": 0, "eval_gpu_hours": 0.4,
           "groups": {"T2": {"recovered": 0.25}, "T5A": {"recovered": 1.0}}}
    (tmp_path / "r.jsonl").write_text(json.dumps(row) + "\n\n")
    assert T.done_jobs(tmp_path / "r.jsonl") == {("t42", "M-s0")}
    line = T.table([row]).splitlines()[-1]
    assert line == "| t42 | M-s0 | 0 | 0.25 | - | - | - | 1.00 | - | 0.500 | 0 | 0.40 |"


def test_fetch_cmd():
    assert T.fetch_cmd("M-s0", "abc", "/pc")[2:] == ["scripts/adapters_hub.py", "fetch", "abc", "/pc/adapters/m3", "M-s0"]
