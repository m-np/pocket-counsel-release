import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_dataset_release as d  # noqa: E402


def test_release_scope():
    keep = ["items/test_t2_t5_v0.jsonl", "finetune/train_v1.jsonl", "raw/xml_uscAll@119-136.zip",
            "t42/items/test_t42_v1.jsonl", "index/bge-base-v0/emb.npy", "items/leak_report_v0.txt"]
    drop = ["runs/m3/x.steps.jsonl", "items/t2_sample_20.md", "items/handcheck/judge_v0.jsonl",
            "items/t4_hand_draft_v0.jsonl", "items/t2_para_draft_v0.json", "items/pilot_v0.jsonl",
            "README.md", "retrieval/questions_20.md"]
    assert d.select(keep + drop) == sorted(keep)


def test_committed_manifest_scope_has_the_frozen_test_sets_and_no_runs():
    files = d.select(json.loads((d.ROOT / "data_manifest.json").read_text())["files"])
    assert "items/test_t2_t5_v0.jsonl" in files and "t42/items/test_t42_v1.jsonl" in files
    assert "finetune/train_v1.jsonl" in files
    assert not [f for f in files if f.startswith("runs/") or f.endswith(".md")]


def test_build_copies_checks_hashes_and_writes_card(tmp_path):
    data = tmp_path / "data"
    (data / "items").mkdir(parents=True)
    (data / "items" / "a.jsonl").write_text('{"id": 1}\n')
    (data / "items" / "s.md").write_text("sheet")
    sha = hashlib.sha256(b'{"id": 1}\n').hexdigest()
    m = {"files": {"items/a.jsonl": {"sha256": sha}, "items/s.md": {"sha256": "x"},
                   "README.md": {"sha256": "y"}}}
    files = d.build(tmp_path / "out", data, m)
    assert files == ["items/a.jsonl"]
    text = (tmp_path / "out" / "README.md").read_text()
    assert text.startswith("---\nlicense: cc-by-4.0") and "not endorse" in text
    assert "| test | 200 | 187 | 107 | 89 | 46 | 50 |" in text and "479 agent items" in text
    assert not (tmp_path / "out" / "items" / "s.md").exists()


def test_build_stops_on_hash_mismatch(tmp_path):
    data = tmp_path / "data"
    (data / "items").mkdir(parents=True)
    (data / "items" / "a.jsonl").write_text("changed\n")
    with pytest.raises(SystemExit):
        d.build(tmp_path / "out", data, {"files": {"items/a.jsonl": {"sha256": "0" * 64}}})


def test_public_manifest_keeps_hashes_and_points_at_the_release():
    m = {"repo_id": "Rzoro/pocket-counsel-data", "revision": "old", "xml": {"files": [["a.xml", "h"]]},
         "files": {"README.md": {"sha256": "r"}, "items/a.jsonl": {"sha256": "x", "size": 1},
                   "runs/r.jsonl": {"sha256": "y", "size": 2}}}
    pm = d.public_manifest("abc123", m)
    assert pm["repo_id"] == "Rzoro/legal-rag-suite" and pm["revision"] == "abc123"
    assert pm["files"] == {"items/a.jsonl": {"sha256": "x", "size": 1}} and pm["xml"] == m["xml"]
