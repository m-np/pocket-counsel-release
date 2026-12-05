import subprocess

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import freeze_log as fl  # noqa: E402


def test_rows_report_frozen_hash_and_later_change(tmp_path):
    g = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "plan.md").write_text("v1\n")
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-q", "-m", "freeze"], check=True)
    subprocess.run(g + ["tag", "plan-v1"], check=True)
    rs = fl.rows([("plan-v1", "plan.md")], root=tmp_path)
    import hashlib
    assert rs[0]["same"] and rs[0]["frozen"] == hashlib.sha256(b"v1\n").hexdigest()
    (tmp_path / "plan.md").write_text("v2\n")
    rs = fl.rows([("plan-v1", "plan.md")], root=tmp_path)
    assert not rs[0]["same"]
    text = fl.render(rs)
    assert "`plan-v1`" in text and "no (see docs/deviations.md)" in text


def test_committed_log_matches_the_tags():
    tags = subprocess.run(["git", "tag", "-l", "prereg-*"], cwd=fl.ROOT, capture_output=True, text=True).stdout
    if not tags.strip():
        pytest.skip("no freeze tags here (the public repository has a fresh history)")
    assert (fl.ROOT / "docs" / "freeze-log.md").read_text() == fl.render(fl.rows())
