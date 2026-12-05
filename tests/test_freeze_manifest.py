import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_manifest import SETS, ROOT as FROOT, manifest, set_flag  # noqa: E402

ITEMS = [{"item_id": "t2-a", "split": "test", "type": "T2", "question": "q"},
         {"item_id": "t5a-b", "split": "dev", "type": "T5", "t5_kind": "A", "question": "q"},
         {"item_id": "t2-c", "split": "train", "type": "T2", "question": "q"}]


def test_manifest_keeps_dev_and_test_only_and_counts():
    m = manifest(ITEMS, {"f": "x"})
    assert set(m["items"]) == {"t2-a", "t5a-b"}
    assert m["counts"] == {"dev T5A": 1, "test T2": 1}


def test_any_change_changes_the_hash():
    a = manifest(ITEMS, {"f": "x"})
    b = manifest([dict(ITEMS[0], question="q2")] + ITEMS[1:], {"f": "x"})
    c = manifest(ITEMS, {"f": "y"})
    assert a["manifest_sha256"] != b["manifest_sha256"] != c["manifest_sha256"]
    assert a == manifest(list(reversed(ITEMS)), {"f": "x"})


def test_duplicate_ids_fail():
    with pytest.raises(ValueError):
        manifest(ITEMS + [ITEMS[0]], {})


def test_set_flag_strips_name_and_defaults_to_v0():
    assert set_flag(["x", "out", "s", "i"]) == (["x", "out", "s", "i"], "v0")
    assert set_flag(["x", "--set", "t42", "out", "s", "i"]) == (["x", "out", "s", "i"], "t42")
    with pytest.raises(SystemExit):
        set_flag(["x", "--set", "nope", "out"])


def test_every_pinned_file_of_every_set_exists():
    for s in SETS.values():
        assert all((FROOT / p).is_file() for p in s["pins"])
