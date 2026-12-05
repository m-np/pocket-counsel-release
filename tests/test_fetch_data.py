import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_data as fd  # noqa: E402


def test_t01_order_matches_en_us_sort():
    names = ["usc05.xml", "usc05A.xml", "usc11.xml", "usc11a.xml", "usc01.xml", "usc50A.xml", "usc50.xml"]
    assert fd.t01_order(names) == ["usc01.xml", "usc05A.xml", "usc05.xml", "usc11a.xml",
                                   "usc11.xml", "usc50A.xml", "usc50.xml"]


def test_tree_sha256_is_sha256sum_format():
    listing = [["a.xml", "1" * 64], ["b.xml", "2" * 64]]
    expected = hashlib.sha256(f"{'1' * 64}  ./a.xml\n{'2' * 64}  ./b.xml\n".encode()).hexdigest()
    assert fd.tree_sha256(listing) == expected


def test_manifest_listing_reproduces_t01():
    m = json.loads((ROOT / "data_manifest.json").read_text())
    assert fd.tree_sha256(m["xml"]["files"]) == fd.XML_TREE_SHA256
    assert len(m["xml"]["files"]) == 58 and m["xml"]["tree_sha256"] == fd.XML_TREE_SHA256


def test_check_files_catches_change_missing_and_size(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hello")
    files = {"a.txt": {"sha256": hashlib.sha256(b"hello").hexdigest(), "size": 5},
             "b.txt": {"sha256": "0" * 64, "size": 1}}
    assert fd.check_files(tmp_path, files) == ["missing: b.txt"]
    (tmp_path / "a.txt").write_bytes(b"hellp")    # same size, one byte changed
    assert "hash or size differs: a.txt" in fd.check_files(tmp_path, files)


def test_check_xml_and_unzip(tmp_path, monkeypatch):
    (tmp_path / "raw").mkdir()
    blobs = {"usc05.xml": b"<a/>", "usc05A.xml": b"<b/>"}
    with zipfile.ZipFile(tmp_path / "raw" / "x.zip", "w") as z:
        for n, b in blobs.items():
            z.writestr(n, b)
    monkeypatch.setattr(fd, "XML_ZIP", "raw/x.zip")
    fd.unzip_xml(tmp_path)
    listing = [[n, hashlib.sha256(blobs[n]).hexdigest()] for n in fd.t01_order(blobs)]
    monkeypatch.setattr(fd, "XML_TREE_SHA256", fd.tree_sha256(listing))
    assert fd.check_xml(tmp_path, listing) == []
    (tmp_path / "xml" / "usc05.xml").write_bytes(b"<c/>")
    (tmp_path / "xml" / "extra.xml").write_bytes(b"")
    assert fd.check_xml(tmp_path, listing) == ["hash differs: xml/usc05.xml", "unexpected file: xml/extra.xml"]
    assert fd.check_xml(tmp_path, listing[::-1]) == ["manifest XML listing does not reproduce the T01 tree hash"]


class FakeApi:
    private = True
    uploads = []

    def dataset_info(self, repo_id):
        return type("Info", (), {"private": FakeApi.private})

    def upload_folder(self, **kw):
        FakeApi.uploads.append(kw)
        return type("Commit", (), {"oid": "abc123"})


def test_push_uploads_then_pins_revision(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    pinned = []
    monkeypatch.setattr(fd, "write_manifest", lambda data, rev: pinned.append(rev))
    assert fd.push(tmp_path, "msg") == "abc123" and pinned == ["abc123"]
    kw = FakeApi.uploads[-1]
    assert kw["repo_id"] == fd.REPO_ID and "runs/*" in kw["allow_patterns"]
    assert not any(p.startswith("xml") for p in kw["allow_patterns"])


def test_push_refuses_public_repo(tmp_path, monkeypatch):
    import huggingface_hub
    import pytest
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(FakeApi, "private", False)
    with pytest.raises(SystemExit):
        fd.push(tmp_path, "msg")


def test_manifest_files_keeps_entry_for_file_uploaded_elsewhere(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    old = {"b.txt": {"sha256": "h", "size": 3}}
    files = fd.manifest_files(tmp_path, {"a.txt", "b.txt"}, old)
    assert files["a.txt"] == {"sha256": fd.sha256(tmp_path / "a.txt"), "size": 1}
    assert files["b.txt"] == old["b.txt"]


def test_manifest_files_refuses_unknown_missing_file(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        fd.manifest_files(tmp_path, {"c.txt"}, {})
