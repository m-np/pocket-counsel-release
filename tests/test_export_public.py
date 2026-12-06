import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_public as ep  # noqa: E402
import scan_public as sp  # noqa: E402


def test_parse_public_files_splits_decided_and_undecided():
    text = "# c\nREADME.md\nscripts/   # code\n\n? results/   # later\n! scripts/x.py\n"
    assert ep.parse_public_files(text) == (["README.md", "scripts/"], ["results/"], ["scripts/x.py"])


def test_select_applies_exclusions():
    assert ep.select(["r/a.json", "r/failed.jsonl"], ["r/"], ["r/failed.jsonl"]) == ["r/a.json"]


def test_select_skips_private_undecided_and_unlisted():
    tracked = ["README.md", "scripts/a.py", "private/n.md", "results/x.json", "other.txt"]
    assert ep.select(tracked, ["README.md", "scripts/", "private/"]) == ["README.md", "scripts/a.py"]


def test_folder_entry_needs_trailing_slash():
    assert ep.select(["scripts_old.py", "scripts/a.py"], ["scripts/"]) == ["scripts/a.py"]


def test_export_copies_and_commits(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "private").mkdir()
    (repo / "PUBLIC_FILES").write_text("PUBLIC_FILES\nscripts/\n? notes.md\n")
    (repo / "scripts" / "a.py").write_text("x = 1\n")
    (repo / "private" / "p.md").write_text("secret plan\n")
    (repo / "notes.md").write_text("draft\n")
    (repo / "release_overrides").mkdir()
    (repo / "release_overrides" / "README.md").write_text("public readme\n")
    g = ["git", "-C", str(repo)]
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    out = tmp_path / "out"
    files, undecided = ep.export(out, commit=True, root=repo)
    assert files == ["PUBLIC_FILES", "README.md", "scripts/a.py"]
    assert undecided == ["notes.md"]
    assert (out / "README.md").read_text() == "public readme\n" and not (out / "release_overrides").exists()
    assert not (out / "private").exists() and not (out / "notes.md").exists()
    log = subprocess.run(["git", "-C", str(out), "log", "--oneline"], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()
    assert len(log) == 1


def test_scan_flags_secrets_paths_and_foreign_emails():
    kinds = {k for k, _ in sp.scan_text(
        "hf_" + "a" * 30 + " /home/alice/x someone@example.com 10.0.0.12")}
    assert kinds == {"hf-token", "home-path", "email", "ipv4"}


def test_scan_allows_author_email_and_version_numbers():
    assert sp.scan_text("contact mandar4tech@gmail.com, version 1.2.3, peft 0.17.1") == []


def test_scan_dir_reports_file_and_line(tmp_path):
    (tmp_path / "a.txt").write_text("ok\nkey sk-" + "b" * 30 + "\n")
    assert sp.scan_dir(tmp_path) == [("a.txt:2", "openai-key", "sk-" + "b" * 30)]


def test_public_readme_abstract_matches_the_paper():
    import re
    ROOT = ep.ROOT
    tex = (ROOT / "paper" / "sections" / "00-abstract.tex").read_text()
    body = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("%"))
    body = body.replace("\\,\\%", "%").replace("~", " ")
    assert "\\" not in body, "abstract has LaTeX the README test does not convert"
    src = ROOT / "release_overrides" / "README.md"   # in the public export it is README.md
    readme = (src if src.exists() else ROOT / "README.md").read_text()
    quote = re.search(r"^> (.+)$", readme, re.M).group(1)
    assert quote == " ".join(body.split())


def _repo_with_pdf(tmp_path, pdf_last):
    repo = tmp_path / "repo"
    (repo / "paper").mkdir(parents=True)
    (repo / "PUBLIC_FILES").write_text("PUBLIC_FILES\npaper/\npocket-counsel.pdf\n")
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(g + ["init", "-q"], check=True)
    steps = [("paper/main.tex", "v1"), ("pocket-counsel.pdf", "pdf"), ("paper/main.tex", "v2")]
    if pdf_last:
        steps = steps[:1] + steps[2:] + steps[1:2]
    for i, (f, text) in enumerate(steps):
        (repo / f).write_text(text)
        subprocess.run(g + ["add", "-A"], check=True)
        env = {"GIT_COMMITTER_DATE": f"2026-12-0{i + 1}T00:00:00", "PATH": "/usr/bin:/bin"}
        subprocess.run(g + ["commit", "-q", "-m", f"c{i}", "--date", env["GIT_COMMITTER_DATE"]],
                       check=True, env=env)
    return repo


def test_export_refuses_a_paper_pdf_older_than_the_source(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match="release-pdf"):
        ep.export(tmp_path / "out", root=_repo_with_pdf(tmp_path, pdf_last=False))


def test_export_ships_a_current_paper_pdf(tmp_path):
    files, _ = ep.export(tmp_path / "out", root=_repo_with_pdf(tmp_path, pdf_last=True))
    assert "pocket-counsel.pdf" in files


def test_readme_links_the_paper_pdf_exactly_when_it_is_exported():
    decided, undecided, _ = ep.parse_public_files((ep.ROOT / "PUBLIC_FILES").read_text())
    assert ep.PAPER_PDF in decided + undecided       # listed; "?" until the paper is final
    src = ep.ROOT / "release_overrides" / "README.md"
    readme = (src if src.exists() else ep.ROOT / "README.md").read_text()
    assert (f"]({ep.PAPER_PDF})" in readme) == (ep.PAPER_PDF in decided)
