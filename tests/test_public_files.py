import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def entries():
    """(path, decided) pairs from PUBLIC_FILES."""
    out = []
    for line in (ROOT / "PUBLIC_FILES").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("!"):   # excluded on purpose: a decision, so the file has a home
            out.append((line[1:].strip(), True))
        elif line:
            out.append((line[1:].strip(), False) if line.startswith("?") else (line, True))
    return out


def covered(path, items):
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p, _ in items)


def test_every_tracked_file_has_a_home():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    items = entries()
    homeless = [f for f in tracked if not f.startswith(("private/", "release_overrides/"))
                and not covered(f, items)]
    assert not homeless, f"add to PUBLIC_FILES or move to private/: {homeless}"


def excluded():
    return {line.split("#", 1)[0].strip()[1:].strip()
            for line in (ROOT / "PUBLIC_FILES").read_text().splitlines() if line.strip().startswith("!")}


def test_entries_exist_and_private_is_not_public():
    in_export = not (ROOT / "private").exists()   # the public export has no private/
    for p, decided in entries():
        assert not p.startswith("private"), p
        # excluded ("!") and undecided ("?") files are absent from the public export
        if p not in excluded() and (decided or not in_export):
            assert (ROOT / p).exists(), f"PUBLIC_FILES lists a missing path: {p}"
