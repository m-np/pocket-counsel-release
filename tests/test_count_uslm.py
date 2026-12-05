import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "count_uslm_v2.py"
DATA = ROOT / "tests" / "data"


def run(name):
    out = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(DATA / name)],
        capture_output=True, text=True, check=True).stdout.splitlines()
    cols = out[0].split("\t")
    return dict(zip(cols, out[-1].split("\t")))


def test_basic_counts():
    t = run("usc99.xml")
    assert (t["chapters"], t["sections"], t["active"], t["inactive"]) == ("2", "4", "3", "1")
    assert t["definition"] == "1"
    assert t["pct_xref"] == "66.7" and t["pct_numeric"] == "66.7"


def test_notes_and_quotes_are_ignored():
    t = run("usc98.xml")
    assert (t["sections"], t["pct_exception"]) == ("1", "0.0")
    assert t["pct_numeric"] == "100.0"
