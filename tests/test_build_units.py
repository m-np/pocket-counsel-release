import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_units.py"
FIXTURE = ROOT / "tests" / "data" / "sections_fixture.xml"


def test_units_have_headings(tmp_path):
    out = tmp_path / "units.json"
    subprocess.run([sys.executable, "-I", str(SCRIPT), str(out), str(FIXTURE)],
                   capture_output=True, text=True, check=True)
    units = json.loads(out.read_text())
    assert units == {"/us/usc/t97/ch1": {"title": 97, "num": "1", "heading": "Nested"},
                     "/us/usc/t97/ch2": {"title": 97, "num": "2", "heading": "Odd entries"}}
