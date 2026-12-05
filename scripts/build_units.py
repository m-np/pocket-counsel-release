#!/usr/bin/env python3
"""M1: chapter (split unit) headings, for question subjects.

Usage:
    python3 -I scripts/build_units.py OUT.json usc15.xml [usc18.xml ...]

OUT.json maps unit_id (as in the section table) to {"title", "num", "heading"}.
Kept apart from the section table so the table, and its hash in the split, do
not change. Chapters inside notes or quoted text are skipped, as in
build_sections.py.
"""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sections import OUTSIDE, local  # noqa: E402


def child_text(el, name):
    return next(("".join(c.itertext()).strip() for c in el if local(c.tag) == name), "")


def parse_file(path):
    units, outside = {}, 0
    for event, el in ET.iterparse(path, events=("start", "end")):
        name = local(el.tag)
        if name in OUTSIDE:
            outside += 1 if event == "start" else -1
            continue
        ident = el.get("identifier", "")
        if (event == "end" and name == "chapter" and outside == 0
                and ident.startswith("/us/usc/")):
            units[ident] = {"title": int(ident.split("/")[3][1:]),
                            "num": el.find("./*").get("value") if el.find("./*") is not None else None,
                            "heading": child_text(el, "heading")}
        elif event == "end" and name == "section":
            el.clear()
    return units


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    units = {}
    for f in argv[2:]:
        units.update(parse_file(f))
    Path(argv[1]).write_text(json.dumps(units, indent=1, ensure_ascii=False) + "\n")
    print(f"# units: {len(units)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
