#!/usr/bin/env python3
"""M1 freeze: the test manifest (spec section 7, rule 6; pre-registration hashes).

Usage:
    python3 -I scripts/freeze_manifest.py OUT.json SECTIONS.jsonl ITEMS.jsonl [ITEMS.jsonl ...]
    python3 -I scripts/freeze_manifest.py --set t42 OUT.json SECTIONS_ALL_T42.jsonl ITEMS.jsonl

--set t42: the Title 42 transfer manifest (docs/preregistration-t42-v1.md). Also pins the
addendum, the t42 split, and the Title 42 generator and checkers; SECTIONS is the
four-title section table.

Writes item IDs and hashes only (no statute text), so OUT can be committed:
- items: for each dev and test item, its split, type, and the SHA-256 of its canonical
  JSON (sorted keys). Changing any field of an item changes its hash.
- files: SHA-256 of the spec, split, templates, drop list, scoring and agent code, and
  the section table.
- manifest_sha256: SHA-256 of the canonical JSON of everything above.
Run it again after any change; a frozen manifest must not change without an entry in
docs/deviations.md.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = ["docs/task-suite-spec-v0.md", "docs/reliable-definition-draft.md", "eval/split_v0.json",
          "eval/drop_v0.json", "eval/templates_t2_v0.json", "eval/templates_t3_v0.json",
          "eval/templates_t4_v0.json", "eval/templates_t5_v0.json", "scripts/scoring.py",
          "scripts/agent.py", "scripts/adapters.py", "scripts/retriever.py", "scripts/schemas.py",
          "schemas/v0.1/item.json", "schemas/v0.1/tools.json", "schemas/v0.1/results.json",
          "schemas/v0.1/answer.json", "schemas/v0.1/step_log.json"]
SETS = {
    "v0": {"pins": [], "sections": "$PC_DATA/sections/sections_v0.jsonl"},
    "t42": {"pins": ["docs/preregistration-t42-v1.md", "eval/split_t42_v1.json", "scripts/gen_items.py",
                     "scripts/gen_t42.py", "scripts/check_t4_hand.py", "scripts/tag_distractors.py"],
            "sections": "$PC_DATA/t42/sections_all_t42.jsonl"},
}


def set_flag(argv):
    """(argv without --set NAME, NAME); default v0."""
    if "--set" not in argv:
        return argv, "v0"
    i = argv.index("--set")
    if i + 1 >= len(argv) or argv[i + 1] not in SETS:
        raise SystemExit(f"--set takes one of {sorted(SETS)}")
    return argv[:i] + argv[i + 2:], argv[i + 1]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def manifest(items, files):
    """items: item dicts (any split); files: {name: sha256}. Train items are left out."""
    rows = {it["item_id"]: {"split": it["split"], "type": it["type"] + it.get("t5_kind", ""),
                            "sha256": sha(canon(it))}
            for it in items if it["split"] in ("dev", "test")}
    if len(rows) != sum(it["split"] in ("dev", "test") for it in items):
        raise ValueError("duplicate item IDs")
    body = {"items": dict(sorted(rows.items())), "files": dict(sorted(files.items()))}
    counts = {}
    for r in rows.values():
        counts[f"{r['split']} {r['type']}"] = counts.get(f"{r['split']} {r['type']}", 0) + 1
    return {"counts": dict(sorted(counts.items())), **body, "manifest_sha256": sha(canon(body))}


def main(argv):
    argv, name = set_flag(argv)
    if len(argv) < 4:
        print(__doc__)
        return 2
    out, sections = argv[1], argv[2]
    items = [json.loads(line) for p in argv[3:] for line in open(p, encoding="utf-8")]
    files = {p: sha((ROOT / p).read_bytes()) for p in PINNED + SETS[name]["pins"]}
    files[SETS[name]["sections"]] = sha(Path(sections).read_bytes())
    m = manifest(items, files)
    Path(out).write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(m["counts"], indent=1))
    print("manifest_sha256", m["manifest_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
