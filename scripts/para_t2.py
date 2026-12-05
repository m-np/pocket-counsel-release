#!/usr/bin/env python3
"""M1: T2 test items with a paraphrased subject (floor-gate fix B, decisions.md).

Usage:
    python3 -I scripts/para_t2.py T2_ITEMS.jsonl T2_TEMPLATES.json DRAFT.json OUT.jsonl

DRAFT.json maps a T2 test item_id to a new subject, drafted by Claude. The question keeps
its template wording; only the subject {s} changes. A paraphrase is rejected if it reuses
a content word of the old subject (same first 5 letters; a few general words such as
"federal" are allowed), if the item is not a test item, or if it repeats another
paraphrase's question. New items: template t2.para, held-out (new wording), and the
same gold. They are a separate subset: reported apart from T2, not in the T2 pass.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ALLOWED = {"united", "states", "state", "federal", "government", "national", "public", "person"}
STOP = {"of", "and", "or", "the", "for", "to", "in", "a", "an", "on", "by", "at", "from", "with",
        "etc", "any", "other", "as", "its", "against", "into", "about"}


def content(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and w not in ALLOWED}


def stem(w):
    return w[:5]


def subject_of(question, template_text):
    """The {s} part of a question rendered from the template, or None."""
    pat = re.escape(template_text)
    pat = pat.replace(re.escape("{s}"), "(?P<s>.+?)")
    pat = pat.replace(re.escape("{prep}"), ".+?").replace(re.escape("{event}"), ".+?")
    m = re.fullmatch(pat, question[0].lower() + question[1:], flags=re.I)
    return m.group("s") if m else None


def problems(old_subject, new_subject):
    out = []
    reused = sorted(w for w in content(new_subject) if stem(w) in {stem(o) for o in content(old_subject)})
    if reused:
        out.append(f"reuses subject words {reused}")
    if re.search(r"\b(section|chapter)\b|under the law on", new_subject, re.I):
        out.append("banned word")
    return out


def build(items, templates, draft):
    """(new items, rejects): rejects are (item_id, reason)."""
    by_id = {it["item_id"]: it for it in items}
    text = {t["id"]: t["text"] for t in templates}
    out, bad, seen = [], [], set()
    for iid, new_s in sorted(draft.items()):
        it = by_id.get(iid)
        if it is None or it["split"] != "test":
            bad.append((iid, "not a T2 test item"))
            continue
        old_s = subject_of(it["question"], text[it["template_id"]])
        if old_s is None:
            bad.append((iid, "subject not found in question"))
            continue
        errs = problems(old_s, new_s)
        if errs:
            bad.append((iid, "; ".join(errs)))
            continue
        q = it["question"].replace(old_s, new_s, 1)
        if q[0].islower():
            q = q[0].upper() + q[1:]
        if q in seen:
            bad.append((iid, "repeats another question"))
            continue
        seen.add(q)
        out.append({"item_id": "t2-" + hashlib.sha1(f"para|{iid}".encode()).hexdigest()[:12],
                    "type": "T2", "split": "test", "unit_id": it["unit_id"], "template_id": "t2.para",
                    "held_out_template": True, "question": q, "gold": it["gold"],
                    "source_text": f"para of {iid}: {old_s}"})
    return out, bad


def main(argv):
    if len(argv) != 5:
        print(__doc__)
        return 2
    items = [json.loads(line) for line in open(argv[1], encoding="utf-8")]
    templates = json.load(open(argv[2]))["templates"]
    draft = json.load(open(argv[3]))
    out, bad = build(items, templates, draft)
    for iid, why in bad:
        print("REJECT", iid, why)
    with open(argv[4], "w", encoding="utf-8") as f:
        from gen_items import drop_listed
        out = drop_listed(out)
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in out)
    print(f"kept {len(out)} of {len(draft)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
