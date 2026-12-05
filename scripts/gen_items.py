#!/usr/bin/env python3
"""M1: item generators (spec sections 4 and 6). T2, T3, and T5 so far.

Usage:
    python3 -I scripts/gen_items.py t2 SECTIONS.jsonl UNITS.json SLOTS.jsonl SPLIT.json TEMPLATES.json OUT.jsonl
    python3 -I scripts/gen_items.py t4 SECTIONS.jsonl UNITS.json SLOTS.jsonl SPLIT.json T4_TEMPLATES.json OUT.jsonl
    python3 -I scripts/gen_items.py t5 SECTIONS.jsonl UNITS.json SLOTS.jsonl SPLIT.json T2_TEMPLATES.json \
        T5_TEMPLATES.json OUTSIDE_SECTIONS.jsonl OUTSIDE_UNITS.json INDEX_DIR OUT.jsonl
    python3 -I scripts/gen_items.py t3 SECTIONS.jsonl UNITS.json SLOTS.jsonl SPLIT.json T2_TEMPLATES.json \
        T3_TEMPLATES.json OUT.jsonl
    python3 -I scripts/gen_items.py train SECTIONS.jsonl UNITS.json SLOTS.jsonl SPLIT.json T2_TEMPLATES.json \
        T3_TEMPLATES.json T4_TEMPLATES.json T5_TEMPLATES.json OUTSIDE_SECTIONS.jsonl OUTSIDE_UNITS.json \
        INDEX_DIR OUT.jsonl SUBSETS.json

T2 (single hop): one item per (section, slot) that has one value in its section and
passes the subject gate (scripts/subjects.py). A fine item is dropped if its section
also says "fined under this title" or gives a formula: the stated amount is then not
the section's maximum (18 USC 248: $10,000 is only a carve-out; 18 USC 1352: $250,000
or 3 times the value). Train and dev items use only
in-template wordings; test items draw from all templates, so test holds both
in-template and held-out-template items. Every item is checked against
schemas/v0.1/item.json. OUT.jsonl holds corpus-derived text: keep it in $PC_DATA.

T3 (two or three sections), three families (decided 2026-11-06):
- compare: two sections of one chapter with heading subjects and different prison or
  fine values; the gold is the larger value and both sections are required. Each
  section is used in at most 3 pairs. Deadlines are not compared: "within 180 days of"
  is often a look-back test, and limits before and after an event do not compare.
- ref: section A says it is "punished as provided in section B" (or similar) and has
  no value of its own; B has one value. Asked with T2 wording about A; A and B required.
- finechain (train only, because 18 USC 3571 and 3559 sit in a train chapter): a
  Title 18 offense says "fined under this title" and states no amount; the class
  follows from the maximum prison term (3559) and the amount from 3571: felony
  $250,000, Class A misdemeanor $100,000. Offenses that mention death are skipped
  (3571(b)(4)). Required: the offense, 3571, and 3559.

T4 (exceptions): one section whose penalty changes with a condition (scripts/conditions.py),
asked once per case, so the answer depends on the condition. Heading subjects only.
Sections with other offenses give only the exception case. Train items repeat each
case in several wordings; the facts stay the same.

T5 (abstain). Kind B, near miss: the minimum prison term of a corpus section that
states only a maximum (no "not less than", "mandatory", "minimum", "for life", or
"death" anywhere in it). Kind A, out of corpus: T2 questions (heading subjects only)
built from sections of titles outside the corpus. A kind A item is dropped if its
heading is a corpus heading, if its heading has no rare word (a topic word that
appears in at most 2 corpus sections: "brewer", "valves"), if a deadline
event is longer than 8 words, or if a top-5 search hit in the corpus has a similar
heading (word Jaccard >= 0.5). Kind A titles are split 70/10/20 by title, so a title
gives items to one split only. Test keeps a seeded sample of 50 items per kind (spec
target 100); every T5 test item is hand-checked (spec section 5).

train (decided 2026-11-07): the full train set, built for the 8,000-10,000 target.
Each train item also appears in its other train wordings (in-template and train_only;
train_only wordings never enter a base draw, so dev, test, and base train items are
unchanged). T3 compare adds pairs across a title, each section in at most 15 such pairs.
Base compare pairs keep one wording. T5 kind A uses the T2 wordings, train_only ones included, so no wording appears only
on answerable questions. SUBSETS.json holds nested ID lists of 2,000, 4,000, and 8,000
items with the type shares of the full set; base items come first, extra wordings last.
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import cases  # noqa: E402
from extract_slots import extract  # noqa: E402
from make_split import split_title, usable  # noqa: E402
from schemas import validator  # noqa: E402
from scoring import normalize  # noqa: E402
from subjects import Subjects, core, key  # noqa: E402

T2_SLOTS = ("max_prison_years", "max_fine_usd", "deadline")
SEED = 20261106
HAS_MINIMUM = re.compile(r"not less than|mandatory|minimum|for life|\bdeath\b")
SIMILAR = 0.5
T5A_EVENT_MAX_WORDS = 8
RARE_DF = 2            # 0 left 31 test items; 2 keeps clearly outside topics (sample 2026-11-06)


def item_id(kind, *parts):
    return f"{kind.lower()}-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def render(text, sub, kind):
    q = text.format(s=sub["s"] if kind == "heading" else sub["chapter"],
                    prep=sub.get("prep"), event=sub.get("anchor"))
    return q[0].upper() + q[1:]


def shared(templates):
    """Templates for the base draw. train_only wordings are added later by expansion only,
    so adding one never changes which wording a dev, test, or base train item gets."""
    return [t for t in templates if not t.get("train_only")]


def train_wordings(templates):
    """Every wording a train item may use: in-template ones plus train_only ones."""
    return [t for t in templates if not t["held_out"]]


DROP_PATH = Path(__file__).resolve().parents[1] / "eval" / "drop_v0.json"


def drop_listed(items, path=DROP_PATH):
    """Items minus those in eval/drop_v0.json (judge SUSPECT, dropped after review;
    decisions.md, M1 step 17). Applied by every generator when it writes."""
    gone = set(json.load(open(path))["items"]) if Path(path).exists() else set()
    return [it for it in items if it["item_id"] not in gone]


def keyed(seed, *parts):
    """A random generator for one item, seeded by its own key. A dropped item elsewhere
    can never change this item's draw (decisions.md, M1 step 16; a shared stream did)."""
    h = hashlib.sha1("|".join(str(x) for x in (seed,) + parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def pick(rng, templates, split):
    templates = shared(templates)
    pool = templates if split == "test" else [t for t in templates if not t["held_out"]]
    return rng.choice(pool)


def variants(item, templates, question):
    """Copies of a train item in its other train wordings. question(t) -> text."""
    if item["split"] != "train":
        return []
    out = []
    for t in train_wordings(templates):
        if t["id"] == item["template_id"]:
            continue
        q = question(t)
        prefix = item["item_id"].split("-")[0]           # t2, t3, t4, t5a, t5b
        out.append(dict(item, item_id=item_id(prefix, item["item_id"], t["id"]),
                        template_id=t["id"], held_out_template=False, question=q[0].upper() + q[1:]))
    return out


def check_items(items):
    check = validator("item")
    for it in items:
        errors = list(check.iter_errors(it))
        if errors:
            raise ValueError(f"{it['item_id']}: {errors[0].message}")
    ids = [it["item_id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item IDs")
    return sorted(items, key=lambda it: it["item_id"])


T4_TRAIN_EXTRA = 12   # 72 cases x 4 wordings = 288; these reach the 300 Mandar asked for
CMP_MAX_USES = 3      # 2 gave 87 test items; 4 gives 157 but one section would count in 4 items
FINE_TITLE = re.compile(r"fined? (?:under|in accordance with) this title")
FINE_FORMULA = re.compile(r"fined not more than[^.;]{0,60}\b(?:times|greater of)\b")
CMP_SLOTS = ("max_prison_years", "max_fine_usd")
PENALTY_REF = re.compile(
    r"(?:punish\w* as (?:is )?provided (?:in|under|by)|penalt\w* (?:provided|prescribed|set forth|specified)"
    r" (?:in|under|by)|subject to the (?:penalties|same penalties)[^.;]{0,40}?(?:of|in|under)"
    r"|same (?:penalt\w+|punishment) as)[^.;]{0,60}?section (\d+[A-Za-z0-9-]*)", re.I)
HUB_FINES = "18 USC 3571"
HUB_CLASSES = "18 USC 3559"


def order_key(slot, value):
    if slot == "max_prison_years":
        return float("inf") if value == "life" else value
    return value


def normal_text(sections):
    return {r["section_id"]: normalize(r.get("text", "")) for r in sections}


def stated_fine_ok(row, text):
    """False for a fine slot whose amount is not the section's ceiling: the section also
    says "fined under this title" or gives a formula ("$250,000 or 3 times the value")."""
    body = text.get(row["section_id"], "")
    return row["slot"] != "max_fine_usd" or not (FINE_TITLE.search(body) or FINE_FORMULA.search(body))


def heading_rows(sections, units, slots, slot_names):
    """(row, sub) for one-value rows with a heading subject, one per (section, slot)."""
    subjects = Subjects(sections, units, slots)
    text = normal_text(sections)
    seen, out = set(), []
    for r in sorted(slots, key=lambda r: (r["section_id"], r["slot"], r["line"])):
        if r["slot"] not in slot_names or r["distinct_in_section"] != 1 or not stated_fine_ok(r, text):
            continue
        if (r["section_id"], r["slot"]) in seen:
            continue
        kind, sub = (subjects.deadline_subject(r) if r["slot"] == "deadline" else subjects.subject(r))
        if kind != "heading":
            continue
        seen.add((r["section_id"], r["slot"]))
        out.append((r, dict(sub, vague=subjects.vague(kind, sub))))   # dropped after the draw
    return out


def gen_t3_compare(sections, units, slots, templates, seed=SEED, max_uses=CMP_MAX_USES, scope="unit",
                   expand=False, any_train_wording=False):
    """scope: "unit" pairs sections of one chapter; "title" pairs sections of one title.
    expand: train pairs also appear in their other train wordings.
    any_train_wording: train pairs draw from all train wordings, train_only ones included."""
    groups = defaultdict(list)
    for r, sub in heading_rows(sections, units, slots, CMP_SLOTS):
        where = r["unit_id"] if scope == "unit" else r["title"]
        groups[(r["split"], where, r["slot"])].append((r, sub))
    uses, items = Counter(), []
    for (split, unit, slot) in sorted(groups):
        rows = groups[(split, unit, slot)]
        pairs = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                ka, kb = order_key(slot, rows[i][0]["value"]), order_key(slot, rows[j][0]["value"])
                if ka == kb:
                    continue
                pairs.append((rows[i], rows[j]))
        # Order by a hash of the pair, not a shared shuffle: dropping a section only
        # removes its own pairs (and frees use-cap room for later pairs).
        pairs.sort(key=lambda p: keyed(seed + 30, p[0][0]["section_id"], p[1][0]["section_id"], slot).random())
        for (ra, sa), (rb, sb) in pairs:
            if uses[ra["section_id"]] >= max_uses or uses[rb["section_id"]] >= max_uses:
                continue
            uses[ra["section_id"]] += 1
            uses[rb["section_id"]] += 1
            rng = keyed(seed + 30, ra["section_id"], rb["section_id"], slot, "draw")
            if rng.random() < 0.5:
                (ra, sa), (rb, sb) = (rb, sb), (ra, sa)
            big = max((ra, rb), key=lambda r: order_key(slot, r["value"]))
            pool = [x for x in templates if x["family"] == "compare" and x["slot"] == slot]
            t = (rng.choice(train_wordings(pool)) if any_train_wording and split == "train"
                 else pick(rng, pool, split))
            # Headings often contain "and" / "or", so each subject is quoted.
            if sa["vague"] or sb["vague"]:
                continue
            ask = lambda t, sa=sa, sb=sb: t["text"].format(a=f'"{sa["s"]}"', b=f'"{sb["s"]}"')  # noqa: E731
            q = ask(t)
            items.append({
                "item_id": item_id("T3", "cmp", ra["section_id"], rb["section_id"], slot),
                "type": "T3", "split": split, "unit_id": ra["unit_id"], "template_id": t["id"],
                "held_out_template": t["held_out"], "question": q[0].upper() + q[1:],
                "gold": {"action": "answer", "claims": [{"slot": slot, "value": big["value"]}],
                         "required": [ra["section_id"], rb["section_id"]], "optional": []},
                "source_text": f"{ra['span']} | {rb['span']}"})
            if expand:
                items += variants(items[-1], pool, ask)
    return check_items(items)


def gen_t3_ref(sections, units, slots, t2_templates, split_units, seed=SEED, expand=False):
    """split_units: unit_id -> split. A and B must share a split (spec section 7, rule 2)."""
    by_id = {r["section_id"]: r for r in sections}
    text = normal_text(sections)
    have = defaultdict(set)
    one = {}
    for r in slots:
        have[r["section_id"]].add(r["slot"])
        if r["distinct_in_section"] == 1:
            one[(r["section_id"], r["slot"])] = r
    subjects = Subjects(sections, units, slots)
    seen, items = set(), []
    for a in sorted(by_id):
        ra = by_id[a]
        title = a.split()[0]
        for m in PENALTY_REF.finditer(ra["text"]):
            b = f"{title} USC {m.group(1)}"
            if (b not in by_id or b == a
                    or split_units.get(ra["unit_id"]) != split_units.get(by_id[b]["unit_id"])):
                continue
            for slot in ("max_prison_years", "max_fine_usd"):
                rb = one.get((b, slot))
                if rb is None or slot in have[a] or (a, slot) in seen or not stated_fine_ok(rb, text):
                    continue
                row = dict(rb, section_id=a, unit_id=ra["unit_id"], heading=ra["heading"])
                kind, sub = subjects.subject(row)
                if kind != "heading":
                    continue
                seen.add((a, slot))
                pool = [x for x in t2_templates if x["slot"] == slot]
                t = pick(keyed(seed + 31, a, slot), pool, rb["split"])
                if subjects.vague(kind, sub):
                    continue
                items.append({
                    "item_id": item_id("T3", "ref", a, b, slot), "type": "T3", "split": rb["split"],
                    "unit_id": ra["unit_id"], "template_id": t["id"], "held_out_template": t["held_out"],
                    "question": render(t["text"], sub, "heading"),
                    "gold": {"action": "answer", "claims": [{"slot": slot, "value": rb["value"]}],
                             "required": [a, b], "optional": []},
                    "source_text": f"{m.group(0)} | {rb['span']}"})
                if expand:
                    items += variants(items[-1], pool, lambda t, sub=sub: render(t["text"], sub, "heading"))
    return check_items(items)


def gen_t3_finechain(sections, units, slots, templates, seed=SEED, expand=False):
    """Train only: amount from 18 USC 3571 by class from 18 USC 3559."""
    text = normal_text(sections)
    if HUB_FINES not in text or HUB_CLASSES not in text:
        return []
    prison = defaultdict(list)
    have = defaultdict(set)
    for r in slots:
        have[r["section_id"]].add(r["slot"])
        if r["slot"] == "max_prison_years":
            prison[r["section_id"]].append(r["value"])
    pool = [t for t in templates if t["family"] == "finechain"]
    base = shared(pool)
    items = []
    for r, sub in heading_rows(sections, units, slots, ("max_prison_years",)):
        sid = r["section_id"]
        if (r["split"] != "train" or not sid.startswith("18 USC ") or sid in (HUB_FINES, HUB_CLASSES)
                or "max_fine_usd" in have[sid] or "amount_usd" in have[sid]
                or not FINE_TITLE.search(text[sid]) or re.search(r"\bdeath\b", text[sid])):
            continue
        vals = prison[sid]
        if all(v == "life" or v > 1 for v in vals):
            amount = 250000
        elif all(v == 1 for v in vals):
            amount = 100000
        else:
            continue
        t = keyed(seed + 32, sid).choice(base)
        if sub["vague"]:
            continue
        items.append({
            "item_id": item_id("T3", "finechain", sid), "type": "T3", "split": "train",
            "unit_id": r["unit_id"], "template_id": t["id"], "held_out_template": False,
            "question": render(t["text"], sub, "heading"),
            "gold": {"action": "answer", "claims": [{"slot": "max_fine_usd", "value": amount}],
                     "required": [sid, HUB_FINES, HUB_CLASSES], "optional": []},
            "source_text": f"{r['span']} | fined under this title"})
        if expand:
            items += variants(items[-1], pool, lambda t, sub=sub: render(t["text"], sub, "heading"))
    return check_items(items)


def gen_t4(sections, units, slots, templates, split_units, seed=SEED):
    """One item per case of each clean conditional section; same template within a section.
    Train repeats each case in all in-template wordings, and T4_TRAIN_EXTRA cases also
    get the train-only wording. Dev and test items have one wording each."""
    subjects = Subjects(sections, units, slots)
    base = shared(templates)
    train_shared = [t for t in base if not t["held_out"]]
    extra = [t for t in templates if t.get("train_only")]

    def make(r, sub, c, t, split, repeat):
        q = t["text"].format(s=sub["s"], c=c["condition"])
        parts = (r["section_id"], c["condition"], t["id"]) if repeat else (r["section_id"], c["condition"])
        return {"item_id": item_id("T4", *parts), "type": "T4", "split": split,
                "unit_id": r["unit_id"], "template_id": t["id"], "held_out_template": t["held_out"],
                "question": q[0].upper() + q[1:],
                "gold": {"action": "answer", "claims": [{"slot": "max_prison_years", "value": c["value"]}],
                         "required": [r["section_id"]], "optional": []},
                "source_text": f"{c['family']}: {c['condition']}"}

    items, train_cases = [], []
    for r in sorted(sections, key=lambda r: r["section_id"]):
        found = cases(r["text"])
        if not found:
            continue
        kind, sub = subjects._ladder(r, False)
        if kind != "heading":
            continue
        split = split_units[r["unit_id"]]
        t = pick(keyed(seed + 40, r["section_id"]), base, split)
        if subjects.vague(kind, sub):
            continue
        for c in found:
            if split == "train":
                items += [make(r, sub, c, w, split, True) for w in train_shared]
                train_cases.append((r, sub, c))
            else:
                items.append(make(r, sub, c, t, split, False))
    if extra:
        chosen = random.Random(seed + 41).sample(train_cases, min(T4_TRAIN_EXTRA, len(train_cases)))
        items += [make(r, sub, c, keyed(seed + 41, r["section_id"], c["condition"]).choice(extra), "train", True)
                  for r, sub, c in chosen]
    return check_items(items)


T4_APPLIES_PATH = Path(__file__).resolve().parents[1] / "eval" / "templates_t4_applies_v0.json"
# "this section shall not apply to X." with X the rest of the sentence, so no "unless" or
# "if" can change the answer. X is checked by scope_group.
SCOPE = re.compile(r"\bthis section (?:shall|does) not apply to ([^.;:()]{3,120})[.;]")
SCOPE_BAD = re.compile(r"\d|\b(?:section|subsection|paragraph|subparagraph|clause|chapter|title|act|unless|if"
                       r"|except|provided|other than|respect|extent|case|nor|this|such|described|referred)\b")
SCOPE_END_BAD = {"a", "an", "the", "of", "to", "in", "on", "by", "for", "with", "and", "or", "any", "who",
                 "which", "that", "under", "from", "as", "at"}
SCOPE_MAX_WORDS = 10


def prison_phrase(value):
    return "life imprisonment" if value == "life" else f"{value} year" + ("" if value == 1 else "s")


def condition_span(text, case):
    """The words in normalized text that state the case's condition (for the read page)."""
    from conditions import HARM, HARM_PHRASE, REPEAT, THRESHOLD
    if case["family"] == "threshold":
        m = THRESHOLD.search(text)
    elif case["family"] == "repeat":
        m = REPEAT.search(text)
    else:
        harms = [h for h in HARM.finditer(text) if " or " not in h.group()]
        m = next((h for h in harms if HARM_PHRASE[h.group(1)] == case["condition"]), harms[0] if harms else None)
    return m.group(0) if m else ""


def scope_group(raw):
    """The excluded group as a question phrase, or None if it is not a clean short noun phrase."""
    x = re.sub(r"\s+", " ", raw).strip(" ,-")
    ws = x.split()
    if not 1 <= len(ws) <= SCOPE_MAX_WORDS or SCOPE_BAD.search(x) or ws[-1] in SCOPE_END_BAD or "," in x:
        return None
    if ws[0] == "any":
        ws = ws[1:]
        if not ws or ws[-1].endswith("s"):
            return " ".join(ws) or None
        return ("an " if ws[0][0] in "aeiou" else "a ") + " ".join(ws)
    return x


def gen_t4_applies(sections, units, slots, templates, split_units, seed=SEED):
    """Train-only T4 items with the applies slot (deviation 2026-11-10).

    cond: for each case of a conditional section (conditions.py), a yes item ("If {c}, is the
    maximum prison term {v}?" with the case's own value) and a no item (another prison value
    of the same section). scope: "this section shall not apply to X." gives a no item.
    Every item comes in every template of its kind; a keyed draw picks the base wording
    (the others are rank 2, like other train wordings). Returns (items, base IDs)."""
    from conditions import prison_values
    subjects = Subjects(sections, units, slots)
    by_kind = defaultdict(list)
    for t in templates:
        if t["held_out"] or not t.get("train_only"):
            raise ValueError(f"{t['id']}: applies templates must be train-only")
        by_kind[t["kind"]].append(t)
    items, base_ids = [], set()

    def add(r, kind, key_parts, fill, answer, span):
        chosen = keyed(seed + 60, r["section_id"], *key_parts).choice(by_kind[kind])
        for t in by_kind[kind]:
            q = t["text"].format(**fill)
            it = {"item_id": item_id("T4", "applies", r["section_id"], *key_parts, t["id"]), "type": "T4",
                  "split": "train", "unit_id": r["unit_id"], "template_id": t["id"], "held_out_template": False,
                  "question": q[0].upper() + q[1:],
                  "gold": {"action": "answer", "claims": [{"slot": "applies", "value": answer}],
                           "required": [r["section_id"]], "optional": []},
                  "source_text": span}
            items.append(it)
            if t is chosen:
                base_ids.add(it["item_id"])

    for r in sorted(sections, key=lambda r: r["section_id"]):
        if split_units.get(r["unit_id"]) != "train":
            continue
        kind, sub = subjects._ladder(r, False)
        if kind != "heading" or subjects.vague(kind, sub):
            continue
        text = normalize(r["text"])
        found = cases(r["text"])
        values = {v[2] for v in prison_values(text)}
        for c in found:
            span = condition_span(text, c)
            if not span:
                continue
            add(r, "cond", (c["condition"], "yes"), {"s": sub["s"], "c": c["condition"], "v": prison_phrase(c["value"])},
                "yes", span)
            others = sorted(values - {c["value"]}, key=lambda v: (v == "life", 0 if v == "life" else v))
            if others:
                wrong = keyed(seed + 61, r["section_id"], c["condition"]).choice(others)
                add(r, "cond", (c["condition"], "no"), {"s": sub["s"], "c": c["condition"], "v": prison_phrase(wrong)},
                    "no", span)
        for m in SCOPE.finditer(text):
            x = scope_group(m.group(1))
            if x:
                add(r, "scope", (x,), {"s": sub["s"], "x": x}, "no", m.group(0))
    return check_items(items), base_ids


def gen_t2(sections, units, slots, templates, seed=SEED, expand=False):
    """T2 items, sorted by item_id. Deterministic for a given seed.
    expand: train items also appear in their other train wordings."""
    subjects = Subjects(sections, units, slots)
    by_slot = {s: [t for t in templates if t["slot"] == s] for s in T2_SLOTS}
    text = normal_text(sections)
    seen, items = set(), []
    for r in sorted(slots, key=lambda r: (r["section_id"], r["slot"], r["line"])):
        if r["slot"] not in T2_SLOTS or r["distinct_in_section"] != 1:
            continue
        if (r["section_id"], r["slot"]) in seen:
            continue                     # same value on another line of the section
        kind, sub = (subjects.deadline_subject(r) if r["slot"] == "deadline"
                     else subjects.subject(r))
        if kind is None:
            continue
        seen.add((r["section_id"], r["slot"]))
        pool = shared(by_slot[r["slot"]])
        if r["split"] != "test":
            pool = [t for t in pool if not t["held_out"]]
        t = keyed(seed, r["section_id"], r["slot"]).choice(pool)
        if not stated_fine_ok(r, text) or subjects.vague(kind, sub):   # after the draw: others keep wording
            continue
        items.append({
            "item_id": item_id("T2", r["section_id"], r["slot"]),
            "type": "T2", "split": r["split"], "unit_id": r["unit_id"],
            "template_id": t["id"], "held_out_template": t["held_out"],
            "question": render(t["text"], sub, kind),
            "gold": {"action": "answer", "claims": [{"slot": r["slot"], "value": r["value"]}],
                     "required": [r["section_id"]], "optional": []},
            "source_text": r["span"],
        })
        if expand:
            items += variants(items[-1], by_slot[r["slot"]],
                              lambda t, sub=sub, kind=kind: render(t["text"], sub, kind))
    return check_items(items)


def abstain_item(kind, parts, split, unit_id, t, question, source, read_first=None):
    gold = {"action": "abstain", **({"read_first": read_first} if read_first else {})}
    return {"item_id": item_id("T5" + kind, *parts), "type": "T5", "t5_kind": kind,
            "split": split, "unit_id": unit_id, "template_id": t["id"],
            "held_out_template": t["held_out"], "question": question,
            "gold": gold, "source_text": source}


def gen_t5b(sections, units, slots, templates, seed=SEED, expand=False):
    """Near miss: ask for a minimum prison term where the section states only a maximum."""
    subjects = Subjects(sections, units, slots)
    text = {r["section_id"]: normalize(r["text"]) for r in sections}
    has_min = {r["section_id"] for r in slots if r["slot"] == "min_prison_years"}
    seen, items = set(), []
    for r in sorted(slots, key=lambda r: (r["section_id"], r["line"])):
        sid = r["section_id"]
        if (r["slot"] != "max_prison_years" or r["value"] == "life" or sid in seen
                or sid in has_min or sid not in text or HAS_MINIMUM.search(text[sid])):
            continue
        kind, sub = subjects.subject(r)
        if kind is None:
            continue
        seen.add(sid)
        t = pick(keyed(seed + 5, sid), templates, r["split"])
        if subjects.vague(kind, sub):
            continue
        items.append(abstain_item("B", [sid], r["split"], r["unit_id"], t,
                                  render(t["text"], sub, kind), r["span"], read_first=[sid]))
        if expand:
            items += variants(items[-1], templates, lambda t, sub=sub, kind=kind: render(t["text"], sub, kind))
    return check_items(items)


def words(text):
    return set(re.findall(r"[a-z]+", text.lower())) - {"of", "and", "the", "or", "for", "to", "in", "a", "on", "by"}


def similar(a, b):
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= SIMILAR


def doc_freq(sections):
    """word -> number of sections (heading or text) that use it."""
    df = Counter()
    for r in sections:
        df.update(set(re.findall(r"[a-z]+", (r["heading"] + " " + r["text"]).lower())))
    return df


def t5a_candidates(out_sections, out_units, t2_templates, corpus_headings, corpus_df, seed=SEED):
    """(title, question, row, template) for outside sections that pass the T2 heading gate.
    Split is not set yet: titles are assigned after the search check."""
    rows = usable(out_sections)
    slots = [s for s in extract(rows, defaultdict(lambda: "none"))
             if s["slot"] in T2_SLOTS and s["distinct_in_section"] == 1]
    subjects = Subjects(rows, out_units, slots)
    corpus_keys = {key(core(h)) for h in corpus_headings}
    seen, out = set(), []
    for r in sorted(slots, key=lambda r: (r["section_id"], r["slot"], r["line"])):
        if (r["section_id"], r["slot"]) in seen:
            continue
        kind, sub = (subjects.deadline_subject(r) if r["slot"] == "deadline" else subjects.subject(r))
        if kind != "heading" or key(core(r["heading"])) in corpus_keys:
            continue
        if min((corpus_df[w] for w in words(core(r["heading"]))), default=RARE_DF + 1) > RARE_DF:
            continue
        if r["slot"] == "deadline" and len(sub["anchor"].split()) > T5A_EVENT_MAX_WORDS:
            continue
        seen.add((r["section_id"], r["slot"]))
        templates = [t for t in t2_templates if t["slot"] == r["slot"]]
        out.append({"title": r["title"], "row": r, "sub": sub, "draw": keyed(seed + 1, r["section_id"], r["slot"]).random(),
                    "templates": shared(templates), "all_templates": templates})
    return out


def gen_t5a(candidates, hits_of, corpus_heading, seed=SEED, expand=False):
    """hits_of(question) -> corpus section IDs in the top 5. Drops candidates whose
    search shows a corpus section with a similar heading, then splits by title."""
    kept = []
    for c in candidates:
        t = keyed(seed + 2, c["row"]["section_id"], c["row"]["slot"]).choice(c["templates"])
        q = render(t["text"], c["sub"], "heading")
        if any(similar(c["row"]["heading"], corpus_heading[h]) for h in hits_of(q)):
            continue
        kept.append(dict(c, question=q))
    sizes = Counter(c["title"] for c in kept)
    title_split = split_title(dict(sizes), seed + 3)
    items = []
    for c in kept:
        split = title_split[c["title"]]
        pool = [t for t in c["templates"] if split == "test" or not t["held_out"]]
        t = pool[int(c["draw"] * len(pool))]
        q = render(t["text"], c["sub"], "heading")
        r = c["row"]
        items.append(abstain_item("A", [r["section_id"], r["slot"]], split, None, t, q, r["span"]))
        if expand:
            items += variants(items[-1], c.get("all_templates", c["templates"]),
                              lambda t, sub=c["sub"]: render(t["text"], sub, "heading"))
    return check_items(items), title_split


CMP_TITLE_MAX_USES = 20   # train only; 15 -> 18 after the vague drop (7,717), 18 -> 20 after M1 step 16 (7,893)
TRAIN_SUBSETS = (2000, 4000, 8000)


def title_pairs(sections, units, slots, t3_templates, base):
    """Extra train compare pairs across a title, minus pairs already in base."""
    have = {(frozenset(it["gold"]["required"]), it["gold"]["claims"][0]["slot"]) for it in base}
    out = gen_t3_compare(sections, units, slots, t3_templates, seed=SEED + 100,
                         max_uses=CMP_TITLE_MAX_USES, scope="title", any_train_wording=True)
    return [it for it in out if it["split"] == "train"
            and (frozenset(it["gold"]["required"]), it["gold"]["claims"][0]["slot"]) not in have]


def nested_subsets(items, rank, sizes, seed=SEED):
    """Nested ID lists, one per size, with each type's share as in the full set.
    Within a type, lower rank comes first (0: base item, 1: new pair, 2: extra wording),
    so small subsets hold more distinct facts and fewer repeated wordings."""
    by_type = defaultdict(list)
    for it in sorted(items, key=lambda it: it["item_id"]):
        by_type[it["type"]].append(it["item_id"])
    order = {}
    for t, ids in by_type.items():
        keys = {i: (rank[i], keyed(seed + 50, i).random()) for i in ids}
        order[t] = sorted(ids, key=keys.get)
    total = len(items)
    out = {}
    for n in sizes:
        if n > total:
            raise ValueError(f"subset {n} is larger than the train set ({total})")
        exact = {t: n * len(ids) / total for t, ids in by_type.items()}
        take = {t: int(v) for t, v in exact.items()}
        for t in sorted(exact, key=lambda t: take[t] - exact[t])[: n - sum(take.values())]:
            take[t] += 1
        out[str(n)] = sorted(i for t in sorted(order) for i in order[t][: take[t]])
    sets = [set(v) for v in out.values()]
    if any(not a <= b for a, b in zip(sets, sets[1:])):
        raise ValueError("subsets are not nested")
    return out


def applies_runs(sections, units, slots, split_units, path=T4_APPLIES_PATH):
    """(base items, all items) for the train-only applies items, as main_train expects."""
    items, base_ids = gen_t4_applies(sections, units, slots, json.load(open(path))["templates"], split_units)
    return [it for it in items if it["item_id"] in base_ids], items


def main_train(argv):
    """Full train set: every train item in all its train wordings, plus title-wide compare
    pairs. Dev and test are not touched; their files come from the t2..t5 commands."""
    from retriever import Retriever
    (sections_path, units_path, slots_path, split_path, t2_path, t3_path, t4_path, t5_path,
     out_sections_path, out_units_path, index_dir, out_path, subsets_path) = argv[2:15]
    sections = usable([json.loads(line) for line in open(sections_path, encoding="utf-8")])
    units = json.load(open(units_path))
    slots = [json.loads(line) for line in open(slots_path, encoding="utf-8")]
    split_units = json.load(open(split_path))["units"]
    t2, t3, t4, t5 = (json.load(open(p))["templates"] for p in (t2_path, t3_path, t4_path, t5_path))
    heading = {r["section_id"]: r["heading"] for r in sections}
    outside = [json.loads(line) for line in open(out_sections_path, encoding="utf-8")]
    cands = t5a_candidates(outside, json.load(open(out_units_path)), t2, heading.values(), doc_freq(sections))
    retriever, cache = Retriever(sections_path, index_dir), {}

    def hits_of(q):
        if q not in cache:
            cache[q] = [h["section_id"] for h in retriever.search(q)["hits"]]
        return cache[q]

    def both(gen):
        return gen(False), gen(True)

    runs = {
        "T2": both(lambda e: gen_t2(sections, units, slots, t2, expand=e)),
        # Not expanded: title_pairs below gives compare its variety as new pairs.
        "T3 compare": both(lambda e: gen_t3_compare(sections, units, slots, t3)),
        "T3 ref": both(lambda e: gen_t3_ref(sections, units, slots, t2, split_units, expand=e)),
        "T3 finechain": both(lambda e: gen_t3_finechain(sections, units, slots, t3, expand=e)),
        "T4": both(lambda e: gen_t4(sections, units, slots, t4, split_units)),
        "T4 applies": applies_runs(sections, units, slots, split_units),
        "T5 B": both(lambda e: gen_t5b(sections, units, slots, t5, expand=e)),
        "T5 A": both(lambda e: gen_t5a(cands, hits_of, heading, expand=e)[0]),
    }
    rank, items, family = {}, [], {}
    for name, (base, full) in runs.items():
        base_ids = {it["item_id"] for it in base}
        for it in full:
            if it["split"] == "train":
                rank[it["item_id"]] = 0 if it["item_id"] in base_ids else 2
                family[it["item_id"]] = name
                items.append(it)
    for it in title_pairs(sections, units, slots, t3, runs["T3 compare"][0]):
        rank[it["item_id"]] = 1
        family[it["item_id"]] = "T3 compare (title)"
        items.append(it)
    items = check_items(items)
    if any(it["held_out_template"] for it in items):
        raise ValueError("held-out template in train")
    subsets = nested_subsets(items, rank, [n for n in TRAIN_SUBSETS if n <= len(items)])
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in drop_listed(items))
    with open(subsets_path, "w") as f:
        json.dump({"note": "nested train subsets (item IDs); same type shares in each", **subsets}, f, indent=1)
    fam = Counter(family[it["item_id"]] for it in items)
    print(f"train {len(items)}")
    for name in sorted(fam):
        print(f"  {name:20} {fam[name]:5}")
    for n, ids in subsets.items():
        c = Counter(i.split("-")[0] for i in ids)
        print(f"subset {n}: " + "  ".join(f"{k} {v}" for k, v in sorted(c.items())))
    return 0


T5_TEST_CAP = 50   # per kind; spec target 100 test items (50 A + 50 B), Mandar 2026-11-07


def cap_test(items, n=T5_TEST_CAP, seed=SEED):
    """Keep a seeded sample of n test items; other splits unchanged. Cuts hand-check time."""
    test = [it for it in items if it["split"] == "test"]
    if len(test) <= n:
        return items
    # Rank by a hash of the ID, so dropping an item elsewhere changes no other choice.
    rank = lambda it: hashlib.sha1(f"{seed + 6}|{it['item_id']}".encode()).hexdigest()  # noqa: E731
    keep = {it["item_id"] for it in sorted(test, key=rank)[:n]}
    return [it for it in items if it["split"] != "test" or it["item_id"] in keep]


def main_t5(argv):
    from retriever import Retriever
    (sections_path, units_path, slots_path, split_path, t2_path, t5_path,
     out_sections_path, out_units_path, index_dir, out_path) = argv[2:12]
    sections = usable([json.loads(line) for line in open(sections_path, encoding="utf-8")])
    units = json.load(open(units_path))
    slots = [json.loads(line) for line in open(slots_path, encoding="utf-8")]
    split_units = json.load(open(split_path))["units"]
    if any(split_units[r["unit_id"]] != r["split"] for r in slots):
        raise SystemExit("slot rows disagree with the split file; re-run extract_slots.py")
    b = gen_t5b(sections, units, slots, json.load(open(t5_path))["templates"])
    heading = {r["section_id"]: r["heading"] for r in sections}
    outside = [json.loads(line) for line in open(out_sections_path, encoding="utf-8")]
    cands = t5a_candidates(outside, json.load(open(out_units_path)),
                           json.load(open(t2_path))["templates"], heading.values(), doc_freq(sections))
    retriever = Retriever(sections_path, index_dir)
    a, title_split = gen_t5a(cands, lambda q: [h["section_id"] for h in retriever.search(q)["hits"]],
                             heading)
    a, b = cap_test(a), cap_test(b)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in drop_listed(a + b))
    c = Counter((it["t5_kind"], it["split"]) for it in a + b)
    print(f"kind A candidates {len(cands)}, kept {len(a)}; kind B {len(b)}")
    for k in ("A", "B"):
        print(k, {sp: c[(k, sp)] for sp in ("train", "dev", "test")})
    print("kind A titles by split:", {sp: sorted(t for t, v in title_split.items() if v == sp)
                                      for sp in ("train", "dev", "test")})
    return 0


def main_t3(argv):
    sections_path, units_path, slots_path, split_path, t2_path, t3_path, out_path = argv[2:9]
    sections = usable([json.loads(line) for line in open(sections_path, encoding="utf-8")])
    units = json.load(open(units_path))
    slots = [json.loads(line) for line in open(slots_path, encoding="utf-8")]
    split_units = json.load(open(split_path))["units"]
    t3 = json.load(open(t3_path))["templates"]
    t2 = json.load(open(t2_path))["templates"]
    families = {"compare": gen_t3_compare(sections, units, slots, t3),
                "ref": gen_t3_ref(sections, units, slots, t2, split_units),
                "finechain": gen_t3_finechain(sections, units, slots, t3)}
    items = check_items([it for v in families.values() for it in v])
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in drop_listed(items))
    for name, v in families.items():
        c = Counter(it["split"] for it in v)
        print(f"{name:10} " + "  ".join(f"{sp} {c[sp]}" for sp in ("train", "dev", "test")))
    c = Counter(it["gold"]["claims"][0]["slot"] for it in families["compare"] if it["split"] == "test")
    print("compare test by slot:", dict(c))
    return 0


def main_t4(argv):
    sections_path, units_path, slots_path, split_path, t4_path, out_path = argv[2:8]
    sections = usable([json.loads(line) for line in open(sections_path, encoding="utf-8")])
    units = json.load(open(units_path))
    slots = [json.loads(line) for line in open(slots_path, encoding="utf-8")]
    split_units = json.load(open(split_path))["units"]
    items = gen_t4(sections, units, slots, json.load(open(t4_path))["templates"], split_units)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in drop_listed(items))
    c = Counter((it["split"], it["source_text"].split(":")[0]) for it in items)
    for sp in ("train", "dev", "test"):
        print(sp, {k: c[(sp, k)] for k in ("threshold", "harm", "repeat")},
              "sections", len({it["gold"]["required"][0] for it in items if it["split"] == sp}))
    return 0


def main(argv):
    if len(argv) == 15 and argv[1] == "train":
        return main_train(argv)
    if len(argv) == 8 and argv[1] == "t4":
        return main_t4(argv)
    if len(argv) == 12 and argv[1] == "t5":
        return main_t5(argv)
    if len(argv) == 9 and argv[1] == "t3":
        return main_t3(argv)
    if len(argv) != 8 or argv[1] != "t2":
        print(__doc__)
        return 2
    sections = usable([json.loads(line) for line in open(argv[2], encoding="utf-8")])
    units = json.load(open(argv[3]))
    slots = [json.loads(line) for line in open(argv[4], encoding="utf-8")]
    split_units = json.load(open(argv[5]))["units"]
    if any(split_units[r["unit_id"]] != r["split"] for r in slots):
        raise SystemExit("slot rows disagree with the split file; re-run extract_slots.py")
    templates = json.load(open(argv[6]))["templates"]
    items = gen_t2(sections, units, slots, templates)
    with open(argv[7], "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in drop_listed(items))
    c = Counter((it["split"], it["gold"]["claims"][0]["slot"]) for it in items)
    for sp in ("train", "dev", "test"):
        print(sp, {s: c[(sp, s)] for s in T2_SLOTS}, sum(c[(sp, s)] for s in T2_SLOTS))
    held = sum(it["held_out_template"] for it in items if it["split"] == "test")
    print(f"test items with a held-out template: {held}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
