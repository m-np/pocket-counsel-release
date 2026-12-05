"""M1: find penalties that change with a condition, for T4 items.

cases(text) reads a section and returns the (condition, prison value) cases of its
penalty rule, or [] if there is none. Three families:
- threshold: "imprisoned not more than 10 years, but if the value does not exceed
  $1,000, not more than 1 year". Cases use a value on each side of the limit.
- harm: "imprisoned not more than 20 years, and if death results, for life".
- repeat: a higher term for a second or subsequent offense.

An exception case needs one value for its condition across the section. The
no-exception case also needs every prison value in the section to belong to the
rule, because a section with other offenses has no single base term. Threshold and
repeat need that too, for both cases: in a section with other offenses they cover only
part of it (18 USC 1033, 18 USC 1365).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_slots import PRISON_LIFE, PRISON_MAX, number  # noqa: E402
from scoring import normalize  # noqa: E402

THRESHOLD = re.compile(r"\bif (?:the |such )?(?:amount|value|aggregate|sum|property)[^;.]{0,160}?\b"
                       r"(does not exceed|do not exceed|is less than|are less than|is not more than"
                       r"|exceeds?|is more than|is greater than|is over)\b"
                       r"(?: (?:the sum of|the amount of|a total of))? \$(\d+)\b")
HARM = re.compile(r"\bif (?:the )?(death|serious bodily injury|bodily injury)\b[^,;.]{0,40}?\bresults?\b")
REPEAT = re.compile(r"\b(?:second or subsequent (?:offense|conviction|violation)|prior conviction)\b")
DAY_TERM = re.compile(r"\b\d+ years? and \d+ days?\b")     # "1 year and 1 day" is not a whole-year term
BELOW = ("does not exceed", "do not exceed", "is less than", "are less than", "is not more than")
HARM_PHRASE = {"death": "a death results", "serious bodily injury": "serious bodily injury results",
               "bodily injury": "bodily injury results"}


def prison_values(text):
    """[(start, end, value)] in text order. "for life" wins over a term at the same start."""
    found = {}
    for m in PRISON_MAX.finditer(text):
        found[m.start()] = (m.start(), m.end(), number(m.group(1)))
    for m in PRISON_LIFE.finditer(text):
        found[m.start()] = (m.start(), m.end(), "life")
    return [found[k] for k in sorted(found)]


def _value_of_marker(vals, text, m):
    """The value a condition controls: right before it ("for life, if death results")
    or the first one after it in the same clause. None if there is none."""
    before = [v for v in vals if v[1] <= m.start()]
    if before and text[before[-1][1]:m.start()].strip() in ("", ","):
        return before[-1]
    after = [v for v in vals if v[0] >= m.end()]
    if after and not re.search(r"[.;]", text[m.end():after[0][0]]):
        return after[0]
    return None


def _rule(text, vals, markers):
    """(base value or None, {key: exception value}). A key is kept only if it always gives
    one value. base is set only if every prison value in the section belongs to the rule."""
    pairs = [(key, m, _value_of_marker(vals, text, m)) for key, m in markers]
    spots = {v[0] for _, _, v in pairs if v}
    seen, bases = {}, set()
    for key, m, v in pairs:
        seen.setdefault(key, set()).add(v[2] if v else None)
        limit = min(m.start(), v[0]) if v else m.start()
        before = [x for x in vals if x[1] <= limit and x[0] not in spots]
        bases.add(before[-1][2] if v and before else None)
    exceptions = {k: next(iter(s)) for k, s in seen.items() if len(s) == 1 and None not in s}
    base = next(iter(bases)) if len(bases) == 1 else None
    if len(exceptions) != len(seen) or base in exceptions.values()\
            or {x[2] for x in vals} != {base, *exceptions.values()}:
        base = None
    return base, exceptions


def _threshold(text, vals, limits):
    keys = {(m.group(1) in BELOW, m.group(2)) for m in limits}
    if len(keys) != 1:
        return []
    base, exc = _rule(text, vals, [("limit", m) for m in limits])
    if "limit" not in exc or base is None:
        return []
    below, limit = keys.pop()
    low, high = "the amount or value involved is ${:,}".format(int(limit) // 2), \
        "the amount or value involved is ${:,}".format(int(limit) * 5)
    hit, miss = (low, high) if below else (high, low)
    out = [{"family": "threshold", "condition": hit, "value": exc["limit"]}]
    out.append({"family": "threshold", "condition": miss, "value": base})
    return out


def _harm(text, vals, harms, alone):
    base, exc = _rule(text, vals, [(m.group(1), m) for m in harms])
    out = [{"family": "harm", "condition": HARM_PHRASE[k], "value": v} for k, v in exc.items()]
    if alone and base is not None and len(exc) == len({m.group(1) for m in harms}):
        none = "no one dies" if set(exc) == {"death"} else "no one is injured"
        out.append({"family": "harm", "condition": none, "value": base})
    return out


def _repeat(text, vals, repeats):
    base, exc = _rule(text, vals, [("repeat", m) for m in repeats])
    if "repeat" not in exc or base is None:
        return []
    return [{"family": "repeat", "condition": "it is a repeat offense", "value": exc["repeat"]},
            {"family": "repeat", "condition": "it is a first offense", "value": base}]


def cases(section_text):
    """[{"family", "condition", "value"}]. The no-exception case is added only if the section
    has one family and its other prison values all belong to the rule."""
    text = normalize(section_text)
    if DAY_TERM.search(text):
        return []
    vals = prison_values(text)
    limits = list(THRESHOLD.finditer(text))
    harms = [m for m in HARM.finditer(text) if " or " not in m.group()]
    repeats = list(REPEAT.finditer(text))
    alone = sum(map(bool, (limits, harms, repeats))) == 1
    out = []
    if limits:
        out += _threshold(text, vals, limits)
    if harms:
        out += _harm(text, vals, harms, alone)
    if repeats:
        out += _repeat(text, vals, repeats)
    return out
