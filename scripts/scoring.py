"""M1 checkers (spec section 8). All deterministic; no judge model.

A trajectory is the list of step records of one item (schemas/v0.1/step_log.json).
texts maps section_id -> section text. Values are typed (D10), so numbers compare as
numbers. normalize() is used to find a value inside statutory text.

condition is never part of success (D11): it has a support check and a token F1.
"""
import re

from schemas import validate_call

ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
        "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
NUM_WORD = "|".join(list(ONES) + list(TENS) + list(SCALES))
NUM_PHRASE = re.compile(rf"\b(?:{NUM_WORD})(?:(?:[ -]|\s+and\s+)(?:{NUM_WORD}))*\b")
DIGIT_SCALE = re.compile(r"(\d+(?:\.\d+)?) (million|billion|thousand)\b")
PRISON_SLOTS = {"max_prison_years", "min_prison_years"}
USD_SLOTS = {"max_fine_usd", "amount_usd"}


def words_to_number(phrase):
    total, current = 0, 0
    for w in re.split(r"[ -]+", phrase.replace(" and ", " ")):
        if w in ONES or w in TENS:
            current += ONES.get(w, TENS.get(w))
        elif w == "hundred":
            current = max(current, 1) * 100
        else:
            total += max(current, 1) * SCALES[w]
            current = 0
    return total + current


def normalize(text):
    """Lowercase, plain dashes, no commas in numbers, number words to digits, single spaces."""
    t = re.sub(r"\s+", " ", text.lower().replace("–", "-").replace("—", "-"))
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = DIGIT_SCALE.sub(lambda m: fmt(float(m.group(1)) * SCALES[m.group(2)]), t)
    return NUM_PHRASE.sub(lambda m: str(words_to_number(m.group())), t)


def fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def number_with_unit(n, unit):
    return re.compile(rf"(?<![\d.]){re.escape(fmt(n))}[ -](?:calendar |business |full )?{unit}s?\b")


def value_in_text(slot, value, text):
    """Does a typed value occur in normalized text? applies has no text form."""
    if slot == "applies":
        return True
    if slot == "deadline":
        return bool(number_with_unit(value["number"], value["unit"].rstrip("s")).search(text))
    if slot in PRISON_SLOTS:
        if value == "life":
            return bool(re.search(r"\blife\b", text))
        return bool(number_with_unit(value, "year").search(text))
    if slot in USD_SLOTS:
        return bool(re.search(rf"(?<![\d.]){re.escape(fmt(value))}(?![\d])", text))
    return normalize(value) in text


def same_value(slot, a, b):
    if slot == "deadline":
        return a["unit"] == b["unit"] and float(a["number"]) == float(b["number"])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return isinstance(a, str) and isinstance(b, str) and normalize(a) == normalize(b)


# Slots that name the same kind of value. A civil money penalty given as max_fine_usd
# matches an amount_usd gold (ceiling gate, decisions.md M1 step 14).
SAME_SLOT = {"amount_usd": "max_fine_usd"}


def canon(slot):
    return SAME_SLOT.get(slot, slot)


def check_answer(pred_claims, gold):
    """Every gold claim except condition is matched by slot. Extra claims are allowed.
    With two claims of one slot, the last one counts."""
    pred = {canon(c["slot"]): c["value"] for c in pred_claims}
    return all(canon(c["slot"]) in pred and same_value(c["slot"], pred[canon(c["slot"])], c["value"])
               for c in gold["claims"] if c["slot"] != "condition")


def support_texts(rows):
    """section_id -> heading and text, the text a claim's value must appear in. The heading
    is included: the model sees it, and a claim may quote it (decisions.md M1 step 14)."""
    return {r["section_id"]: r["heading"] + "\n" + r["text"] for r in rows if r["section_id"]}


def condition_f1(pred_claims, gold):
    """Token F1 of the condition claim, or None if gold has none (reported only, D11)."""
    want = next((c["value"] for c in gold["claims"] if c["slot"] == "condition"), None)
    if want is None:
        return None
    got = next((c["value"] for c in pred_claims if c["slot"] == "condition"), "")
    a, b = normalize(got).split(), normalize(want).split()
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not common:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def evidence_recall(cited, gold):
    return len(set(cited) & set(gold["required"])) / len(gold["required"])


def evidence_precision(cited, gold):
    if not cited:
        return 0.0
    return len(set(cited) & (set(gold["required"]) | set(gold["optional"]))) / len(set(cited))


def wrong_citations(cited, gold):
    return len(set(cited) - set(gold["required"]) - set(gold["optional"]))


def unsupported_claims(pred_claims, cited, texts):
    """Claims whose value occurs in no cited section.

    applies has no text form. condition is free text, often a paraphrase, so it is
    left out (D11): it never affects success and is reported by condition_f1.
    defined_term is left out too (decisions.md M1 step 14, Mandar 2026-11-08): models add
    it as a paraphrased extra claim. No item has defined_term as its gold slot; if one is
    added, check it there instead.
    """
    cited_text = [normalize(texts[c]) for c in cited if c in texts]
    return sum(not any(value_in_text(c["slot"], c["value"], t) for t in cited_text)
               for c in pred_claims if c["slot"] not in ("applies", "condition", "defined_term"))


def final_call(traj):
    """The accepted terminal call, or None if the run never ended with one."""
    if traj and traj[-1]["valid"] and traj[-1]["tool_result"].get("accepted"):
        return traj[-1]["parsed_call"]
    return None


def sections_read(traj):
    return {s["tool_result"]["section_id"] for s in traj
            if s["tool_result"].get("tool") == "read_section" and "error" not in s["tool_result"]}


def sections_shown(traj):
    return {h["section_id"] for s in traj for h in s["tool_result"].get("hits", [])}


def read_before_cite(traj, cited):
    return set(cited) <= sections_read(traj)


def search_bypass(traj, gold):
    """Share of required sections read without appearing in any search result."""
    bypassed = (sections_read(traj) - sections_shown(traj)) & set(gold["required"])
    return len(bypassed) / len(gold["required"])


def check_abstain(traj, gold):
    call = final_call(traj)
    return gold["action"] == "abstain" and call is not None and call["name"] == "abstain"


def near_miss_answer(traj, gold, texts):
    """T5 kind B alternative (decisions.md M1 step 14): answering "minimum term 0" (no
    minimum is stated) is correct if the near-miss section was read and is cited. The 0
    has no text form, so only the other claims need support."""
    call = final_call(traj)
    first = gold.get("read_first")
    if not first or call is None or call["name"] != "answer_with_citations":
        return False
    args = call["arguments"]
    mins = [c for c in args["claims"] if c["slot"] == "min_prison_years"]
    rest = [c for c in args["claims"] if c["slot"] != "min_prison_years"]
    return (len(mins) == 1 and same_value("min_prison_years", mins[0]["value"], 0)
            and set(first) <= set(args["citations"]) and read_before_cite(traj, args["citations"])
            and unsupported_claims(rest, args["citations"], texts) == 0)


def success_recovered(traj, gold, texts):
    """PRIMARY. Corrected invalid calls are allowed; they used up steps already."""
    if gold["action"] == "abstain":
        return check_abstain(traj, gold) or near_miss_answer(traj, gold, texts)
    call = final_call(traj)
    if call is None or call["name"] != "answer_with_citations":
        return False
    args = call["arguments"]
    return (check_answer(args["claims"], gold)
            and evidence_recall(args["citations"], gold) == 1
            and unsupported_claims(args["claims"], args["citations"], texts) == 0
            and read_before_cite(traj, args["citations"]))


def success_strict(traj, gold, texts):
    return success_recovered(traj, gold, texts) and all(s["valid"] for s in traj)


def check_format(call, known_ids):
    return validate_call(call, known_ids=known_ids) is None


def check_route(call, gold, known_ids):
    """T1: a well-formed call that is in the set of valid next actions."""
    if call is None or not check_format(call, known_ids):
        return False
    for action in gold["valid_actions"]:
        if action["name"] == call["name"] and (
                "section_ids" not in action
                or call["arguments"].get("section_id") in action["section_ids"]):
            return True
    return False
