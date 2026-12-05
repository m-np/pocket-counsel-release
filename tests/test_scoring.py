import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import scoring as sc  # noqa: E402
from schemas import validator  # noqa: E402

TEXTS = {
    "15 USC 1": "(a) A filer shall file not later than thirty days after notice.\n(b) The fee is $1,500.",
    "15 USC 2": "A violator shall be fined not more than $100,000,000 or imprisoned for five years.",
    "15 USC 3": "Whoever kills shall be imprisoned for any term of years or for life.",
    "15 USC 4": "An unrelated section about labels.",
}
GOLD = {"action": "answer", "required": ["15 USC 1"], "optional": ["15 USC 4"],
        "claims": [{"slot": "deadline", "value": {"number": 30, "unit": "days"}}]}
ABSTAIN = {"action": "abstain"}


def step(call, result, valid=True):
    return {"parsed_call": call, "valid": valid, "tool_result": result}


def search(hits=("15 USC 1",)):
    return step({"name": "search", "arguments": {"query": "q"}},
                {"tool": "search", "query": "q", "hits": [
                    {"rank": i + 1, "section_id": h, "heading": "h", "snippet": "s"}
                    for i, h in enumerate(hits)]})


def read(sid="15 USC 1"):
    return step({"name": "read_section", "arguments": {"section_id": sid}},
                {"tool": "read_section", "section_id": sid, "heading": "h", "status": "active",
                 "page": 1, "n_pages": 1, "text": "t"})


def answer(claims=None, citations=("15 USC 1",)):
    claims = GOLD["claims"] if claims is None else claims
    return step({"name": "answer_with_citations",
                 "arguments": {"claims": claims, "citations": list(citations)}},
                {"tool": "answer_with_citations", "accepted": True})


def abstain():
    return step({"name": "abstain", "arguments": {"reason": "not_in_corpus"}},
                {"tool": "abstain", "accepted": True})


BAD = step(None, {"tool": None, "error": {"code": "parse_error", "message": "m"}}, valid=False)


@pytest.mark.parametrize("text, expected", [
    ("Not later than Thirty days", "not later than 30 days"),
    ("thirty-day period", "30-day period"),
    ("two hundred fifty dollars", "250 dollars"),
    ("one hundred and twenty days", "120 days"),
    ("$5,000 and $1,000,000", "$5000 and $1000000"),
    ("$1 million", "$1000000"),
    ("$2.5 million", "$2500000"),
    ("ten   years\n", "10 years "),
    ("section 78o–3", "section 78o-3"),
])
def test_normalize(text, expected):
    assert sc.normalize(text) == expected


@pytest.mark.parametrize("slot, value, text, found", [
    ("deadline", {"number": 30, "unit": "days"}, "not later than thirty days", True),
    ("deadline", {"number": 30, "unit": "days"}, "the 30-day period", True),
    ("deadline", {"number": 30, "unit": "days"}, "30 calendar days", True),
    ("deadline", {"number": 30, "unit": "days"}, "30 months", False),
    ("deadline", {"number": 3, "unit": "days"}, "130 days", False),
    ("deadline", {"number": 1, "unit": "years"}, "within one year", True),
    ("max_prison_years", 5, "imprisoned not more than five years", True),
    ("max_prison_years", 5, "$5 fine", False),
    ("max_prison_years", "life", "for any term of years or for life", True),
    ("max_prison_years", "life", "the lifetime of", False),
    ("max_fine_usd", 5000, "fined $5,000", True),
    ("max_fine_usd", 5000, "fined $50,000", False),
    ("max_fine_usd", 100000000, "$100 million", True),
    ("amount_usd", 1500, "the fee is $1,500", True),
    ("defined_term", "Consumer Report", "the term consumer report means", True),
    ("condition", "unless the consumer consents", "except unless the  consumer consents", True),
    ("condition", "unless the agency consents", "unless the consumer consents", False),
    ("applies", "no", "any text", True),
])
def test_value_in_text(slot, value, text, found):
    assert sc.value_in_text(slot, value, sc.normalize(text)) is found


def test_check_answer():
    assert sc.check_answer(GOLD["claims"], GOLD)
    assert sc.check_answer(GOLD["claims"] + [{"slot": "condition", "value": "x"}], GOLD)   # extra allowed
    assert not sc.check_answer([{"slot": "deadline", "value": {"number": 30, "unit": "months"}}], GOLD)
    assert not sc.check_answer([{"slot": "amount_usd", "value": 30}], GOLD)
    assert not sc.check_answer([], GOLD)
    life = {"claims": [{"slot": "max_prison_years", "value": "life"}]}
    assert sc.check_answer([{"slot": "max_prison_years", "value": "Life"}], life)
    assert not sc.check_answer([{"slot": "max_prison_years", "value": 20}], life)
    term = {"claims": [{"slot": "defined_term", "value": "Consumer  Report"}]}
    assert sc.check_answer([{"slot": "defined_term", "value": "consumer report"}], term)


def test_condition_is_not_exact_match_but_has_f1():
    gold = {"claims": [{"slot": "applies", "value": "conditional"},
                       {"slot": "condition", "value": "unless the consumer consents"}]}
    pred = [{"slot": "applies", "value": "conditional"}, {"slot": "condition", "value": "the consumer consents"}]
    assert sc.check_answer(pred, gold)
    assert sc.condition_f1(pred, gold) == pytest.approx(2 * 1 * 0.75 / 1.75)
    assert sc.condition_f1(GOLD["claims"], GOLD) is None
    assert sc.condition_f1([], gold) == 0.0


def test_evidence_metrics():
    gold = {"required": ["a", "b"], "optional": ["c"]}
    assert sc.evidence_recall(["a"], gold) == 0.5
    assert sc.evidence_precision(["a", "c", "d", "e"], gold) == 0.5
    assert sc.evidence_precision([], gold) == 0.0
    assert sc.wrong_citations(["a", "c", "d"], gold) == 1


def test_unsupported_claims():
    assert sc.unsupported_claims(GOLD["claims"], ["15 USC 1"], TEXTS) == 0
    assert sc.unsupported_claims(GOLD["claims"], ["15 USC 2"], TEXTS) == 1
    assert sc.unsupported_claims(GOLD["claims"], ["15 USC 999"], TEXTS) == 1
    assert sc.unsupported_claims([{"slot": "applies", "value": "no"}], [], TEXTS) == 0
    # condition and defined_term are free text and never count (D11; M1 step 14, 2026-11-08)
    assert sc.unsupported_claims([{"slot": "condition", "value": "in other words"}], [], TEXTS) == 0
    assert sc.unsupported_claims([{"slot": "defined_term", "value": "filer"}], ["15 USC 1"], TEXTS) == 0
    assert sc.unsupported_claims([{"slot": "defined_term", "value": "seller"}], ["15 USC 1"], TEXTS) == 0


def test_paraphrased_condition_does_not_fail_a_correct_answer():
    extra = {"slot": "condition", "value": "a paraphrase that is not in the text"}
    t = [search(), read(), answer(GOLD["claims"] + [extra])]
    assert sc.success_recovered(t, GOLD, TEXTS)


def test_read_before_cite_and_failed_read_does_not_count():
    fail = step({"name": "read_section", "arguments": {"section_id": "15 USC 1", "page": 9}},
                {"tool": "read_section", "error": {"code": "page_out_of_range", "message": "m"}}, valid=False)
    assert sc.read_before_cite([read()], ["15 USC 1"])
    assert not sc.read_before_cite([search()], ["15 USC 1"])
    assert not sc.read_before_cite([fail], ["15 USC 1"])


def test_search_bypass():
    gold = {"required": ["15 USC 1", "15 USC 2"]}
    assert sc.search_bypass([search(), read("15 USC 1"), read("15 USC 2")], gold) == 0.5
    assert sc.search_bypass([search(["15 USC 1", "15 USC 2"]), read()], gold) == 0
    assert sc.search_bypass([search(["15 USC 9"])], gold) == 0   # never read


def test_gold_path_passes_both():
    t = [search(), read(), answer()]
    assert sc.success_recovered(t, GOLD, TEXTS) and sc.success_strict(t, GOLD, TEXTS)
    a = [search(), abstain()]
    assert sc.success_recovered(a, ABSTAIN, TEXTS) and sc.success_strict(a, ABSTAIN, TEXTS)


def test_corrected_mistake_passes_recovered_only():
    t = [search(), BAD, read(), answer()]
    assert sc.success_recovered(t, GOLD, TEXTS) and not sc.success_strict(t, GOLD, TEXTS)


# Mutation test (spec section 9): each change to a correct run must be rejected.
OTHER = {"slot": "deadline", "value": {"number": 60, "unit": "days"}}
MUTATIONS = {
    "wrong number": lambda: [search(), read(), answer([OTHER])],
    "wrong unit": lambda: [search(), read(), answer([{"slot": "deadline", "value": {"number": 30, "unit": "years"}}])],
    "number off by one": lambda: [search(), read(), answer([{"slot": "deadline", "value": {"number": 31, "unit": "days"}}])],
    "wrong slot": lambda: [search(), read(), answer([{"slot": "amount_usd", "value": 30}])],
    "no matching claim": lambda: [search(), read(), answer([{"slot": "applies", "value": "yes"}])],
    "extra unsupported claim": lambda: [search(), read(), answer(GOLD["claims"] + [{"slot": "amount_usd", "value": 7}])],
    "wrong citation only": lambda: [search(), read("15 USC 2"), answer(citations=["15 USC 2"])],
    "gold not cited": lambda: [search(), read(), read("15 USC 4"), answer(citations=["15 USC 4"])],
    "gold cited unread": lambda: [search(), answer()],
    "extra cited unread": lambda: [search(), read(), answer(citations=["15 USC 1", "15 USC 4"])],
    "only searched": lambda: [search()],
    "no steps": lambda: [],
    "read then stopped": lambda: [search(), read()],
    "abstained instead": lambda: [search(), read(), abstain()],
    "ended on parse error": lambda: [search(), read(), BAD],
    "ended on rejected answer": lambda: [search(), read(), step(
        {"name": "answer_with_citations", "arguments": {"claims": GOLD["claims"], "citations": ["15 USC 1"]}},
        {"tool": "answer_with_citations", "error": {"code": "unknown_section", "message": "m"}}, valid=False)],
    "answer not last": lambda: [search(), read(), answer(), BAD],
    "read failed": lambda: [search(), step(
        {"name": "read_section", "arguments": {"section_id": "15 USC 1", "page": 9}},
        {"tool": "read_section", "error": {"code": "page_out_of_range", "message": "m"}}, valid=False), answer()],
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_mutated_answer_runs_fail(name):
    t = MUTATIONS[name]()
    assert not sc.success_recovered(t, GOLD, TEXTS) and not sc.success_strict(t, GOLD, TEXTS)


@pytest.mark.parametrize("traj", [[search(), read(), answer()], [search()], [], [search(), BAD]],
                         ids=["answered", "no end", "empty", "ended invalid"])
def test_answering_or_stopping_fails_abstain_items(traj):
    assert not sc.success_recovered(traj, ABSTAIN, TEXTS)


T1 = {"action": "next_action", "state": [], "valid_actions": [
    {"name": "read_section", "section_ids": ["15 USC 1"]}, {"name": "search"}]}


def test_check_route():
    known = set(TEXTS)
    assert sc.check_route({"name": "read_section", "arguments": {"section_id": "15 USC 1"}}, T1, known)
    assert sc.check_route({"name": "search", "arguments": {"query": "x"}}, T1, known)
    assert not sc.check_route({"name": "read_section", "arguments": {"section_id": "15 USC 2"}}, T1, known)
    assert not sc.check_route({"name": "abstain", "arguments": {"reason": "not_in_corpus"}}, T1, known)
    assert not sc.check_route({"name": "search", "arguments": {}}, T1, known)
    assert not sc.check_route(None, T1, known)


def item(**kw):
    base = {"item_id": "i1", "type": "T2", "split": "test", "unit_id": "/us/usc/t15/ch1",
            "template_id": "t01", "held_out_template": False, "question": "q", "gold": copy.deepcopy(GOLD)}
    return {**base, **kw}


def test_item_schema():
    v = validator("item")
    assert v.is_valid(item())
    assert v.is_valid(item(type="T5", t5_kind="A", unit_id=None, gold=ABSTAIN))
    assert v.is_valid(item(type="T1", gold=T1))
    assert not v.is_valid(item(type="T7"))
    assert not v.is_valid(item(split="other"))
    assert not v.is_valid(item(extra=1))
    assert not v.is_valid(item(gold={"action": "answer", "claims": [], "required": ["15 USC 1"], "optional": []}))
    assert not v.is_valid(item(gold={"action": "answer", "claims": GOLD["claims"], "required": [], "optional": []}))
    assert not v.is_valid(item(gold={"action": "next_action", "state": [], "valid_actions": []}))


def _read(sid):
    return {"parsed_call": {"name": "read_section", "arguments": {"section_id": sid}}, "valid": True,
            "tool_result": {"tool": "read_section", "section_id": sid}}


def _final(call):
    return {"parsed_call": call, "valid": True, "tool_result": {"accepted": True}}


def _ans(claims, cites):
    return {"name": "answer_with_citations", "arguments": {"claims": claims, "citations": cites}}


def test_near_miss_accepts_minimum_zero_with_read_and_citation():
    from scoring import success_recovered
    texts = {"18 USC 1": "Theft\nimprisoned not more than 5 years"}
    gold = {"action": "abstain", "read_first": ["18 USC 1"]}
    zero = [{"slot": "min_prison_years", "value": 0}]
    assert success_recovered([_read("18 USC 1"), _final(_ans(zero, ["18 USC 1"]))], gold, texts)
    assert not success_recovered([_final(_ans(zero, ["18 USC 1"]))], gold, texts)                  # not read
    assert not success_recovered([_read("18 USC 1"), _final(_ans([{"slot": "min_prison_years", "value": 2}],
                                                                  ["18 USC 1"]))], gold, texts)
    assert not success_recovered([_read("18 USC 1"), _final(_ans(zero, ["18 USC 1"]))], {"action": "abstain"}, texts)
    plus = zero + [{"slot": "max_prison_years", "value": 5}]
    assert success_recovered([_read("18 USC 1"), _final(_ans(plus, ["18 USC 1"]))], gold, texts)


def test_same_slot_and_heading_support():
    from scoring import check_answer, support_texts, unsupported_claims
    gold = {"action": "answer", "claims": [{"slot": "amount_usd", "value": 1000}], "required": ["x"], "optional": []}
    assert check_answer([{"slot": "max_fine_usd", "value": 1000}], gold)
    texts = support_texts([{"section_id": "18 USC 1", "heading": "Bank fraud", "text": "not more than 30 years"}])
    assert unsupported_claims([{"slot": "defined_term", "value": "Bank fraud"}], ["18 USC 1"], texts) == 0


def test_defined_term_is_not_support_checked():
    from scoring import unsupported_claims
    texts = {"18 USC 1": "imprisoned not more than 5 years"}
    claims = [{"slot": "defined_term", "value": "a paraphrase not in the text"},
              {"slot": "max_prison_years", "value": 7}]
    assert unsupported_claims(claims, ["18 USC 1"], texts) == 1     # only the 7 counts


# Mutations of the rules added after the first set (decisions.md M1 step 14).
NEAR = {"action": "abstain", "read_first": ["15 USC 1"]}
ZERO = {"slot": "min_prison_years", "value": 0}
USD_GOLD = {"action": "answer", "claims": [{"slot": "amount_usd", "value": 1500}], "required": ["15 USC 1"], "optional": []}
NEAR_MUTATIONS = {
    "minimum not zero": lambda: [search(), read(), answer([{"slot": "min_prison_years", "value": 2}])],
    "zero, section unread": lambda: [search(), answer([ZERO])],
    "zero, wrong section read and cited": lambda: [search(), read("15 USC 2"), answer([ZERO], citations=["15 USC 2"])],
    "zero, section read but not cited": lambda: [search(), read(), read("15 USC 2"), answer([ZERO], citations=["15 USC 2"])],
    "zero plus unsupported claim": lambda: [search(), read(), answer([ZERO, {"slot": "amount_usd", "value": 7}])],
    "zero stated twice": lambda: [search(), read(), answer([ZERO, ZERO])],
    "no minimum claim": lambda: [search(), read(), answer([{"slot": "amount_usd", "value": 1500}])],
    "read but never ended": lambda: [search(), read()],
}


@pytest.mark.parametrize("name", NEAR_MUTATIONS)
def test_mutated_near_miss_runs_fail(name):
    t = NEAR_MUTATIONS[name]()
    assert not sc.success_recovered(t, NEAR, TEXTS) and not sc.success_strict(t, NEAR, TEXTS)


def test_near_miss_correct_runs_pass_so_the_mutations_mean_something():
    for t in ([search(), read(), abstain()], [search(), read(), answer([ZERO])]):
        assert sc.success_recovered(t, NEAR, TEXTS) and sc.success_strict(t, NEAR, TEXTS)


def test_mutated_dollar_slot_and_duplicate_claims_fail():
    right = {"slot": "max_fine_usd", "value": 1500}
    assert sc.success_recovered([search(), read(), answer([right])], USD_GOLD, TEXTS)     # the interchangeable slot
    wrong = [search(), read(), answer([{"slot": "max_fine_usd", "value": 1501}])]
    assert not sc.success_recovered(wrong, USD_GOLD, TEXTS)
    twice = [search(), read(), answer(GOLD["claims"] + [OTHER])]                           # last claim of a slot counts
    assert not sc.success_recovered(twice, GOLD, TEXTS)
