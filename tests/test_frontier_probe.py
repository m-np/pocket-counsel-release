import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_probe import given_sections, parse_call, prompt, run, score  # noqa: E402

ROWS = {"18 USC 1": {"section_id": "18 USC 1", "heading": "Theft",
                     "text": "Whoever steals shall be imprisoned not more than 5 years."},
        "18 USC 2": {"section_id": "18 USC 2", "heading": "Other", "text": "Nothing here."}}
TEXTS = {k: v["text"] for k, v in ROWS.items()}
GOLD = {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"],
        "optional": []}
ANS = {"item_id": "t2-a", "type": "T2", "split": "test", "template_id": "t2.prison.1", "question": "How long?",
       "gold": GOLD}
ABS = {"item_id": "t5b-a", "type": "T5", "t5_kind": "B", "split": "test", "template_id": "t5b.min.1",
       "question": "Minimum?", "gold": {"action": "abstain", "read_first": ["18 USC 1"]}}


def answer(value, cites):
    return {"name": "answer_with_citations",
            "arguments": {"claims": [{"slot": "max_prison_years", "value": value}], "citations": cites}}


def test_given_sections():
    assert given_sections(ANS, None) == ["18 USC 1"]
    assert given_sections(ABS, "18 USC 2") == ["18 USC 1"]
    assert given_sections({"gold": {"action": "abstain"}}, "18 USC 2") == ["18 USC 2"]


def test_prompts():
    assert prompt("closedbook", ANS, ROWS, [])[1] == "How long?"
    text = prompt("ceiling", ANS, ROWS, ["18 USC 1"])[1]
    assert "### 18 USC 1 — Theft" in text and "not more than 5 years" in text


def test_score_ceiling_needs_value_and_citation():
    assert score("ceiling", ANS, answer(5, ["18 USC 1"]), ["18 USC 1"], TEXTS, set(ROWS))
    assert not score("ceiling", ANS, answer(5, ["18 USC 2"]), ["18 USC 1"], TEXTS, set(ROWS))
    assert not score("ceiling", ANS, answer(7, ["18 USC 1"]), ["18 USC 1"], TEXTS, set(ROWS))
    assert score("ceiling", ABS, {"name": "abstain", "arguments": {"reason": "detail_absent"}}, ["18 USC 1"],
                 TEXTS, set(ROWS))
    assert not score("ceiling", ANS, None, ["18 USC 1"], TEXTS, set(ROWS))


def test_score_closedbook_value_only():
    assert score("closedbook", ANS, answer(5, []), [], TEXTS, set(ROWS))
    assert not score("closedbook", ANS, answer(6, []), [], TEXTS, set(ROWS))
    assert not score("closedbook", ABS, answer(5, []), [], TEXTS, set(ROWS))


def test_parse_call():
    out = [NS(type="reasoning"), NS(type="function_call", name="abstain", arguments='{"reason": "not_in_corpus"}')]
    assert parse_call(out) == {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}
    assert parse_call([NS(type="message")]) is None


class FakeClient:
    def __init__(self, calls):
        self.calls = list(calls)
        self.responses = self

    def create(self, **kw):
        c = self.calls.pop(0)
        return NS(output=[NS(type="function_call", name=c["name"], arguments=json.dumps(c["arguments"]))],
                  usage=NS(input_tokens=1000, output_tokens=100), model="gpt-x", id="r", status="completed")


def test_run_scores_logs_and_stops_at_budget():
    out = io.StringIO()
    client = FakeClient([answer(5, ["18 USC 1"]), {"name": "abstain", "arguments": {"reason": "detail_absent"}}])
    passed, total, spent = run("ceiling", [ANS, ABS], ROWS, lambda it: None, client, out, max_usd=1.0)
    assert dict(total) == {"T2": 1, "T5B": 1} and dict(passed) == {"T2": 1, "T5B": 1}
    assert abs(spent - 2 * 0.003) < 1e-9
    assert len(out.getvalue().splitlines()) == 2
    passed, total, _ = run("ceiling", [ANS, ABS], ROWS, lambda it: None, FakeClient([answer(5, ["18 USC 1"])]),
                           io.StringIO(), max_usd=0.001)
    assert sum(total.values()) == 1


def test_ceiling_near_miss_accepts_minimum_zero():
    zero = {"name": "answer_with_citations",
            "arguments": {"claims": [{"slot": "min_prison_years", "value": 0}], "citations": ["18 USC 1"]}}
    assert score("ceiling", ABS, zero, ["18 USC 1"], TEXTS, set(ROWS))
    assert not score("closedbook", ABS, zero, [], TEXTS, set(ROWS))


def test_ceiling_prompt_corpus():
    import frontier_probe as F
    it = {"question": "q?"}
    rows = {"42 USC 1": {"heading": "h", "text": "t"}}
    ins, _ = F.prompt("ceiling", it, rows, ["42 USC 1"])
    assert ins == F.CEILING and "Titles 15, 18 and 29" in ins      # registered prompt unchanged
    ins42, text = F.prompt("ceiling", it, rows, ["42 USC 1"], "t42")
    assert "Titles 15, 18, 29 and 42" in ins42 and ins42.endswith(F.CEILING_RULE)
    assert ins42.replace("Titles 15, 18, 29 and 42", "Titles 15, 18 and 29") == F.CEILING
    assert text.startswith("q?") and "### 42 USC 1 — h" in text
