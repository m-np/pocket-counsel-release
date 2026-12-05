import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from judge_items import judge, kind, parse, review, sections_for, user_text  # noqa: E402

ROWS = {"18 USC 1": {"heading": "Theft", "text": "imprisoned not more than 5 years"},
        "18 USC 2": {"heading": "Other", "text": "x"}}
T2 = {"item_id": "t2-a", "type": "T2", "split": "test", "template_id": "t2.prison.1", "question": "How long?",
      "gold": {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"],
               "optional": []}, "source_text": "imprisoned not more than 5 years"}
T5A = {"item_id": "t5a-a", "type": "T5", "t5_kind": "A", "split": "test", "template_id": "t2.prison.1",
       "question": "Q?", "gold": {"action": "abstain"}}
REF = dict(T2, item_id="t3-r", type="T3", gold=dict(T2["gold"], required=["18 USC 2", "18 USC 1"]))
CMP = dict(REF, item_id="t3-c", template_id="t3.cmp.prison.1")


def resp(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="thinking"), NS(type="text", text=text)],
              usage=NS(input_tokens=2000, output_tokens=1000), model="m", id="r")


def test_kind_and_sections():
    assert [kind(x) for x in (T2, T5A, REF, CMP)] == ["T2", "T5A", "T3 ref", "T3 compare"]
    assert sections_for(T2, ["18 USC 2"])[0] == ["18 USC 1"]
    assert sections_for(T5A, ["18 USC 2"])[0] == ["18 USC 2"]


def test_user_text_has_checks_gold_and_section():
    t = user_text(T2, ROWS, ["18 USC 1"], 100)
    assert "Checks:" in t and "max_prison_years = 5 years" in t and "### 18 USC 1 — Theft" in t


def test_parse():
    assert parse(resp('{"verdict": "GOOD", "reason": "ok", "quote": "q"}')) == ("GOOD", "ok", "q")
    assert parse(resp("", stop="refusal"))[0] == "SUSPECT"
    assert parse(resp("not json"))[0] == "SUSPECT"


class Fake:
    def __init__(self, texts):
        self.texts = list(texts)
        self.messages = self

    def create(self, **kw):
        assert "fallbacks" not in kw and kw["model"] == "claude-fable-5-1"
        return resp(self.texts.pop(0))


def test_judge_logs_skips_done_and_stops_at_budget():
    out = io.StringIO()
    spent = judge([T2, T5A], ROWS, lambda it: ["18 USC 2"], Fake(['{"verdict": "GOOD", "reason": "", "quote": ""}'] * 2),
                  out, 10.0)
    assert len(out.getvalue().splitlines()) == 2 and abs(spent - 2 * 0.07) < 1e-9
    out = io.StringIO()
    judge([T2, T5A], ROWS, lambda it: [], Fake(['{"verdict": "GOOD", "reason": "", "quote": ""}']), out, 10.0,
          done={"t2-a"})
    assert json.loads(out.getvalue())["item_id"] == "t5a-a"
    out = io.StringIO()
    judge([T2, T5A], ROWS, lambda it: [], Fake(['{"verdict": "GOOD", "reason": "", "quote": ""}']), out, 0.01)
    assert len(out.getvalue().splitlines()) == 1


def test_review_takes_all_suspect_and_share_of_good():
    v = [{"item_id": f"g{i}", "kind": "T2", "verdict": "GOOD"} for i in range(10)] + \
        [{"item_id": "s1", "kind": "T2", "verdict": "SUSPECT"}]
    ids = review(v)
    assert "s1" in ids and len(ids) == 1 + 2 and review(v) == ids


def test_kinds_for_t4_and_para_and_all_eval():
    from judge_items import CHECKS, all_eval
    t4 = dict(T2, type="T4", template_id="t4.hand")
    para = dict(T2, template_id="t2.para")
    assert kind(t4) == "T4" and kind(para) == "T2 para"
    assert {"T4", "T2 para"} <= set(CHECKS)
    items = [T2, dict(T2, item_id="x", split="train"), dict(T2, item_id="y", split="dev")]
    assert [it["item_id"] for it in all_eval(items)] == ["t2-a", "y"]


def test_review_n_takes_every_suspect_and_n_good_in_total():
    from judge_items import review_n
    vs = [{"item_id": f"g{i}", "verdict": "GOOD", "kind": "T2" if i % 2 else "T4"} for i in range(30)]
    vs += [{"item_id": "s1", "verdict": "SUSPECT", "kind": "T3"}]
    ids = review_n(vs, 10)
    assert ids[0] == "s1" and len(ids) == 11 and len(set(ids)) == 11
    assert ids == review_n(vs, 10)                      # seeded
    assert len(review_n(vs[:3], 10)) == 3               # fewer GOOD than asked
