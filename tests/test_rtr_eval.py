import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rtr_eval as R  # noqa: E402
from adapters import parse_output  # noqa: E402
from agent import Corpus, Env, run_item  # noqa: E402
from eval_lora import ItemBuffer  # noqa: E402
from schemas import validator  # noqa: E402
from scoring import success_recovered  # noqa: E402

RUN = {"run_id": "r", "model_id": "m", "model_revision": "v", "adapter_id": None, "seed": 0}


class FakeModel:
    def act(self):
        self.calls = getattr(self, "calls", 0) + 1
        return {"raw_output": self.reply, "prompt_sha256": "0" * 64, "tokens": {"prompt": 9, "completion": 5}, "latency_ms": 1.0}


class Policy(R.RTRMixin, FakeModel):
    def __init__(self, corpus, reply):
        self.corpus, self.reply = corpus, reply


class FakeRetriever:
    def search(self, query):
        return {"tool": "search", "query": query, "hits": [
            {"rank": i, "section_id": f"18 USC {i}", "heading": "H", "snippet": "fined not more than $500" if i == 1 else "x"}
            for i in range(1, 6)]}


def run(tmp_path, reply):
    long = "\n".join(["filler line of text"] * 300) + "\nfined not more than $500"
    rows = [{"section_id": f"18 USC {i}", "heading": "H", "status": "active", "text": long if i == 1 else "x y z"}
            for i in range(1, 6)]
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    corpus, buf = Corpus(path), ItemBuffer()
    p = Policy(corpus, reply)
    rec = run_item(Env(corpus, FakeRetriever()), p, {"item_id": "a", "question": "What is the fine?"}, buf, RUN,
                   parse_output, step_limit=R.STEPS)
    for s in buf.steps:
        assert validator("step_log").is_valid(s)
    return p, rec, buf.steps, {r["section_id"]: r["heading"] + "\n" + r["text"] for r in rows}


def test_one_model_call_scored_by_frozen_scorer(tmp_path):
    call = {"name": "answer_with_citations", "arguments": {
        "claims": [{"slot": "max_fine_usd", "value": 500}], "citations": ["18 USC 1"]}}
    p, rec, steps, texts = run(tmp_path, json.dumps(call))
    assert p.calls == 1 and rec["status"] == "answered" and len(steps) == 7
    assert steps[1]["tool_result"]["page"] == 2       # the page with the snippet, not page 1
    assert "fined not more than $500" in p.messages[1]["content"]
    gold = {"action": "answer", "claims": call["arguments"]["claims"], "required": ["18 USC 1"], "optional": []}
    assert success_recovered(steps, gold, texts)


def test_invalid_reply_gets_no_second_call(tmp_path):
    p, rec, steps, _ = run(tmp_path, "The fine is $500.")
    assert p.calls == 1 and rec["status"] == "step_limit" and not steps[-1]["valid"]


def test_page_of_and_tools():
    assert R.page_of("b c", ["a", "b c d"]) == 2
    assert R.page_of("zzz", ["a", "b"]) == 1 and R.page_of("", ["a"]) == 1
    assert [t["function"]["name"] for t in R.FINAL_TOOLS] == ["answer_with_citations", "abstain"]


def test_tools_text_only_when_template_drops_tools():
    class Tok:
        def __init__(self, shows):
            self.shows = shows

        def apply_chat_template(self, msgs, tools, **kw):
            return json.dumps(msgs) + (json.dumps(tools) if self.shows else "")
    assert R.tools_text(Tok(True), R.FINAL_TOOLS) == ""
    assert "max_prison_years" in R.tools_text(Tok(False), R.FINAL_TOOLS)
