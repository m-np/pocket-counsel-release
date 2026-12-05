import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adapters import SYSTEM_PROMPT, parse_output  # noqa: E402
from eval_t1 import replay, route, run_t1_item, run_with_retries, summarize  # noqa: E402

PC = Path(os.environ.get("PC_DATA", str(Path(__file__).resolve().parents[2] / "pocket-counsel-data")))


class Stub:
    """Policy with the HFPolicy history format; act() returns a fixed output."""

    def __init__(self, raw, fail=0):
        self.raw, self.fail = raw, fail

    def start(self, item):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["question"]}]

    def observe(self, result):
        self.messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})

    def act(self):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("CUDA out of memory")
        return {"raw_output": self.raw, "tokens": {"prompt": 1, "completion": 1}}


SEARCH = {"tool": "search", "query": "q", "hits": [{"rank": 1, "section_id": "18 USC 1", "heading": "H", "snippet": "s"}]}
ITEM = {"item_id": "t1-x", "split": "test", "question": "Q?", "gold": {
    "action": "next_action", "state": [{"call": {"name": "search", "arguments": {"query": "q"}}, "result": SEARCH}],
    "valid_actions": [{"name": "search"}, {"name": "read_section", "section_ids": ["18 USC 1"]}]}}
KNOWN = {"18 USC 1", "18 USC 2"}


def call(name, **args):
    return json.dumps({"name": name, "arguments": args})


@pytest.mark.parametrize("names,want", [
    (["search"], "start"), (["answer_with_citations"], "answer now"),
    (["abstain", "answer_with_citations"], "near miss read"), (["abstain", "search", "read_section"], "abstain allowed"),
    (["search", "read_section"], "search or read")])
def test_route(names, want):
    assert route({"valid_actions": [{"name": n} for n in names]}) == want


def test_replay_builds_the_training_history():
    p = Stub("")
    replay(p, ITEM)
    assert [m["role"] for m in p.messages] == ["system", "user", "assistant", "tool"]
    assert p.messages[2]["content"] == '{"name": "search", "arguments": {"query": "q"}}'
    assert json.loads(p.messages[3]["content"]) == SEARCH


def test_valid_read_passes_and_wrong_section_or_tool_fails():
    ok = run_t1_item(Stub(call("read_section", section_id="18 USC 1")), ITEM, KNOWN, parse_output, "r")
    assert ok["ok"] and ok["route"] == "search or read"
    assert not run_t1_item(Stub(call("read_section", section_id="18 USC 2")), ITEM, KNOWN, parse_output, "r")["ok"]
    assert not run_t1_item(Stub(call("abstain", reason="not_in_corpus")), ITEM, KNOWN, parse_output, "r")["ok"]
    assert not run_t1_item(Stub("not json"), ITEM, KNOWN, parse_output, "r")["ok"]


def test_oom_retries_then_infra_failed():
    p = Stub(call("search", query="x"), fail=2)
    rec = run_with_retries(lambda it: run_t1_item(p, it, KNOWN, parse_output, "r"), ITEM, "r")
    assert rec["ok"] and rec["status"] == "done"
    p = Stub(call("search", query="x"), fail=10)
    rec = run_with_retries(lambda it: run_t1_item(p, it, KNOWN, parse_output, "r"), ITEM, "r")
    assert rec["status"] == "infra_failed" and not rec["ok"]


def test_summarize():
    recs = [{"route": "start", "ok": True, "status": "done"}, {"route": "start", "ok": False, "status": "infra_failed"},
            {"route": "answer now", "ok": True, "status": "done"}]
    s = summarize(recs)
    assert s["n"] == 3 and s["correct"] == 2 and s["infra_failed"] == 1
    assert s["by_route"] == {"answer now": {"n": 1, "accuracy": 1.0}, "start": {"n": 2, "accuracy": 0.5}}


def test_real_t1_items_route_a_search_correctly():
    path = PC / "items" / "t1_v0.jsonl"
    if not path.exists():
        pytest.skip("no local data")
    from agent import Corpus
    known = Corpus(PC / "sections" / "sections_v0.jsonl").ids
    items = [json.loads(line) for line in open(path)]
    for it in items:
        rec = run_t1_item(Stub(call("search", query="x")), it, known, parse_output, "r")
        assert rec["ok"] == any(a["name"] == "search" for a in it["gold"]["valid_actions"]), it["item_id"]
    routes = {route(it["gold"]) for it in items}
    assert routes == {"start", "answer now", "near miss read", "abstain allowed", "search or read"}
