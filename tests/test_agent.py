import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import agent  # noqa: E402
from adapters import SLOTS, SYSTEM_PROMPT, TOOL_SPECS, ScriptedPolicy, parse_output  # noqa: E402
from agent import ContextExceeded, Corpus, Env, StepLogger, run_item  # noqa: E402
from schemas import SCHEMAS, validator  # noqa: E402

ROWS = [
    {"section_id": "15 USC 1692g", "heading": "Validation of debts", "status": "active",
     "text": "\n".join(f"({i}) line {i} " + "x" * 90 for i in range(100))},
    {"section_id": "15 USC 3", "heading": "Repealed", "status": "repealed", "text": ""},
    {"section_id": None, "heading": "Repealed", "status": "repealed", "text": ""},
]
RUN = {"run_id": "t", "model_id": "scripted", "model_revision": "v0", "adapter_id": None, "seed": 0}
ITEM = {"item_id": "i1", "question": "How many days to dispute a debt?"}


class FakeRetriever:
    def search(self, query):
        return {"tool": "search", "query": query, "hits": [
            {"rank": 1, "section_id": "15 USC 1692g", "heading": "Validation of debts", "snippet": "..."}]}


@pytest.fixture
def env(tmp_path):
    p = tmp_path / "sections.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return Env(Corpus(p), FakeRetriever())


def steps(logger):
    return [json.loads(line) for line in logger.steps_path.read_text().splitlines()]


# ---- parse_output ----

@pytest.mark.parametrize("raw, expected", [
    ('{"name": "search", "arguments": {"query": "x"}}', {"name": "search", "arguments": {"query": "x"}}),
    ('<tool_call>\n{"name": "abstain", "arguments": {"reason": "not_in_corpus"}}\n</tool_call>',
     {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}),
    ('<|python_tag|>{"name": "search", "parameters": {"query": "x"}}<|eom_id|>',
     {"name": "search", "arguments": {"query": "x"}}),
    ('{"name": "search", "arguments": "{\\"query\\": \\"x\\"}"}', {"name": "search", "arguments": {"query": "x"}}),
    ('<think>maybe {"name": "abstain", "arguments": {}}</think>Call: {"name": "search", "arguments": {"query": "y"}}',
     {"name": "search", "arguments": {"query": "y"}}),
    ('I will search now: {"name": "search", "arguments": {"query": "z"}}',
     {"name": "search", "arguments": {"query": "z"}}),
    ('<tool_call>{"arguments": {"query": "z"}, "name": "search"}\n\n```json\n{"more": 1}',
     {"name": "search", "arguments": {"query": "z"}}),
])
def test_parse_output(raw, expected):
    assert parse_output(raw) == expected


@pytest.mark.parametrize("raw", [
    "I think the answer is 30 days.",
    '{"name": "search", "arguments": {"query": "x"',            # broken JSON
    '<think>still thinking {"name": "search", "arguments": {}}',  # unclosed think
    '{"tool": "search"}',
    '{"name": "search"}',                                         # no arguments
    'I will search. {"note": 1} then {"name": "search", "arguments": {"query": "z"}}',
    '[{"name": "search", "arguments": {"query": "x"}}, {"name": "abstain", "arguments": {}}]',
    # nested or broken wrappers are never searched
    '{"arguments": {"type": "function", "function": {"name": "search", "parameters": {"query": "x"}}}}',
    '{"arguments": {"function": {"name": "search", "arguments": {"query": "x"}}}',
    '{"arguments": {"name": "search", "arguments": {"query": "x"}}, "name": 3}',
    '</think>{"tool": null, "error": {"code": "parse_error"}}',
])
def test_parse_output_none(raw):
    assert parse_output(raw) is None


# ---- prompt and tool definitions ----

def test_tool_specs_match_schemas():
    assert [t["function"]["name"] for t in TOOL_SPECS] == \
        ["search", "read_section", "answer_with_citations", "abstain"]
    assert SLOTS == ["deadline", "max_fine_usd", "max_prison_years", "min_prison_years",
                     "amount_usd", "applies", "condition", "defined_term"]
    abstain = SCHEMAS["tools"]["$defs"]["abstain_call"]["properties"]["arguments"]["properties"]["reason"]
    assert TOOL_SPECS[3]["function"]["parameters"]["properties"]["reason"]["enum"] == abstain["enum"]
    assert "one tool per turn" in SYSTEM_PROMPT


# ---- environment ----

def test_read_section_pages(env):
    r1, done = env.execute({"name": "read_section", "arguments": {"section_id": "15 USC 1692g"}})
    assert not done and r1["page"] == 1 and r1["n_pages"] > 1
    assert len(r1["text"]) <= agent.PAGE_CHARS and r1["text"].startswith("(0) line 0")
    last, _ = env.execute({"name": "read_section",
                           "arguments": {"section_id": "15 USC 1692g", "page": r1["n_pages"]}})
    assert last["text"].endswith("x" * 90) and "(99) line 99" in last["text"]
    assert validator("results").is_valid(r1) and validator("results").is_valid(last)


def test_inactive_section_is_readable(env):
    r, _ = env.execute({"name": "read_section", "arguments": {"section_id": "15 USC 3"}})
    assert (r["status"], r["n_pages"], r["text"]) == ("repealed", 1, "")


@pytest.mark.parametrize("call, code", [
    ({"name": "read_section", "arguments": {"section_id": "15 USC 1692g", "page": 99}}, "page_out_of_range"),
    ({"name": "read_section", "arguments": {"section_id": "15 USC 9999"}}, "unknown_section"),
    ({"name": "read_section", "arguments": {"section_id": "15 U.S.C. 1692g"}}, "invalid_arguments"),
    ({"name": "delete", "arguments": {}}, "unknown_tool"),
    ({"name": "answer_with_citations", "arguments": {
        "claims": [{"slot": "deadline", "value": {"number": 30, "unit": "days"}}],
        "citations": ["15 USC 9999"]}}, "unknown_section"),
])
def test_invalid_calls_return_errors(env, call, code):
    r, done = env.execute(call)
    assert not done and r["error"]["code"] == code and validator("results").is_valid(r)


def test_terminal_calls(env):
    r, done = env.execute({"name": "abstain", "arguments": {"reason": "not_in_corpus"}})
    assert done and r == {"tool": "abstain", "accepted": True}


# ---- run loop and logging ----

def good_plan():
    return [{"name": "search", "arguments": {"query": "dispute a debt"}},
            {"name": "read_section", "arguments": {"section_id": "15 USC 1692g"}},
            {"name": "answer_with_citations", "arguments": {
                "claims": [{"slot": "deadline", "value": {"number": 30, "unit": "days"}}],
                "citations": ["15 USC 1692g"]}}]


def test_full_trajectory_is_logged(env, tmp_path):
    log = StepLogger(tmp_path / "runs", "t")
    rec = run_item(env, ScriptedPolicy(good_plan()), ITEM, log, RUN, parse_output)
    assert rec == {"run_id": "t", "item_id": "i1", "status": "answered", "steps": 3}
    s = steps(log)
    assert [x["step"] for x in s] == [1, 2, 3] and all(x["valid"] for x in s)
    assert [x["parsed_call"]["name"] for x in s] == ["search", "read_section", "answer_with_citations"]
    assert s[2]["tool_result"] == {"tool": "answer_with_citations", "accepted": True}
    assert all(validator("step_log").is_valid(x) for x in s)
    assert len({x["prompt_sha256"] for x in s}) == 3   # the prompt grows every step


def test_invalid_steps_continue_until_step_limit(env, tmp_path):
    log = StepLogger(tmp_path / "runs", "t")
    plan = [{"name": "read_section", "arguments": {"section_id": "bad id"}}]
    rec = run_item(env, ScriptedPolicy(plan), ITEM, log, RUN, parse_output, step_limit=4)
    assert rec["status"] == "step_limit" and rec["steps"] == 4
    s = steps(log)
    assert [x["valid"] for x in s] == [False] * 4
    assert s[0]["tool_result"]["error"]["code"] == "invalid_arguments" and s[0]["parsed_call"] is None
    assert s[1]["tool_result"]["error"]["code"] == "parse_error"   # "(plan finished)" is not a call


def test_abstained_status(env, tmp_path):
    log = StepLogger(tmp_path / "runs", "t")
    plan = [{"name": "abstain", "arguments": {"reason": "detail_absent"}}]
    assert run_item(env, ScriptedPolicy(plan), ITEM, log, RUN, parse_output)["status"] == "abstained"


def test_context_exceeded(env, tmp_path):
    class Full(ScriptedPolicy):
        def act(self):
            raise ContextExceeded("full")
    log = StepLogger(tmp_path / "runs", "t")
    rec = run_item(env, Full([]), ITEM, log, RUN, parse_output)
    assert rec["status"] == "context_exceeded" and rec["steps"] == 0 and not log.steps_path.exists()


def test_logger_refuses_existing_run(tmp_path):
    StepLogger(tmp_path, "r").item({"x": 1})
    with pytest.raises(SystemExit):
        StepLogger(tmp_path, "r")


def test_logger_rejects_bad_record(tmp_path):
    with pytest.raises(ValueError):
        StepLogger(tmp_path, "r").step({"step": 1})


class FakeTokenizer:
    """Renders tool content like a Llama-3.1 template: tojson on anything iterable."""

    def __init__(self, double_encodes):
        self.double = double_encodes

    def apply_chat_template(self, msgs, **kw):
        out = []
        for m in msgs:
            c = m["content"]
            out.append(json.dumps(c) if (self.double and m["role"] == "tool") else
                       (json.dumps(c) if isinstance(c, dict) else c))
        return "\n".join(out)


def test_tool_message_mode():
    from adapters import tool_message_mode
    assert tool_message_mode(FakeTokenizer(double_encodes=False)) == "str"
    assert tool_message_mode(FakeTokenizer(double_encodes=True)) == "dict"


def test_model_pins_and_lora_targets():
    from adapters import LORA_TARGETS, MODEL_REVISIONS
    # 6 + 11 (extension) + 3 (ablations A2, A9)
    assert len(MODEL_REVISIONS) == 20 and all(len(r) == 40 for r in MODEL_REVISIONS.values())
    assert "out_proj" not in LORA_TARGETS and "conv1d" not in LORA_TARGETS   # PEFT refuses both on Mamba


# ---- OpenAI policy, with a fake client (no network, no cost) ----

from types import SimpleNamespace as NS  # noqa: E402


class FakeResponses:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append({**kw, "input": list(kw["input"])})
        output, text = self.replies.pop(0)
        return NS(output=output, output_text=text, model="gpt-6.1-sol", id=f"resp_{len(self.calls)}",
                  status="completed",
                  usage=NS(input_tokens=900, output_tokens=120,
                           output_tokens_details=NS(reasoning_tokens=80),
                           input_tokens_details=NS(cached_tokens=0)))


def fn_call(name, args, call_id):
    return NS(type="function_call", name=name, arguments=json.dumps(args), call_id=call_id)


def test_openai_policy_full_trajectory(env, tmp_path):
    from adapters import OpenAIPolicy
    reasoning = NS(type="reasoning", id="rs_1")
    fake = FakeResponses([
        ([reasoning, fn_call("search", {"query": "dispute a debt"}, "c1")], ""),
        ([fn_call("read_section", {"section_id": "15 USC 1692g"}, "c2")], ""),
        ([fn_call("answer_with_citations", {
            "claims": [{"slot": "deadline", "value": {"number": 30, "unit": "days"}}],
            "citations": ["15 USC 1692g"]}, "c3")], ""),
    ])
    policy = OpenAIPolicy("gpt-6.1-sol", client=NS(responses=fake))
    log = StepLogger(tmp_path / "runs", "t")
    rec = run_item(env, policy, ITEM, log, RUN, parse_output)
    assert rec["status"] == "answered" and rec["steps"] == 3
    s = steps(log)
    assert all(x["valid"] for x in s) and all(validator("step_log").is_valid(x) for x in s)
    assert s[0]["response"]["model"] == "gpt-6.1-sol" and s[0]["response"]["reasoning_tokens"] == 80
    assert s[0]["tokens"] == {"prompt": 900, "completion": 120}
    first, second = fake.calls[0], fake.calls[1]
    assert first["reasoning"] == {"effort": "medium"} and first["parallel_tool_calls"] is False
    assert first["store"] is False and first["instructions"] == SYSTEM_PROMPT
    assert "tool_choice" not in first and "temperature" not in first
    assert [t["name"] for t in first["tools"]] == [t["function"]["name"] for t in TOOL_SPECS]
    # reasoning and the call go back, followed by the tool result with the matching call_id
    assert second["input"][1] is reasoning
    assert second["input"][3]["type"] == "function_call_output" and second["input"][3]["call_id"] == "c1"


def test_openai_policy_text_reply_is_parse_error_then_user_message(env, tmp_path):
    from adapters import OpenAIPolicy
    fake = FakeResponses([([NS(type="message")], "The answer is 30 days."),
                          ([fn_call("abstain", {"reason": "not_in_corpus"}, "c1")], "")])
    log = StepLogger(tmp_path / "runs", "t")
    rec = run_item(env, OpenAIPolicy("gpt-6.1-sol", client=NS(responses=fake)), ITEM, log, RUN, parse_output)
    s = steps(log)
    assert rec["status"] == "abstained" and s[0]["tool_result"]["error"]["code"] == "parse_error"
    assert s[0]["raw_output"] == "The answer is 30 days." and fake.calls[1]["input"][-1]["role"] == "user"


def test_history_text_replaces_only_cut_off_output_without_a_call():
    from adapters import history_text
    cut = "<think>" + "still thinking " * 100
    assert history_text(cut, 1024, 1024) == "[output cut off at 1024 tokens]"
    call = '{"name": "search", "arguments": {"query": "x"}}'
    assert history_text(call, 1024, 1024) == call          # at the limit but has a call
    bad = '{"name": "search", "arguments": '               # broken, but stopped by itself
    assert history_text(bad, 40, 1024) == bad


# ---- Ablation settings (docs/preregistration-abl-v1.md) ----

def test_tokenizer_source_and_pad():
    from types import SimpleNamespace
    from adapters import MODEL_REVISIONS, pad_id_for, tokenizer_source
    assert tokenizer_source("tiiuae/Falcon-H1-1.5B-Base") == (
        "tiiuae/Falcon-H1-1.5B-Instruct", MODEL_REVISIONS["tiiuae/Falcon-H1-1.5B-Instruct"])
    assert tokenizer_source("facebook/MobileLLM-R1-140M-base")[0] == "facebook/MobileLLM-R1-140M"
    assert tokenizer_source("Qwen/Qwen2.5-3B-Instruct")[0] == "Qwen/Qwen2.5-3B-Instruct"
    tok = SimpleNamespace(pad_token_id=65536, eos_token_id=11)
    assert pad_id_for(tok, 65536) == 11 and pad_id_for(tok, 65537) == 65536
    assert pad_id_for(SimpleNamespace(pad_token_id=None, eos_token_id=2), 100) == 2


def test_call_schema_accepts_tool_calls_only():
    import jsonschema
    from adapters import call_schema
    v = jsonschema.Draft202012Validator(call_schema())
    ok = [{"name": "search", "arguments": {"query": "wire fraud penalty"}},
          {"name": "read_section", "arguments": {"section_id": "18 USC 1343", "page": 2}},
          {"name": "answer_with_citations", "arguments": {
              "claims": [{"slot": "max_prison_years", "value": 20},
                         {"slot": "deadline", "value": {"number": 30, "unit": "days"}}],
              "citations": ["18 USC 1343"]}},
          {"name": "abstain", "arguments": {"reason": "not_in_corpus"}}]
    bad = [{"name": "search", "arguments": {}},
           {"name": "lookup", "arguments": {"query": "x"}},
           {"name": "search", "arguments": {"query": "x", "k": 3}},
           {"name": "answer_with_citations", "arguments": {"claims": [{"slot": "nope", "value": 1}],
                                                            "citations": []}},
           {"name": "abstain", "arguments": {"reason": "unsure"}}]
    assert all(v.is_valid(c) for c in ok)
    assert not any(v.is_valid(c) for c in bad)


def test_env_search_modes_and_page_size(tmp_path):
    from agent import Corpus, Env
    sec = tmp_path / "s.jsonl"
    sec.write_text(json.dumps({"section_id": "18 USC 1", "heading": "h", "status": "active",
                               "text": "a" * 9000}) + "\n")
    calls = []

    class Ret:
        def search(self, query, mode="fused", first=()):
            calls.append((mode, tuple(first)))
            return {"tool": "search", "query": query, "hits": []}

    env = Env(Corpus(sec), Ret())
    env.execute({"name": "search", "arguments": {"query": "q"}})
    env.search_mode = "bm25"
    env.execute({"name": "search", "arguments": {"query": "q"}})
    env.search_mode, env.gold = "gold", ["18 USC 1"]
    env.execute({"name": "search", "arguments": {"query": "q"}})
    assert calls == [("fused", ()), ("bm25", ()), ("fused", ("18 USC 1",))]
    assert len(Corpus(sec).pages("18 USC 1")) == 3
    assert len(Corpus(sec, page_chars=16000).pages("18 USC 1")) == 1


def test_stop_ids_adds_sibling_end_of_turn():
    from adapters import stop_ids
    assert stop_ids(11, [11, 228]) == [11, 228]
    assert stop_ids([2], 2) == [2]
    assert stop_ids(None, [11, 228]) == [11, 228]
