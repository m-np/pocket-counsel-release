import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from schemas import SCHEMAS, uslm_to_section_id, validate_call, validator  # noqa: E402

EX = ROOT / "tests" / "data" / "schema_examples"
CALLS = json.loads((EX / "calls.json").read_text())
RESULTS = json.loads((EX / "results.json").read_text())
for case in CALLS["invalid"]:
    if case["call"] == {"name": "search", "arguments": {"query": "QUERY_301"}}:
        case["call"]["arguments"]["query"] = "x" * 301

STEP = {
    "schema_version": "0.1", "run_id": "r1", "model_id": "tiiuae/Falcon-H1-0.5B-Instruct",
    "model_revision": "abc123", "adapter_id": None, "seed": 0, "item_id": "T2-0001", "step": 1,
    "prompt_sha256": "0" * 64, "raw_output": '{"name": "search", "arguments": {"query": "x"}}',
    "parsed_call": {"name": "search", "arguments": {"query": "x"}}, "valid": True,
    "tool_result": {"tool": "search", "query": "x", "hits": []},
    "tokens": {"prompt": 512, "completion": 20}, "latency_ms": 41.5,
    "timestamp": "2026-11-02T18:00:00Z",
}


@pytest.mark.parametrize("name", list(SCHEMAS))
def test_schema_is_valid_json_schema(name):
    Draft202012Validator.check_schema(SCHEMAS[name])


@pytest.mark.parametrize("call", CALLS["valid"], ids=lambda c: c["name"])
def test_valid_calls_pass(call):
    assert validate_call(call) is None


@pytest.mark.parametrize("case", CALLS["invalid"], ids=lambda c: c["why"])
def test_invalid_calls_fail_with_code(case):
    err = validate_call(case["call"])
    assert err is not None and err["error"]["code"] == case["code"]
    assert validator("results").is_valid(err), "error must itself be a valid result"


def test_unknown_section_needs_corpus():
    call = {"name": "answer_with_citations", "arguments": {
        "claims": [{"slot": "amount_usd", "value": 1}], "citations": ["18 USC 1001", "18 USC 9999"]}}
    assert validate_call(call) is None
    err = validate_call(call, known_ids={"18 USC 1001"})
    assert err["error"]["code"] == "unknown_section" and "18 USC 9999" in err["error"]["message"]
    read = {"name": "read_section", "arguments": {"section_id": "18 USC 9999"}}
    assert validate_call(read, known_ids={"18 USC 1001"})["error"]["code"] == "unknown_section"
    assert validate_call({"name": "search", "arguments": {"query": "x"}}, known_ids=set()) is None


@pytest.mark.parametrize("result", RESULTS["valid"], ids=lambda r: str(r["tool"]))
def test_valid_results_pass(result):
    assert validator("results").is_valid(result)


@pytest.mark.parametrize("case", RESULTS["invalid"], ids=lambda c: c["why"])
def test_invalid_results_fail(case):
    assert not validator("results").is_valid(case["result"])


def test_step_log_record():
    v = validator("step_log")
    assert v.is_valid(STEP)
    assert v.is_valid({**STEP, "parsed_call": None, "valid": False,
                       "tool_result": {"tool": None, "error": {"code": "parse_error", "message": "m"}}})
    for bad in ({**STEP, "prompt_sha256": "abc"}, {**STEP, "step": 0}, {**STEP, "extra": 1},
                {k: x for k, x in STEP.items() if k != "tokens"}):
        assert not v.is_valid(bad)


@pytest.mark.parametrize("uslm, expected", [
    ("/us/usc/t15/s1681", "15 USC 1681"),
    ("/us/usc/t15/s1681c–1", "15 USC 1681c-1"),
    ("/us/usc/t18/s1028A", "18 USC 1028A"),
    ("/us/usc/t15/s32 ", "15 USC 32"),
    ("/us/usc/t15/s81...134", None),
    ("/us/usc/t15/s32 /us/usc/t15/s33", None),
    ("/us/usc/t15/s1681/a", None),
    ("/us/usc/t15/ch41", None),
])
def test_uslm_to_section_id(uslm, expected):
    assert uslm_to_section_id(uslm) == expected
