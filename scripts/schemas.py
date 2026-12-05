"""T03 helpers: validate tool calls against the v0.1 JSON schemas.

validate_call(call, known_ids=None) -> None if valid, else an error result
(results.json, error_result). The environment returns that error to the
agent, counts the step as invalid, and continues (D8).

uslm_to_section_id(identifier) -> model-facing section ID (D1) or None.
"""
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas" / "v0.1"
BASE = "https://github.com/m-np/pocket-counsel/schemas/v0.1/"
NAMES = ("tools", "results", "answer", "step_log", "item")
TOOLS = {
    "search": "search_call",
    "read_section": "read_section_call",
    "answer_with_citations": "answer_call",
    "abstain": "abstain_call",
}

SCHEMAS = {n: json.loads((SCHEMA_DIR / f"{n}.json").read_text()) for n in NAMES}
REGISTRY = Registry().with_resources(
    [(BASE + f"{n}.json", Resource.from_contents(s)) for n, s in SCHEMAS.items()])
SECTION_ID = re.compile(SCHEMAS["tools"]["$defs"]["section_id"]["pattern"])
USLM_ID = re.compile(r"^/us/usc/t(\d+)/s([^/]+)$")


def validator(name, pointer=""):
    return Draft202012Validator({"$ref": BASE + f"{name}.json{pointer}"},
                                registry=REGISTRY)


CALL_VALIDATORS = {t: validator("tools", f"#/$defs/{d}") for t, d in TOOLS.items()}


def error(tool, code, message):
    return {"tool": tool, "error": {"code": code, "message": message}}


def cited_ids(call):
    args = call["arguments"]
    if call["name"] == "read_section":
        return [args["section_id"]]
    if call["name"] == "answer_with_citations":
        return list(args["citations"])
    return []


def validate_call(call, known_ids=None):
    """Check one canonical call. known_ids (a set) enables the corpus check."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return error(None, "invalid_arguments", "call must be an object with a string name")
    name = call["name"]
    if name not in TOOLS:
        return error(None, "unknown_tool", f"unknown tool: {name}")
    err = best_match(CALL_VALIDATORS[name].iter_errors(call))
    if err is not None:
        return error(name, "invalid_arguments", err.message)
    if name == "answer_with_citations":
        slots = [c["slot"] for c in call["arguments"]["claims"]]
        if len(slots) != len(set(slots)):
            return error(name, "invalid_arguments", "each slot may appear only once")
    if known_ids is not None:
        missing = [s for s in cited_ids(call) if s not in known_ids]
        if missing:
            return error(name, "unknown_section", f"not in corpus: {', '.join(missing)}")
    return None


def uslm_to_section_id(identifier):
    """'/us/usc/t15/s1681c–1' -> '15 USC 1681c-1'. None if not addressable (D1)."""
    m = USLM_ID.match(identifier.strip())
    if not m:
        return None
    sid = f"{m.group(1)} USC {m.group(2).strip().replace(chr(0x2013), '-')}"
    return sid if SECTION_ID.match(sid) else None
