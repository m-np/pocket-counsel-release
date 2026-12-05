#!/usr/bin/env python3
"""M1 gates with the frontier model, one API call per item, no search.

Usage:
    python3 -I scripts/frontier_probe.py MODE SECTIONS.jsonl INDEX_DIR OUT.jsonl MAX_USD ITEMS.jsonl [...] [--corpus t42]

--corpus t42 (prereg-t42-v1): the system prompt names Titles 15, 18, 29 and 42; pass the
four-title SECTIONS and INDEX_DIR. Default v0 is the registered prompt, unchanged.

MODE:
- closedbook (spec section 7, rule 5): the question only, no sections. The model answers
  from memory or abstains. Reported per type: share of answerable items whose value is
  right (check_answer; citations not needed), and share of T5 items it abstains on.
  A high score means the item is guessable or contaminated.
- ceiling (spec section 9, gate 4): the question plus the full text of the gold sections
  (answerable: required; T5 kind B: read_first; T5 kind A: the top search hit). Scored
  with success_recovered as if those sections had been read. Must be near 100%.

Only answer_with_citations and abstain are offered, and a call is required. Test items
only. The run stops before the next call once the cost passes MAX_USD. Every response
is logged to OUT.jsonl with its usage and the model name the API returns.
"""
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters import CORPUS_TITLES, FRONTIER_EFFORT, SYSTEM_PROMPT, TOOL_SPECS, flat_tool, system_prompt  # noqa: E402
from schemas import validate_call  # noqa: E402
from scoring import support_texts, check_answer, success_recovered  # noqa: E402

MODEL = "gpt-6.1-sol"
PRICE_IN, PRICE_OUT = 2.0, 10.0        # $ per 1M tokens, checked 2026-11-06 (decisions.md, T08)
MAX_OUTPUT = 25000
SECTION_CHARS = 24000                  # cap per given section, so one long section cannot dominate cost

CLOSED = (SYSTEM_PROMPT.split("\n")[0] + "\nYou have no tools to search or read sections. Answer from what you "
          "know: call answer_with_citations with your best answer and the sections you believe apply, or call "
          "abstain if you cannot answer.")
# The full agent system prompt, so answers follow the same rules as in agent runs (the first
# ceiling run used only its first line: the model cited subsections such as "18 USC 1531(a)").
CEILING_RULE = ("\nYou cannot search or read in this task: the sections you need are given below "
                "the question. Cite them by the IDs in their ### headers, exactly as written, with no subsection.")
CEILING = SYSTEM_PROMPT + CEILING_RULE


def ceiling_instructions(corpus="v0"):
    return system_prompt(corpus) + CEILING_RULE


def given_sections(item, top_hit):
    g = item["gold"]
    if g["action"] == "answer":
        return g["required"]
    return g.get("read_first") or ([top_hit] if top_hit else [])


def prompt(mode, item, rows, sections, corpus="v0"):
    if mode == "closedbook":
        return CLOSED, item["question"]
    parts = [item["question"], ""]
    for sid in sections:
        parts += [f"### {sid} — {rows[sid]['heading']}", rows[sid]["text"][:SECTION_CHARS], ""]
    return ceiling_instructions(corpus), "\n".join(parts)


def tools():
    return [flat_tool(t) for t in TOOL_SPECS if t["function"]["name"] in ("answer_with_citations", "abstain")]


def parse_call(output):
    """First function call in a Responses output list -> {"name", "arguments"} or None."""
    for o in output:
        if getattr(o, "type", None) == "function_call":
            try:
                return {"name": o.name, "arguments": json.loads(o.arguments)}
            except json.JSONDecodeError:
                return None
    return None


def score(mode, item, call, sections, texts, known_ids):
    """True / False for one item (see module docstring)."""
    g = item["gold"]
    if call is None:
        return False
    if mode == "closedbook" and g["action"] == "abstain":
        return call["name"] == "abstain"            # "minimum 0" needs a read, so closed-book can only abstain
    if g["action"] == "answer" and (call["name"] != "answer_with_citations"
                                    or not isinstance(call["arguments"].get("claims"), list)):
        return False
    if mode == "closedbook":
        try:
            return check_answer(call["arguments"]["claims"], g)
        except (KeyError, TypeError):
            return False
    ok = validate_call(call, known_ids=known_ids) is None
    traj = [{"parsed_call": {"name": "read_section", "arguments": {"section_id": s}}, "valid": True,
             "tool_result": {"tool": "read_section", "section_id": s}} for s in sections]
    traj.append({"parsed_call": call, "valid": ok, "tool_result": {"accepted": ok}})
    return success_recovered(traj, g, texts)


def group(item):
    return item["type"] + item.get("t5_kind", "") + (" para" if item["template_id"] == "t2.para" else "")


def run(mode, items, rows, top_hit_of, client, out, max_usd, model=MODEL, corpus="v0"):
    """Returns (per-group Counter of passes, per-group Counter of items, cost in $)."""
    texts = support_texts(rows.values())
    passed, total, spent = Counter(), Counter(), 0.0
    for it in items:
        if spent >= max_usd:
            print(f"budget reached (${spent:.2f}); stopping")
            break
        secs = given_sections(it, top_hit_of(it) if mode == "ceiling" and it["gold"]["action"] == "abstain" else None)
        instructions, text = prompt(mode, it, rows, secs, corpus)
        r = client.responses.create(
            model=model, instructions=instructions, input=[{"role": "user", "content": text}], tools=tools(),
            tool_choice="required", reasoning={"effort": FRONTIER_EFFORT}, parallel_tool_calls=False,
            store=False, max_output_tokens=MAX_OUTPUT)
        spent += (r.usage.input_tokens * PRICE_IN + r.usage.output_tokens * PRICE_OUT) / 1e6
        call = parse_call(r.output)
        ok = score(mode, it, call, secs, texts, set(rows))
        g = group(it)
        total[g] += 1
        passed[g] += ok
        out.write(json.dumps({"mode": mode, "corpus": corpus, "item_id": it["item_id"], "group": g, "pass": ok, "call": call,
                              "given": secs, "model": r.model, "id": r.id, "status": r.status,
                              "tokens": {"prompt": r.usage.input_tokens, "completion": r.usage.output_tokens},
                              "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n")
        out.flush()
    return passed, total, spent


def main(argv):
    corpus = "v0"
    if "--corpus" in argv:
        i = argv.index("--corpus")
        corpus, argv = argv[i + 1], argv[:i] + argv[i + 2:]
        if corpus not in CORPUS_TITLES:
            raise SystemExit(f"--corpus must be one of {sorted(CORPUS_TITLES)}")
    if len(argv) < 7 or argv[1] not in ("closedbook", "ceiling"):
        print(__doc__)
        return 2
    mode, sections, index_dir, out_path, max_usd = argv[1], argv[2], argv[3], argv[4], float(argv[5])
    items = [json.loads(line) for p in argv[6:] for line in open(p, encoding="utf-8")]
    items = [it for it in items if it["split"] == "test" and it["type"] != "T1"]
    rows = {}
    for line in open(sections, encoding="utf-8"):
        r = json.loads(line)
        if r["section_id"]:
            rows[r["section_id"]] = r
    top = lambda it: None  # noqa: E731
    if mode == "ceiling":
        from retriever import Retriever
        ret = Retriever(sections, index_dir)
        top = lambda it: (ret.search(it["question"])["hits"] or [{"section_id": None}])[0]["section_id"]  # noqa: E731
    from openai import OpenAI
    with open(out_path, "a", encoding="utf-8") as out:
        passed, total, spent = run(mode, items, rows, top, OpenAI(), out, max_usd, corpus=corpus)
    for g in sorted(total):
        print(f"{g:9} {total[g]:4}  {passed[g] / total[g]:.2f}")
    print(f"cost ${spent:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
