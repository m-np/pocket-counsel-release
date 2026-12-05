"""T06 adapters (D9): what the model sees, and how its output becomes a canonical call.

The same system prompt and tool definitions go to every model. Each family's
chat template renders them (tokenizer.apply_chat_template with tools=...).
parse_output() applies one strict rule to every model: see its docstring.
Validation of the call happens later, in the environment (validate_call).
"""
import hashlib
import json
import re
import time

from agent import ContextExceeded
from schemas import SCHEMAS

CONTEXT_BUDGET = 16384   # tokens; Falcon-H1 0.5B caps it (models.md). Provisional.
MAX_NEW_TOKENS = 1024    # per step; reasoning models need room to think. Provisional.
FRONTIER_EFFORT = "medium"     # fixed for every frontier run (decisions.md, T08)
FRONTIER_MAX_OUTPUT = 25000    # OpenAI's advice; reasoning tokens count toward it

# Pinned commits (T07); ablation checkpoints at the end.
MODEL_REVISIONS = {
    "facebook/MobileLLM-R1-140M": "df21db6bd739b9b82c2caf2647b724ed63b8521e",
    "facebook/MobileLLM-R1-360M": "ac72186c210d932d27eb63c1bd2d103d82ca2ed1",
    "facebook/MobileLLM-R1-950M": "aa7d61df54d764738d32c220e107ed5f292d56eb",
    "tiiuae/Falcon-H1-0.5B-Instruct": "8f2587ca06bff78d8fa1adfccbe8c24d5f86b368",
    "tiiuae/Falcon-H1-1.5B-Instruct": "80ebc50d7799a440b96c93bb6686a3924a09b0cb",
    "tiiuae/Falcon-H1-3B-Instruct": "01087ec4c132d7f186908716b3530ea187f062a1",
    # Extension (docs/preregistration-ext-v1.md, pinned 2026-11-13)
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": "31b70e2e869a7173562077fd711b654946d38674",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "google/gemma-3-270m-it": "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3",
    "google/gemma-3-1b-it": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
    "google/gemma-3-4b-it": "093f9f388b31de276ce2de164bdc2081324b9767",
    "tiiuae/Falcon-H1-7B-Instruct": "41e72f27effbab80cd45b6e884688452253a3686",
    # Ablations (docs/preregistration-abl-v1.md, pinned 2026-11-21): A2 base checkpoints, A9 depth
    "facebook/MobileLLM-R1-140M-base": "27cb0e3b88e117559000732d26d3b08d0339cf7e",
    "tiiuae/Falcon-H1-1.5B-Base": "06d7330266253c20784f58b0a846dc09a9d12cee",
    "tiiuae/Falcon-H1-1.5B-Deep-Instruct": "b6648636ddc906688974282de6e7a243395f5423",
}

# A2: base checkpoints have no chat template; they use their post-trained sibling's
# tokenizer and template (prereg-abl-v1). Every other model uses its own.
TOKENIZER_SOURCE = {
    "facebook/MobileLLM-R1-140M-base": "facebook/MobileLLM-R1-140M",
    "tiiuae/Falcon-H1-1.5B-Base": "tiiuae/Falcon-H1-1.5B-Instruct",
}


def tokenizer_source(model_id):
    """(repo, pinned revision) of the tokenizer and chat template for this model."""
    src = TOKENIZER_SOURCE.get(model_id, model_id)
    return src, MODEL_REVISIONS[src]


def stop_ids(own, sibling):
    """End-of-sequence ids for generate: the model's own, then its tokenizer source's (A2).
    A base checkpoint's generation config stops only at <|end_of_text|>, but the sibling's
    chat template ends each turn with another token (Falcon-H1 Instruct: 11 and 228). Without
    the sibling's ids the model runs to max_new_tokens every step (deviations.md, 2026-11-24)."""
    ids = []
    for x in (own, sibling):
        for i in ([x] if isinstance(x, int) else (x or [])):
            if i not in ids:
                ids.append(i)
    return ids


def pad_id_for(tok, n_embeddings):
    """The pad token id, or the end-of-sequence id if there is no pad token or it lies outside
    the model's embedding table (a base model with its sibling's tokenizer). Padding is masked
    from attention and loss, so the choice does not change any gradient."""
    pid = tok.pad_token_id
    return pid if pid is not None and pid < n_embeddings else tok.eos_token_id


def is_full_model(path):
    """True if path holds a full fine-tuned model (A4) rather than a LoRA adapter."""
    from pathlib import Path
    return path is not None and (Path(path) / "config.json").exists()


CLAIM_SCHEMA = {"type": "object", "properties": {
    "slot": {"type": "string", "enum": None},   # filled with SLOTS below
    "value": {"anyOf": [{"type": "number"}, {"type": "string"},
                        {"type": "object", "properties": {"number": {"type": "number"},
                                                          "unit": {"type": "string",
                                                                   "enum": ["days", "months", "years"]}},
                         "required": ["number", "unit"], "additionalProperties": False}]}},
    "required": ["slot", "value"], "additionalProperties": False}


def _strip(schema):
    """The schema without description keys (they do not constrain anything)."""
    if isinstance(schema, dict):
        return {k: _strip(v) for k, v in schema.items() if k != "description"}
    if isinstance(schema, list):
        return [_strip(v) for v in schema]
    return schema


def call_schema():
    """A5: JSON schema of one tool call, built from TOOL_SPECS: a tool name and that tool's
    argument keys and types; claims get slot names and value types (CLAIM_SCHEMA). Section IDs
    are any string: the schema cannot know which IDs exist."""
    out = []
    for t in TOOL_SPECS:
        params = _strip(t["function"]["parameters"])
        params["additionalProperties"] = False
        if t["function"]["name"] == "answer_with_citations":
            claim = {**CLAIM_SCHEMA, "properties": {**CLAIM_SCHEMA["properties"],
                                                    "slot": {"type": "string", "enum": list(SLOTS)}}}
            params["properties"]["claims"] = {"type": "array", "items": claim, "minItems": 1, "maxItems": 4}
        out.append({"type": "object",
                    "properties": {"name": {"type": "string", "enum": [t["function"]["name"]]}, "arguments": params},
                    "required": ["name", "arguments"], "additionalProperties": False})
    return {"anyOf": out}

# LoRA target layers, the same list for every size. Names absent from a family are
# skipped: in_proj exists only in Falcon-H1 (Mamba). out_proj and conv1d are left
# out because PEFT refuses them on Mamba models.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj", "in_proj"]


def lora_targets(model):
    """PEFT target_modules for this model: LORA_TARGETS, but in a model with an image
    encoder (Gemma 3 4B) only the language layers, so the unused image encoder is not
    trained (extension pre-registration, 2026-11-13). Unchanged for text-only models."""
    names = [n for n, _ in model.named_modules()]
    if not any("vision_tower" in n for n in names):
        return LORA_TARGETS
    return r".*language_model.*\.(" + "|".join(LORA_TARGETS) + r")$"


SLOTS = [d["properties"]["slot"]["const"]
         for d in (SCHEMAS["answer"]["$defs"][r["$ref"].split("/")[-1]]
                   for r in SCHEMAS["answer"]["$defs"]["claim"]["oneOf"])]

SYSTEM_PROMPT = """You answer questions about US federal statutes (Titles 15, 18 and 29 of the United States Code) by using tools.
Call exactly one tool per turn. Reply with only the tool call, as JSON: {"name": "<tool>", "arguments": {...}}.
Search first, then read the sections you need. Answer only from section text you have read, and cite every section you used.
If the sections do not answer the question, call abstain.
Section IDs look like "15 USC 1681c-1"."""


# prereg-t42-v1: the Title 42 runs name the four-title corpus; nothing else changes.
CORPUS_TITLES = {"v0": "Titles 15, 18 and 29", "t42": "Titles 15, 18, 29 and 42"}


def system_prompt(corpus="v0"):
    """The system prompt for a corpus; "v0" is SYSTEM_PROMPT itself."""
    return SYSTEM_PROMPT.replace(CORPUS_TITLES["v0"], CORPUS_TITLES[corpus])

def _fn(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SPECS = [
    _fn("search", "Search the statutes. Returns the 5 best sections with a short snippet.",
        {"query": {"type": "string", "description": "What to look for, in words."}}, ["query"]),
    _fn("read_section", "Read the text of one section. Long sections have several pages.",
        {"section_id": {"type": "string", "description": 'e.g. "18 USC 1001"'},
         "page": {"type": "integer", "description": "Page number, starting at 1. Default 1."}},
        ["section_id"]),
    _fn("answer_with_citations", "Give the final answer as typed claims, with the sections cited.",
        {"claims": {"type": "array", "description": (
            "1 to 4 claims, each {\"slot\": <slot>, \"value\": <value>}. Slots: " + ", ".join(SLOTS) + ". "
            "One claim per slot: the value that answers the question. "
            "Numbers are JSON numbers, not text. deadline value: {\"number\": 30, \"unit\": \"days\"} "
            "(unit: days, months or years). max_prison_years may be \"life\". "
            "applies: \"yes\", \"no\" or \"conditional\". condition and defined_term: short text from the section."),
            "items": {"type": "object"}},
         "citations": {"type": "array", "items": {"type": "string"},
                       "description": "IDs of the sections the answer comes from (1 to 5)."}},
        ["claims", "citations"]),
    _fn("abstain", "Stop without answering, when the sections do not answer the question.",
        {"reason": {"type": "string", "enum": ["not_in_corpus", "detail_absent", "section_inactive"]}},
        ["reason"]),
]

THINK = re.compile(r"<think>.*?</think>", re.S)


def history_text(raw, n_new, max_new_tokens):
    """What goes back into the prompt for one model output (decisions.md, open settings).
    An output that hit the token limit with no parsable call becomes a fixed marker, so
    cut-off text is never fed back. Any other output stays as it was. The step log
    always keeps the raw output."""
    if n_new >= max_new_tokens and parse_output(raw) is None:
        return f"[output cut off at {max_new_tokens} tokens]"
    return raw


def parse_output(raw):
    """Raw model text -> {"name", "arguments"}, or None if there is no valid tool call.

    One rule for every model. Remove closed <think> blocks; an unclosed one means no
    call. Decode the first JSON value in what remains. It must be an object with
    "name" and "arguments" (or Llama-3 "parameters") at the top level. No search
    inside broken or nested JSON, and a list of calls is not one call. Arguments
    may be a JSON string. Text before the object, such as a <tool_call> tag, is ignored.
    """
    text = THINK.sub("", raw)
    if "<think>" in text:
        return None
    start = re.search(r"[{\[]", text)
    if start is None:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, start.start())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    if "arguments" in obj:
        args = obj["arguments"]
    elif "parameters" in obj:
        args = obj["parameters"]
    else:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return {"name": obj["name"], "arguments": args}


def tool_message_mode(tok):
    """'str' if the chat template shows a JSON string tool result verbatim, else 'dict';
    'user' if the template has no tool role at all.

    Some templates (Llama-3.1 style) JSON-encode any iterable content, and a
    Jinja string is iterable, so a JSON string comes out escaped twice. Passing
    the result as a dict makes those templates encode it once.
    Some templates (Gemma 3) allow only alternating user and assistant turns and raise on
    a tool message; there the tool result goes in a user turn as its JSON string, as in
    Google's Gemma 3 function-calling guide (extension pre-registration, 2026-11-13).
    """
    from jinja2.exceptions import TemplateError
    probe = {"tool": "probe", "ok": True}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}, {"role": "tool", "content": json.dumps(probe)}]
    try:
        text = tok.apply_chat_template(msgs, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False)
    except TemplateError:
        return "user"
    return "str" if json.dumps(probe) in text else "dict"


def tool_message(result, mode):
    """The history message for one tool result, in this template's mode."""
    if mode == "user":
        return {"role": "user", "content": json.dumps(result, ensure_ascii=False)}
    return {"role": "tool", "content": json.dumps(result, ensure_ascii=False) if mode == "str" else result}


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ScriptedPolicy:
    """Replays a fixed list of calls. For tests and the T06 demo."""

    def __init__(self, plan):
        self.plan = plan

    def start(self, item):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": item["question"]}]
        self.i = 0

    def act(self):
        prompt = json.dumps(self.messages, ensure_ascii=False)
        raw = json.dumps(self.plan[self.i]) if self.i < len(self.plan) else "(plan finished)"
        self.i += 1
        self.messages.append({"role": "assistant", "content": raw})
        return {"raw_output": raw, "prompt_sha256": sha256(prompt),
                "tokens": {"prompt": 0, "completion": 0}, "latency_ms": 0.0}

    def observe(self, result):
        self.messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})


def flat_tool(spec):
    """Chat-template tool definition -> Responses API tool (same content, no strict mode)."""
    f = spec["function"]
    return {"type": "function", "name": f["name"], "description": f["description"],
            "parameters": f["parameters"]}


def plain(item):
    return item.model_dump() if hasattr(item, "model_dump") else item


class OpenAIPolicy:
    """Frontier baseline through the Responses API with native function calling.

    Same system prompt and tool definitions as the small models, tool_choice auto.
    Reasoning items go back with each tool result, as the API requires.
    """

    def __init__(self, model_id, effort=FRONTIER_EFFORT, client=None, prompt=SYSTEM_PROMPT):
        self.system_prompt = prompt
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.client, self.model_id, self.effort = client, model_id, effort
        self.tools = [flat_tool(t) for t in TOOL_SPECS]

    def start(self, item):
        self.input = [{"role": "user", "content": item["question"]}]
        self.call_id = None

    def act(self):
        prompt = json.dumps([plain(i) for i in self.input], ensure_ascii=False, sort_keys=True, default=str)
        t = time.perf_counter()
        r = self.client.responses.create(
            model=self.model_id, instructions=self.system_prompt, input=self.input, tools=self.tools,
            reasoning={"effort": self.effort}, parallel_tool_calls=False, store=False,
            max_output_tokens=FRONTIER_MAX_OUTPUT)
        latency = round(1000 * (time.perf_counter() - t), 1)
        self.input += r.output
        call = next((i for i in r.output if i.type == "function_call"), None)
        self.call_id = call.call_id if call else None
        raw = json.dumps({"name": call.name, "arguments": call.arguments}) if call else r.output_text
        return {"raw_output": raw, "prompt_sha256": sha256(prompt),
                "tokens": {"prompt": r.usage.input_tokens, "completion": r.usage.output_tokens},
                "latency_ms": latency,
                "response": {"model": r.model, "id": r.id, "status": r.status,
                             "reasoning_tokens": r.usage.output_tokens_details.reasoning_tokens,
                             "cached_tokens": r.usage.input_tokens_details.cached_tokens}}

    def observe(self, result):
        text = json.dumps(result, ensure_ascii=False)
        if self.call_id:
            self.input.append({"type": "function_call_output", "call_id": self.call_id, "output": text})
        else:
            self.input.append({"role": "user", "content": text})


class HFPolicy:
    """A Hugging Face causal LM with its own chat template. Greedy decoding."""

    def __init__(self, model_id, revision, adapter_path=None, max_new_tokens=MAX_NEW_TOKENS,
                 context_budget=CONTEXT_BUDGET, prompt=SYSTEM_PROMPT, constrained=False):
        """adapter_path: a LoRA adapter, or a full fine-tuned model (A4; see is_full_model).
        constrained: decode each step under call_schema() (A5, lm-format-enforcer)."""
        self.system_prompt = prompt
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        gpu = torch.cuda.is_available()
        tok_id, tok_rev = tokenizer_source(model_id)
        self.tok = AutoTokenizer.from_pretrained(tok_id, revision=tok_rev)
        full = is_full_model(adapter_path)
        src = {"pretrained_model_name_or_path": adapter_path} if full else \
            {"pretrained_model_name_or_path": model_id, "revision": revision}
        self.model = AutoModelForCausalLM.from_pretrained(**src, device_map={"": 0} if gpu else None,
                                                          torch_dtype=torch.bfloat16 if gpu else torch.float32)
        if tok_id != model_id and not full:      # A2 base checkpoint: stop where the sibling stops
            from transformers import GenerationConfig
            sib = GenerationConfig.from_pretrained(tok_id, revision=tok_rev)
            gc = self.model.generation_config
            gc.eos_token_id = stop_ids(gc.eos_token_id, sib.eos_token_id)
        if adapter_path and not full:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.max_new_tokens, self.context_budget = max_new_tokens, context_budget
        self.tool_mode = tool_message_mode(self.tok)
        self.prefix_fn = None
        if constrained:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
            self.prefix_fn = build_transformers_prefix_allowed_tokens_fn(self.tok, JsonSchemaParser(call_schema()))

    def start(self, item):
        self.messages = [{"role": "system", "content": self.system_prompt},
                         {"role": "user", "content": item["question"]}]

    def render(self):
        return self.tok.apply_chat_template(self.messages, tools=TOOL_SPECS,
                                            add_generation_prompt=True, tokenize=False)

    def act(self):
        import torch
        prompt = self.render()
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n = enc["input_ids"].shape[1]
        if n + self.max_new_tokens > self.context_budget:
            raise ContextExceeded(f"{n} prompt tokens + {self.max_new_tokens} > {self.context_budget}")
        t = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                                      **({"prefix_allowed_tokens_fn": self.prefix_fn} if self.prefix_fn else {}))
        new = out[0, n:]
        raw = self.tok.decode(new, skip_special_tokens=False)
        if self.tok.eos_token and raw.endswith(self.tok.eos_token):
            raw = raw[: -len(self.tok.eos_token)]
        self.messages.append({"role": "assistant",
                              "content": history_text(raw, int(new.shape[0]), self.max_new_tokens)})
        return {"raw_output": raw, "prompt_sha256": sha256(prompt),
                "tokens": {"prompt": n, "completion": int(new.shape[0])},
                "latency_ms": round(1000 * (time.perf_counter() - t), 1)}

    def observe(self, result):
        self.messages.append(tool_message(result, self.tool_mode))
