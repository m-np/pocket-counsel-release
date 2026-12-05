"""Tool-result modes (adapters.tool_message_mode) and LoRA targets for the extension models."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adapters import LORA_TARGETS, lora_targets, tool_message, tool_message_mode  # noqa: E402
from train_lora import for_template  # noqa: E402


class AlternatingTok:
    """A Gemma-3-like template: only user and assistant turns, raises on a tool role."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False):
        from jinja2.exceptions import TemplateError
        if any(m["role"] == "tool" for m in msgs):
            raise TemplateError("Conversation roles must alternate user/assistant/user/assistant/...")
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs)


class VerbatimTok:
    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs)


def test_template_without_tool_role_uses_user_turns():
    assert tool_message_mode(AlternatingTok()) == "user"
    assert tool_message_mode(VerbatimTok()) == "str"
    r = {"tool": "search", "hits": []}
    assert tool_message(r, "user") == {"role": "user", "content": json.dumps(r)}
    assert tool_message(r, "str") == {"role": "tool", "content": json.dumps(r)}
    assert tool_message(r, "dict") == {"role": "tool", "content": r}


def test_for_template_user_mode_keeps_the_json_string():
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
            {"role": "tool", "content": '{"hits": 1}'}]
    assert for_template(msgs, "user")[2] == {"role": "user", "content": '{"hits": 1}'}
    assert for_template(msgs, "dict")[2] == {"role": "tool", "content": {"hits": 1}}


def test_lora_targets_skip_the_image_encoder():
    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(2, 2)

    class Multi(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = Block()
            self.language_model = Block()

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = Block()

    import re
    pat = lora_targets(Multi())
    assert re.fullmatch(pat, "model.language_model.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pat, "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj")
    assert lora_targets(Text()) == LORA_TARGETS
