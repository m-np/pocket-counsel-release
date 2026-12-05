import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_lora import IGNORE, batches, encode, for_template, label_tokens, micro_parts, pad_batch, select, should_stop  # noqa: E402

MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A1"}, {"role": "tool", "content": json.dumps({"r": 1})},
        {"role": "assistant", "content": "A2"}]


class CharTok:
    """One token per character. The template wraps each turn; assistant turns end in '$'."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False):
        text = "".join(f"<{m['role'][0]}>{m['content']}" + ("$" if m["role"] == "assistant" else "") for m in msgs)
        return text + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def labelled(ids, labels):
    return "".join(chr(x) for x, y in zip(ids, labels) if y != IGNORE)


def test_labels_cover_only_assistant_turns_with_end_token():
    ids, labels = encode(CharTok(), MSGS, "str")
    assert labelled(ids, labels) == "A1$A2$"
    assert len(ids) == len(labels)


def test_rejects_too_long_example():
    with pytest.raises(ValueError, match="tokens"):
        encode(CharTok(), MSGS, "str", max_len=5)


def test_rejects_template_that_changes_earlier_turns():
    class Shifting(CharTok):
        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False):
            return ("X" * len(msgs)) + super().apply_chat_template(msgs, tools, add_generation_prompt)
    with pytest.raises(ValueError, match="prefix-stable"):
        encode(Shifting(), MSGS, "str")


def test_tool_content_becomes_dict_in_dict_mode_only():
    assert for_template(MSGS, "str")[3]["content"] == '{"r": 1}'
    assert for_template(MSGS, "dict")[3]["content"] == {"r": 1}
    assert MSGS[3]["content"] == '{"r": 1}'


def test_pad_batch_pads_right_and_ignores_padding():
    b = pad_batch([([1, 2, 3], [IGNORE, 2, 3]), ([4], [4])], 0)
    assert b["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert b["labels"] == [[IGNORE, 2, 3], [4, IGNORE, IGNORE]]


def test_batches_keep_every_row_and_seed_is_repeatable():
    rows = list(range(10))
    assert sum(batches(rows, 3), []) == rows
    a, b = batches(rows, 3, seed=1), batches(rows, 3, seed=1)
    assert a == b and sorted(sum(a, [])) == rows and a != batches(rows, 3, seed=2)


def test_should_stop_after_no_improvement():
    assert not should_stop([1.0])
    assert not should_stop([1.0, 0.9])
    assert should_stop([1.0, 1.0])
    assert should_stop([1.0, 0.9, 0.95])


def test_select_needs_every_id():
    ex = [{"item_id": "a"}, {"item_id": "b"}]
    assert select(ex, ["b"]) == [ex[1]]
    with pytest.raises(ValueError, match="subset"):
        select(ex, ["b", "c"])


def test_label_tokens_skip_first_position_and_ignored():
    assert label_tokens([[IGNORE, 5, 6], [7, IGNORE, 8]]) == 3


def test_micro_parts_weights_sum_to_one_and_follow_tokens():
    part = [([0] * 3, [IGNORE, 1, 1]), ([0] * 2, [IGNORE, 1]), ([0] * 4, [IGNORE, 1, 1, 1])]
    pieces = micro_parts(part, 1)
    assert [len(p) for p, _ in pieces] == [1, 1, 1]
    assert [w for _, w in pieces] == [2 / 6, 1 / 6, 3 / 6]
    whole = micro_parts(part, 8)
    assert len(whole) == 1 and whole[0][1] == 1.0


def test_progress_line_reports_step_mean_loss_elapsed_and_eta():
    from train_lora import progress_line
    line = progress_line(4, 25, 100, [0.2, 0.4], 600.0)
    assert line == "epoch 4 step 25/100 loss 0.3000 elapsed 10.0 min eta 30.0 min"


def test_ablation_args_check_lr_set(monkeypatch):
    import train_lora
    seen = {}
    monkeypatch.setattr(train_lora, "train", lambda a: seen.setdefault("args", a) and 0)
    base = ["train_lora.py", "m", "o", "t", "d", "s", "2000", "--seed", "0"]
    train_lora.main(base + ["--lr", "2e-4", "--rank", "4"])
    assert seen["args"].rank == 4 and not seen["args"].full
    seen.clear()
    train_lora.main(base + ["--lr", "2e-5", "--full"])
    assert seen["args"].full
    for bad in (["--lr", "2e-5"], ["--lr", "2e-4", "--full"], ["--lr", "1e-5", "--full", "--rank", "4"]):
        with pytest.raises(SystemExit):
            train_lora.main(base + bad)
