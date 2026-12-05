"""Resume: a run stopped after an epoch and continued with --resume ends with the same
adapter and the same log as a run that did not stop. Tiny random Llama on CPU."""
import argparse
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_lora  # noqa: E402
from train_lora import kept_rows  # noqa: E402


class CharTok:
    """One token per character (codes below 128); assistant turns end in '$'."""
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False):
        text = "".join(f"<{m['role'][0]}>{m['content']}" + ("$" if m["role"] == "assistant" else "") for m in msgs)
        return text + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 128 for c in text]}


def tiny_load(model_id, gpu):
    torch.manual_seed(123)
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)
    return CharTok(), transformers.LlamaForCausalLM(cfg), "rev"


def example(i):
    return {"item_id": f"x{i}", "messages": [
        {"role": "system", "content": "S"}, {"role": "user", "content": f"Q{i}"},
        {"role": "assistant", "content": '{"name": "search"}'},
        {"role": "tool", "content": json.dumps({"hits": i})},
        {"role": "assistant", "content": f'{{"name": "abstain", "n": {i}}}'}]}


@pytest.fixture
def data(tmp_path):
    for name, n in (("train", 12), ("dev", 4)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(example(i)) + "\n" for i in range(n)))
    (tmp_path / "subsets.json").write_text(json.dumps({"12": [f"x{i}" for i in range(12)]}))
    return tmp_path


def args(d, out, epochs):
    return argparse.Namespace(model_id="tiny", out_dir=str(out), train=str(d / "train.jsonl"), dev=str(d / "dev.jsonl"),
                              subsets=str(d / "subsets.json"), subset_size="12", lr=5e-3, seed=0, epochs=epochs,
                              batch=4, micro=2, limit=None, resume=True)


def weights(out):
    from safetensors.torch import load_file
    return load_file(str(out / "adapter" / "adapter_model.safetensors"))


def log(out):
    rows = [json.loads(line) for line in open(out / "train_log.jsonl")]
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_resumed_run_equals_uninterrupted_run(data, monkeypatch):
    monkeypatch.setattr(train_lora, "should_stop", lambda losses: False)   # run every epoch
    whole, parts = data / "whole", data / "parts"
    train_lora.train(args(data, whole, 3), load=tiny_load)
    train_lora.train(args(data, parts, 1), load=tiny_load)               # "stops" after epoch 1
    assert [r["epoch"] for r in log(parts)] == [1]
    train_lora.train(args(data, parts, 3), load=tiny_load)               # continues: epochs 2 and 3
    assert log(parts) == log(whole)
    a, b = weights(whole), weights(parts)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_rerun_after_early_stop_trains_nothing(data):
    out = data / "o"
    train_lora.train(args(data, out, 5), load=tiny_load)
    before = (out / "train_log.jsonl").read_text()
    train_lora.train(args(data, out, 5), load=tiny_load)
    assert (out / "train_log.jsonl").read_text() == before


def test_kept_rows_drops_epochs_after_the_resume_point(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text("".join(json.dumps({"epoch": e}) + "\n" for e in (1, 2, 3)))
    assert [r["epoch"] for r in kept_rows(p, 2)] == [1, 2]
    assert kept_rows(tmp_path / "none.jsonl", 2) == []


def test_gradient_checkpointing_gives_the_same_adapter(data, monkeypatch):
    monkeypatch.setattr(train_lora, "should_stop", lambda losses: False)
    plain, ckpt = data / "plain", data / "ckpt"
    train_lora.train(args(data, plain, 2), load=tiny_load)
    a = args(data, ckpt, 2)
    a.grad_ckpt = True
    train_lora.train(a, load=tiny_load)
    x, y = weights(plain), weights(ckpt)
    assert x.keys() == y.keys() and all(torch.allclose(x[k], y[k], atol=1e-6) for k in x)
    assert [r["dev_loss"] for r in log(plain)] == pytest.approx([r["dev_loss"] for r in log(ckpt)], abs=1e-6)
