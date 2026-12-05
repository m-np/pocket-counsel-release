import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_lora import MAX_RETRIES, is_infra_failure, run_with_retries, select_items  # noqa: E402
from scoring import success_recovered, success_strict  # noqa: E402

ITEM = {"item_id": "a"}
RUN = {"run_id": "r"}
OOM = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")


class Log:
    def __init__(self):
        self.steps, self.items = [], []

    def step(self, r):
        self.steps.append(r)

    def item(self, r):
        self.items.append(r)


def runner(fails, error=OOM):
    state = {"calls": 0}

    def run_one(item, buf):
        state["calls"] += 1
        buf.step({"attempt": state["calls"]})
        if state["calls"] <= fails:
            raise error
        record = {"item_id": item["item_id"], "status": "answered"}
        buf.item(record)
        return record
    return run_one, state


def test_clean_item_is_written_once():
    log = Log()
    run_one, state = runner(0)
    assert run_with_retries(run_one, ITEM, log, RUN)["status"] == "answered"
    assert state["calls"] == 1 and log.steps == [{"attempt": 1}] and len(log.items) == 1


def test_retry_keeps_only_the_steps_of_the_good_attempt():
    log = Log()
    run_one, state = runner(2)
    resets = []
    run_with_retries(run_one, ITEM, log, RUN, on_retry=lambda: resets.append(1))
    assert log.steps == [{"attempt": 3}] and len(resets) == 2


def test_item_fails_after_three_retries_and_is_still_logged():
    log = Log()
    run_one, state = runner(MAX_RETRIES + 1)
    record = run_with_retries(run_one, ITEM, log, RUN)
    assert state["calls"] == MAX_RETRIES + 1 and record["status"] == "infra_failed"
    assert log.steps == [] and log.items == [record]


def test_last_allowed_retry_can_succeed():
    log = Log()
    run_one, _ = runner(MAX_RETRIES)
    assert run_with_retries(run_one, ITEM, log, RUN)["status"] == "answered"


def test_code_bug_is_not_treated_as_infrastructure():
    log = Log()
    run_one, state = runner(1, ValueError("bug"))
    with pytest.raises(ValueError):
        run_with_retries(run_one, ITEM, log, RUN)
    assert state["calls"] == 1 and log.items == []


def test_is_infra_failure():
    assert is_infra_failure(OOM)
    assert not is_infra_failure(RuntimeError("shape mismatch"))
    assert not is_infra_failure(ValueError("out of memory"))


def test_select_items_keeps_split_and_agent_types():
    items = [{"split": "dev", "type": "T1"}, {"split": "dev", "type": "T2"}, {"split": "test", "type": "T3"},
             {"split": "train", "type": "T5"}, {"split": "dev", "type": "T5"}]
    assert select_items(items, "dev") == [items[1], items[4]]


@pytest.mark.parametrize("gold", [
    {"action": "answer", "claims": [{"slot": "max_prison_years", "value": 5}], "required": ["18 USC 1"], "optional": []},
    {"action": "abstain"},
])
def test_an_item_with_no_steps_scores_as_failed(gold):
    assert not success_recovered([], gold, {})
    assert not success_strict([], gold, {})


def test_resume_logs_keeps_finished_items_and_drops_cut_steps(tmp_path):
    from eval_lora import resume_logs
    steps, items = tmp_path / "r.steps.jsonl", tmp_path / "r.items.jsonl"
    steps.write_text("".join(json.dumps({"item_id": i, "step": n}) + "\n" for i, n in [("a", 1), ("a", 2), ("b", 1)]))
    items.write_text(json.dumps({"item_id": "a", "status": "answered"}) + "\n")
    assert resume_logs(steps, items) == {"a"}
    assert [json.loads(line)["item_id"] for line in steps.read_text().splitlines()] == ["a", "a"]
    assert resume_logs(tmp_path / "x.steps.jsonl", tmp_path / "x.items.jsonl") == set()


def test_split_flags():
    from eval_lora import split_flags
    assert split_flags(["p", "a", "--run-id", "R", "b", "--resume"]) == (["p", "a", "b"], "R", True)
    assert split_flags(["p", "a"]) == (["p", "a"], None, False)
    with pytest.raises(SystemExit):
        split_flags(["p", "--resume"])


def test_resumed_logger_has_the_same_fields_and_appends(tmp_path):
    from eval_lora import open_logger
    fresh = open_logger(tmp_path / "f", "r", False)
    again = open_logger(tmp_path / "f", "r", True)
    assert vars(fresh).keys() == vars(again).keys()
    again.item({"item_id": "a"})
    again.item({"item_id": "b"})
    assert len((tmp_path / "f" / "r.items.jsonl").read_text().splitlines()) == 2


def test_corpus_flag_strips_the_flag_and_defaults_to_v0():
    from eval_lora import corpus_flag
    assert corpus_flag(["a", "b"]) == (["a", "b"], "v0")
    assert corpus_flag(["a", "--corpus", "t42", "b"]) == (["a", "b"], "t42")


def test_run_fields_are_step_log_fields():
    # A --corpus t42 run once crashed: a "corpus" run field broke the step_log schema.
    from eval_lora import run_fields
    from schemas import validator
    run = run_fields("org/M", "rev", "/pc/adapters/m3/M-s0/adapter", "0", "t42-M-s0-test")
    errors = [e.message for e in validator("step_log").iter_errors(run)]
    assert errors and not [m for m in errors if "Additional properties" in m]
    assert [m for m in validator("step_log").iter_errors(dict(run, corpus="t42")) if "Additional" in m.message]
    assert run == {"run_id": "t42-M-s0-test", "model_id": "org/M", "model_revision": "rev",
                   "adapter_id": "M-s0", "seed": 0}
    assert run_fields("org/M", "rev", None, 1, "x")["adapter_id"] is None


def test_abl_flags_default_to_registered_values():
    from agent import PAGE_CHARS, STEP_LIMIT
    from eval_lora import ABL_DEFAULTS, abl_flags, gold_sections
    assert ABL_DEFAULTS["step_limit"] == STEP_LIMIT and ABL_DEFAULTS["page_chars"] == PAGE_CHARS
    argv, s = abl_flags(["x", "a", "--run-id", "r"])
    assert argv == ["x", "a", "--run-id", "r"] and s == ABL_DEFAULTS
    argv, s = abl_flags(["x", "--search", "gold", "a", "--step-limit", "12", "--page-chars", "16000", "--constrained"])
    assert argv == ["x", "a"]
    assert s == {"search": "gold", "step_limit": 12, "page_chars": 16000, "constrained": True}
    with pytest.raises(SystemExit):
        abl_flags(["--search", "dense"])
    assert gold_sections({"gold": {"required": ["18 USC 1"]}}) == ["18 USC 1"]
    assert gold_sections({"gold": {"action": "abstain"}}) == []
