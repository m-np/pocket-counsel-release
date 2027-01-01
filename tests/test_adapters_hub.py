import fnmatch
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adapters_hub import REPO_ID, fetch_patterns, main, push_patterns  # noqa: E402

FILES = ["lr-A-2e-4-s0/adapter/adapter_model.safetensors", "lr-A-2e-4-s0/adapter/adapter_config.json",
         "lr-A-2e-4-s0/train_log.jsonl", "lr-B-1e-4-s0/adapter/adapter_model.safetensors",
         "lr-A-2e-4-s0/checkpoint-tmp/optimizer.pt", "notes.txt"]


def picked(patterns):
    return [f for f in FILES if any(fnmatch.fnmatch(f, p) for p in patterns)]


def test_push_takes_adapters_and_logs_only():
    assert picked(push_patterns()) == FILES[:4]


def test_fetch_takes_only_named_runs():
    assert picked(fetch_patterns(["lr-A-2e-4-s0"])) == FILES[:3]


def test_fetch_needs_a_name():
    with pytest.raises(ValueError):
        fetch_patterns([])


def test_repo_is_the_adapter_repo_and_bad_usage_prints_help(capsys):
    assert REPO_ID == "Rzoro/pocket-counsel-adapters"
    assert main(["x", "fetch", "rev"]) == 2
    assert "Usage" in capsys.readouterr().out


def test_push_patterns_reach_versioned_folders():
    nested = ["v1/lr-A-2e-4-s0/adapter/adapter_model.safetensors", "v1/lr-A-2e-4-s0/train_log.jsonl",
              "v1/lr-A-2e-4-s0/checkpoint-tmp/optimizer.pt"]
    assert [f for f in nested if any(fnmatch.fnmatch(f, p) for p in push_patterns())] == nested[:2]
    assert all(any(fnmatch.fnmatch(f, p) for p in fetch_patterns(["v1/lr-A-2e-4-s0"])) for f in nested[:2])


def test_system_prompt_v0_is_the_registered_prompt_and_t42_changes_only_the_titles():
    from adapters import SYSTEM_PROMPT, system_prompt
    assert system_prompt() == SYSTEM_PROMPT
    t42 = system_prompt("t42")
    assert "Titles 15, 18, 29 and 42 of the United States Code" in t42
    assert t42.replace("Titles 15, 18, 29 and 42", "Titles 15, 18 and 29") == SYSTEM_PROMPT


def test_public_repo_names_match_the_release_builder():
    from adapters_hub import public_repo
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_model_repos
    for mid in build_model_repos.load_runs():
        assert public_repo(mid) == build_model_repos.repo_name(mid)


def test_check_fetched_needs_weights(tmp_path):
    import pytest
    import adapters_hub as H
    (tmp_path / "m3" / "a" / "adapter").mkdir(parents=True)
    with pytest.raises(SystemExit):
        H.check_fetched(tmp_path, ["m3/a"])
    (tmp_path / "m3" / "a" / "adapter" / "adapter_model.safetensors").write_text("x")
    H.check_fetched(tmp_path, ["m3/a"])
