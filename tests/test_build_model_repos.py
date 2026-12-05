import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_model_repos as b  # noqa: E402

MID = "tiiuae/Falcon-H1-0.5B-Instruct"
REV = b.MODEL_REVISIONS[MID]


def test_repo_names_follow_the_approved_pattern():
    assert b.repo_name(MID) == "Rzoro/pocket-counsel-falcon-h1-0.5b-instruct-lora"
    assert b.repo_name("google/gemma-3-270m-it") == "Rzoro/pocket-counsel-gemma-3-270m-it-lora"


def test_licenses_and_gating():
    gated = {m for m in b.load_runs() if b.license_for(m)["gated"]}
    assert gated == {"facebook/MobileLLM-R1-140M", "facebook/MobileLLM-R1-360M",
                     "facebook/MobileLLM-R1-950M", "Qwen/Qwen2.5-3B-Instruct"}
    assert b.license_for("Qwen/Qwen2.5-7B-Instruct")["license"] == "apache-2.0"
    assert b.license_for("google/gemma-3-1b-it")["license"] == "gemma"
    with pytest.raises(KeyError):
        b.license_for("meta-llama/Llama-3.2-1B")


def test_committed_runs_cover_17_models_three_seeds():
    runs = b.load_runs()
    summary = json.loads((b.ROOT / "results" / "ext" / "summary.json").read_text())["models"]
    b.check_runs(runs, summary)
    assert len(runs) == 17 and len({b.repo_name(m) for m in runs}) == 17


def fake_src(tmp_path, mid=MID):
    runs = {mid: {}}
    for s in b.SEEDS:
        job = f"{mid.split('/')[1]}-s{s}"
        a = tmp_path / "src" / "m3" / job / "adapter"
        a.mkdir(parents=True)
        (a / "adapter_config.json").write_text(json.dumps(
            {"base_model_name_or_path": mid, "r": 16, "lora_alpha": 32}))
        (a / "adapter_model.safetensors").write_bytes(b"w" * (s + 1))
        (a / "README.md").write_text("peft boilerplate")
        runs[mid][s] = {"job": job, "model_id": mid, "seed": s, "lr": 2e-4, "best_epoch": 1,
                        "revision": b.MODEL_REVISIONS[mid], "adapter_revision": "abc"}
    point = {"score": 0.777, "T1": 0.87, "T2": 0.85, "T3": 0.99, "T4": 0.41, "T5": 0.86,
             "citation support": 0.99}
    summary = {mid: {"point": point, "ci95": {"score": [0.727, 0.824]}}}
    return tmp_path / "src", runs, summary


def test_build_writes_seeds_card_and_license(tmp_path):
    src, runs, summary = fake_src(tmp_path)
    made = b.build(src, tmp_path / "lic", tmp_path / "out", runs, summary)
    repo = tmp_path / "out" / "pocket-counsel-falcon-h1-0.5b-instruct-lora"
    assert made == [("Rzoro/pocket-counsel-falcon-h1-0.5b-instruct-lora", False)]
    for s in b.SEEDS:
        assert sorted(p.name for p in (repo / f"s{s}").iterdir()) == sorted(b.KEEP)
    card = (repo / "README.md").read_text()
    assert card.startswith("---\nbase_model: tiiuae/Falcon-H1-0.5B-Instruct\n")
    assert "0.777 [0.727, 0.824]" in card and "LoRA rank 16, alpha 32" in card
    assert "not legal advice" in card and "train_log" not in card
    assert "falconllm.tii.ae" in (repo / "LICENSE.md").read_text()
    assert "built using artificial intelligence technology from the Technology Innovation Institute" in card
    assert "Acceptable Use Policy" in card


def test_build_uses_downloaded_license_file(tmp_path):
    src, runs, summary = fake_src(tmp_path)
    (tmp_path / "lic").mkdir()
    (tmp_path / "lic" / (MID.replace("/", "__") + ".LICENSE")).write_text("LICENSE TEXT")
    b.build(src, tmp_path / "lic", tmp_path / "out", runs, summary)
    repo = tmp_path / "out" / "pocket-counsel-falcon-h1-0.5b-instruct-lora"
    assert (repo / "LICENSE").read_text() == "LICENSE TEXT" and not (repo / "LICENSE.md").exists()


def test_build_refuses_wrong_base_model(tmp_path):
    src, runs, summary = fake_src(tmp_path)
    cfg = src / "m3" / runs[MID][1]["job"] / "adapter" / "adapter_config.json"
    cfg.write_text(json.dumps({"base_model_name_or_path": "other/model"}))
    with pytest.raises(AssertionError):
        b.build(src, tmp_path / "lic", tmp_path / "out", runs, summary)


def test_gated_card_has_license_prompt():
    lines = b.front_matter("Qwen/Qwen2.5-3B-Instruct", b.license_for("Qwen/Qwen2.5-3B-Instruct"))
    text = "\n".join(lines)
    assert "extra_gated_prompt" in text and "license_name: qwen-research" in text


def test_notice_files_for_qwen_research_and_gemma(tmp_path):
    for mid, needle in [("Qwen/Qwen2.5-3B-Instruct", "Qwen RESEARCH LICENSE AGREEMENT"),
                        ("google/gemma-3-1b-it", "ai.google.dev/gemma/terms")]:
        src, runs, summary = fake_src(tmp_path / mid.split("/")[1], mid)
        b.build(src, tmp_path / "lic", tmp_path / mid.split("/")[1] / "out", runs, summary)
        repo = tmp_path / mid.split("/")[1] / "out" / b.repo_name(mid).split("/")[1]
        assert needle in (repo / "NOTICE").read_text()
        card = (repo / "README.md").read_text()
        if mid.startswith("Qwen"):
            assert "**Built with Qwen.**" in card
        else:
            assert "prohibited_use_policy" in card and "prohibited_use_policy" in (repo / "LICENSE.md").read_text()


def test_no_notice_file_for_apache_models(tmp_path):
    mid = "Qwen/Qwen2.5-7B-Instruct"
    src, runs, summary = fake_src(tmp_path, mid)
    b.build(src, tmp_path / "lic", tmp_path / "out", runs, summary)
    repo = tmp_path / "out" / b.repo_name(mid).split("/")[1]
    assert not (repo / "NOTICE").exists() and "Built with Qwen" not in (repo / "README.md").read_text()
