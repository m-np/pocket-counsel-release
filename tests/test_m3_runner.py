import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m3_runner as m3  # noqa: E402

PLAN = {"train_version": "v1", "subset": "8000", "batch": 8, "max_epochs": 5, "seeds": [0, 1, 2],
        "models": [{"id": "facebook/MobileLLM-R1-140M", "lr": 2e-4, "micro": 2},
                   {"id": "tiiuae/Falcon-H1-3B-Instruct", "lr": 1e-4, "micro": 1}]}


def write(tmp_path, plan):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    return p


def test_plan_loads_and_jobs_run_model_by_model(tmp_path):
    plan = m3.load_plan(write(tmp_path, PLAN))
    names = [j for j, _, _ in m3.jobs(plan)]
    assert names == ["MobileLLM-R1-140M-s0", "MobileLLM-R1-140M-s1", "MobileLLM-R1-140M-s2",
                     "Falcon-H1-3B-Instruct-s0", "Falcon-H1-3B-Instruct-s1", "Falcon-H1-3B-Instruct-s2"]
    assert [j for j, _, _ in m3.jobs(plan, only=["tiiuae/Falcon-H1-3B-Instruct"])][0] == "Falcon-H1-3B-Instruct-s0"


@pytest.mark.parametrize("change", [
    {"lr": None}, {"lr": 3e-4}, {"micro": 0}, {"micro": 16}])
def test_plan_rejects_unchosen_or_bad_settings(tmp_path, change):
    bad = json.loads(json.dumps(PLAN))
    bad["models"][0].update(change)
    with pytest.raises(ValueError):
        m3.load_plan(write(tmp_path, bad))


def test_plan_needs_the_preregistered_seeds(tmp_path):
    with pytest.raises(ValueError, match="seeds"):
        m3.load_plan(write(tmp_path, dict(PLAN, seeds=[0, 1])))


def test_done_jobs_reads_rows(tmp_path):
    p = tmp_path / "runs.jsonl"
    assert m3.done_jobs(p) == set()
    p.write_text(json.dumps({"job": "a-s0"}) + "\n" + json.dumps({"job": "a-s1"}) + "\n")
    assert m3.done_jobs(p) == {"a-s0", "a-s1"}


def item(i, split="test", t="T2"):
    return {"item_id": f"t-{i}", "split": split, "type": t, "question": f"q{i}"}


def manifest_for(items):
    return {"items": {it["item_id"]: {"split": it["split"], "type": it["type"], "sha256": m3.sha(m3.canon(it))}
                      for it in items}}


@pytest.fixture
def item_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(m3, "TEST_SOURCES", ["a.jsonl", "b.jsonl"])
    items = [item(1), item(2, t="T5"), item(3, split="dev"), item(4, t="T1")]
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items[:2]))
    (tmp_path / "b.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items[2:]))
    return tmp_path, items


def test_test_items_keep_frozen_t2_to_t5_only(item_dir):
    d, items = item_dir
    got = m3.test_items(d, manifest_for(items))
    assert [it["item_id"] for it in got] == ["t-1", "t-2"]


def test_test_items_reject_a_changed_item(item_dir):
    d, items = item_dir
    man = manifest_for(items)
    (d / "a.jsonl").write_text(json.dumps(dict(items[0], question="changed")) + "\n" + json.dumps(items[1]) + "\n")
    with pytest.raises(ValueError, match="frozen manifest"):
        m3.test_items(d, man)


def test_test_items_reject_a_missing_item(item_dir):
    d, items = item_dir
    man = manifest_for(items + [item(9)])
    with pytest.raises(ValueError, match="found 2 of 3"):
        m3.test_items(d, man)


def test_real_test_set_matches_manifest():
    import os
    pc = os.environ.get("PC_DATA", str(Path(__file__).resolve().parents[2] / "pocket-counsel-data"))
    if not (Path(pc) / "items" / "t2_v0.jsonl").exists():
        pytest.skip("no local data")
    items = m3.test_items(Path(pc) / "items", json.load(open(m3.MANIFEST)))
    assert len(items) == 479 and not any(it["type"] == "T1" for it in items)
    t1 = m3.test_items(Path(pc) / "items", json.load(open(m3.MANIFEST)), t1=True)
    assert len(t1) == 200 and all(it["type"] == "T1" and it["split"] == "test" for it in t1)


def test_t1_command(tmp_path):
    plan = m3.load_plan(write(tmp_path, PLAN))
    job, m, seed = m3.jobs(plan)[0]
    c = m3.t1_cmd(m, job, "/pc", "/pc/items/t1.jsonl")
    assert c[2] == "scripts/eval_t1.py" and c[4].endswith("MobileLLM-R1-140M-s0/adapter")
    assert c[c.index("--run-id") + 1] == "m3-MobileLLM-R1-140M-s0-test" and "--resume" in c and c[7] == "test"


def test_commands_use_plan_settings_and_resume(tmp_path):
    plan = m3.load_plan(write(tmp_path, PLAN))
    job, m, seed = m3.jobs(plan)[4]
    t = m3.train_cmd(plan, m, seed, job, "/pc")
    assert t[3:5] == ["tiiuae/Falcon-H1-3B-Instruct", "/pc/adapters/m3/Falcon-H1-3B-Instruct-s1"]
    assert t[t.index("--lr") + 1] == "0.0001" and t[t.index("--seed") + 1] == "1"
    assert t[t.index("--micro") + 1] == "1" and "--resume" in t and "8000" in t
    assert t[5].endswith("train_v1.jsonl") and t[7].endswith("train_subsets_v1.json")
    e = m3.eval_cmd(m, seed, job, "/pc", "/pc/items/test.jsonl")
    assert e[e.index("--run-id") + 1] == "m3-Falcon-H1-3B-Instruct-s1-test" and "--resume" in e
    assert e[4].endswith("Falcon-H1-3B-Instruct-s1/adapter") and e[9] == "test"


def test_add_hours_sums_restarts(tmp_path):
    p = tmp_path / "h.json"
    m3.add_hours(p, "train", 1.5)
    m3.add_hours(p, "train", 0.5)
    assert m3.add_hours(p, "eval", 0.25) == {"train": 2.0, "eval": 0.25, "t1": 0.0}


def test_train_summary_and_table(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps({"epoch": e, "dev_loss": d, "peak_gb": 20.0, "revision": "r"}) + "\n"
                           for e, d in [(1, 0.5), (2, 0.4), (3, 0.45)]))
    tr = m3.train_summary(log)
    assert tr == {"epochs": 3, "best_epoch": 2, "best_dev_loss": 0.4, "peak_gb": 20.0, "revision": "r"}
    scores = {"groups": {"T2": {"n": 2, "recovered": 0.5, "strict": 0.5, "step_limit": 0}}, "n": 2,
              "recovered": 0.5, "strict": 0.5, "infra_failed": 0}
    t1 = {"n": 4, "correct": 3, "accuracy": 0.75, "by_route": {}, "infra_failed": 1}
    row = m3.make_row("A-s0", PLAN["models"][0], 0, PLAN, tr, scores, t1, {"train": 1.0, "eval": 0.5, "t1": 0.1}, "rev")
    md = m3.table([row])
    assert "| A-s0 | 0 | 2e-04 | 2 | 0.50 | - |" in md and "| 0.500 | 0.750 | 1 | 1.60 |" in md


def test_only_checks_the_models_that_run(tmp_path):
    plan = json.loads(json.dumps(PLAN))
    plan["models"][1]["lr"] = None
    p = write(tmp_path, plan)
    with pytest.raises(ValueError):
        m3.load_plan(p)
    assert m3.load_plan(p, only=["facebook/MobileLLM-R1-140M"])


def test_committed_plan_is_valid_for_the_chosen_models():
    plan_path = m3.RESULTS / "plan.json"
    raw = json.load(open(plan_path))
    ready = [m["id"] for m in raw["models"] if m["lr"] is not None]
    assert ready and m3.load_plan(plan_path, only=ready)
    assert len(raw["models"]) == 6
