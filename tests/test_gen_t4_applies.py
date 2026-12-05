import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_items import T4_APPLIES_PATH, gen_t4_applies, prison_phrase, scope_group  # noqa: E402
from schemas import validator  # noqa: E402

TEMPLATES = json.loads(T4_APPLIES_PATH.read_text())["templates"]
HARM = "imprisoned not more than one year, or both; and if bodily injury results from the acts, " \
       "imprisoned not more than ten years, or both; and if death results from the acts, " \
       "imprisoned for any term of years or for life."
UNITS = {"u": {"heading": "CIVIL RIGHTS"}}


def gen(text, split="train", heading="Deprivation of rights under color of law", templates=TEMPLATES):
    secs = [{"section_id": "18 USC 242", "unit_id": "u", "heading": heading, "text": text}]
    return gen_t4_applies(secs, UNITS, [], templates, {"u": split})


def answers(items, base):
    return sorted((it["source_text"], it["gold"]["claims"][0]["value"]) for it in items if it["item_id"] in base)


def test_each_case_gives_a_yes_and_a_no():
    items, base = gen(HARM)
    got = [it for it in items if it["item_id"] in base]
    assert len(got) == 6
    assert sorted(it["gold"]["claims"][0]["value"] for it in got) == ["no"] * 3 + ["yes"] * 3


def test_yes_uses_the_case_value_and_no_uses_another_section_value():
    items, base = gen(HARM)
    by_q = {it["question"]: it["gold"]["claims"][0]["value"] for it in items if it["item_id"] in base}
    yes = [q for q, a in by_q.items() if a == "yes"]
    assert any("death results" in q and "life imprisonment" in q for q in yes)
    assert any("bodily injury results" in q and "10 years" in q for q in yes)
    assert any("no one is injured" in q and "1 year" in q for q in yes)
    for q, a in by_q.items():
        if a == "no" and "death results" in q:
            assert "life imprisonment" not in q


def test_every_wording_is_made_and_one_is_base_per_question():
    items, base = gen(HARM)
    assert len(items) == 2 * len(base)
    assert len({it["item_id"] for it in items}) == len(items)


def test_items_are_valid_train_only_and_cite_the_section():
    items, _ = gen(HARM)
    assert all(validator("item").is_valid(it) for it in items)
    assert all(it["split"] == "train" and not it["held_out_template"] for it in items)
    assert all(it["gold"]["required"] == ["18 USC 242"] for it in items)


def test_source_text_is_in_the_section_text():
    from scoring import normalize
    items, _ = gen(HARM)
    assert all(it["source_text"] and it["source_text"] in normalize(HARM) for it in items)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_no_items_outside_train(split):
    assert gen(HARM, split) == ([], set())


def test_rejects_a_template_that_is_not_train_only():
    bad = [dict(TEMPLATES[0], train_only=False)] + TEMPLATES[1:]
    with pytest.raises(ValueError, match="train-only"):
        gen(HARM, templates=bad)


def test_scope_exclusion_gives_a_no_item():
    text = "Whoever transports strikebreakers shall be imprisoned not more than 2 years. " \
           "This section shall not apply to common carriers."
    items, base = gen(text, heading="Transportation of strikebreakers")
    got = [it for it in items if it["item_id"] in base]
    assert len(got) == 1 and got[0]["gold"]["claims"][0]["value"] == "no"
    assert "common carriers" in got[0]["question"]


def test_scope_with_a_condition_after_it_is_skipped():
    text = "This section shall not apply to common carriers unless they act knowingly."
    assert gen(text, heading="Transportation of strikebreakers")[0] == []


@pytest.mark.parametrize("raw,want", [
    ("common carriers", "common carriers"),
    ("any common carrier", "a common carrier"),
    ("any officer", "an officer"),
    ("any person engaged in", None),
    ("conduct described in subsection (a)", None),
    ("a, b, and c", None),
    ("acts by persons under 18", None),
])
def test_scope_group(raw, want):
    assert scope_group(raw) == want


def test_prison_phrase():
    assert prison_phrase("life") == "life imprisonment"
    assert prison_phrase(1) == "1 year"
    assert prison_phrase(10) == "10 years"
