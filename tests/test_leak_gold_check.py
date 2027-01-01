import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import leak_gold_check as g  # noqa: E402
from leak_check import words  # noqa: E402

SEC = {"18 USC 1": "Heading. Whoever does a thing shall be fined not more than $1,000 or imprisoned not more than three years, or both."}


def _item(iid, src, req=("18 USC 1",)):
    return {"item_id": iid, "source_text": src, "gold": {"action": "answer", "required": list(req)}}


def test_span_located_with_number_words_and_money():
    w = g.window(words(SEC["18 USC 1"]), g.span_words("imprisoned not more than 3 years"))
    assert w is not None and "three" in w
    assert g.window(words(SEC["18 USC 1"]), g.span_words("fined not more than $1000")) is not None


def test_paraphrase_uses_parent_span_and_repeat_is_found():
    items = [_item("a", "imprisoned not more than 3 years"), _item("b", "para of a: the thing")]
    train = " | " + " ".join(words(SEC["18 USC 1"])) + " | "
    res = g.check(SEC, train, items)
    assert res["repeated"] == ["a", "b"] and res["unlocated"] == []


def test_unrepeated_and_unlocated():
    items = [_item("a", "imprisoned not more than 3 years"), _item("c", "harm: a death results")]
    res = g.check(SEC, " | something else | ", items)
    assert res["repeated"] == [] and res["unlocated"] == ["c"] and res["answerable"] == 2
