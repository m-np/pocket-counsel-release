import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_appendix as A  # noqa: E402


def test_tt_escapes_latex_specials():
    assert A.tt('{"a_b": $5 & 10% #1 ~x^y}') == '\\{"a\\_b": \\$5 \\& 10\\% \\#1 \\textasciitilde{}x\\textasciicircum{}y\\}'


def test_prompt_tex_lists_tools_and_optional_args():
    spec = [{"function": {"name": "read_section", "description": "Read it.",
                          "parameters": {"properties": {"section_id": {"type": "string", "description": "an ID"},
                                                        "page": {"type": "integer"}},
                                         "required": ["section_id"]}}},
            {"function": {"name": "abstain", "description": "Stop.",
                          "parameters": {"properties": {"reason": {"type": "string", "enum": ["a", "b"]}},
                                         "required": ["reason"]}}}]
    out = A.prompt_tex("Line one.\nLine {two}.", spec)
    assert "Line one.\\\\" in out and "Line \\{two\\}.\\\\" in out
    assert "\\item[\\texttt{read\\_section}] Read it." in out
    assert "\\texttt{page} (integer, optional)" in out
    assert "\\texttt{reason} (string, one of a, b)" in out


def test_slots_tex_one_row_per_claim_kind():
    schema = {"$defs": {"claim": {"oneOf": [{"$ref": "#/$defs/x"}]},
                        "x": {"description": "A thing.", "properties": {"slot": {"const": "max_fine_usd"}}}}}
    assert "\\texttt{max\\_fine\\_usd} & A thing. \\\\" in A.slots_tex(schema)


def test_templates_tex_counts_and_first_training_example():
    t = {"templates": [{"held_out": True, "text": "held {s}?"}, {"held_out": False, "train_only": True, "text": "train {s}?"},
                       {"held_out": False, "text": "both {s}?"}]}
    assert "T9 & 3 & 1 & 1 & train \\{s\\}? \\\\" in A.templates_tex([("T9", t)])


def _row(seed, lr=2e-4, rev="abcdef123"):
    return {"model_id": "org/F-1B-Instruct", "seed": seed, "lr": lr, "revision": rev, "micro": 2, "best_epoch": seed + 1,
            "peak_gb": 10.4 + seed, "gpu_hours": {"train": 1.0 + seed}}


def test_hparams_tex_row_and_consistency_check():
    out = A.hparams_tex([_row(1), _row(0), _row(2)], {"org/F-1B-Instruct": 1e9}, {"org/F-1B-Instruct": "F"})
    assert "F-1B & 1.0B & \\texttt{abcdef1} & 2e-4 & 2 & 1, 2, 3 & 12 & 2.00 \\\\" in out
    with pytest.raises(ValueError):
        A.hparams_tex([_row(0), _row(1, lr=1e-4)], {"org/F-1B-Instruct": 1e9}, {"org/F-1B-Instruct": "F"})
