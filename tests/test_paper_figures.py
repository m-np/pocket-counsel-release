import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_figures as F  # noqa: E402


def _summaries():
    types = {t: 0.5 for t in ["T1", "T2", "T3", "T4", "T5"]}
    ext, t42 = {"models": {}}, {"models": {}, "post_hoc_paging": {"t42": {}, "t42_counts": {
        "T2": {"page 1": 3, "later page": 2}, "T3": {"page 1": 1, "later page": 1}}}, "ceiling": {"score": 0.98}}
    for fam in F.FAMILIES:
        for i, p in enumerate([2e8, 1e9]):
            mid = f"{fam}-{i}"
            ext["models"][mid] = {"family": fam, "params": p, "point": dict(types, score=0.6 + 0.1 * i),
                                  "ci95": {"score": [0.5, 0.8]}}
            t42["models"][mid] = {"family": fam, "params": p, "main": {"score": 0.7}, "t42": {"score": 0.5},
                                  "t42_ci95": {"score": [0.4, 0.6]}}
            t42["post_hoc_paging"]["t42"][mid] = {"T2": {"page 1": {"success": 0.9}, "later page": {"success": 0.4}},
                                                  "T3": {"page 1": {"success": 0.8}}}
    return ext, t42


def test_figures_render(tmp_path):
    import json
    ext, t42 = _summaries()
    (tmp_path / "e.json").write_text(json.dumps(ext))
    (tmp_path / "t.json").write_text(json.dumps(t42))
    assert F.main(["x", str(tmp_path / "e.json"), str(tmp_path / "t.json"), str(tmp_path / "out")]) == 0
    for name in ("scaling", "types", "transfer", "paging"):
        assert (tmp_path / "out" / f"{name}.pdf").stat().st_size > 1000


def test_family_order_and_markers_fixed():
    assert F.FAMILIES == ["Falcon-H1", "Gemma 3", "MobileLLM-R1", "Qwen2.5", "SmolLM2"]
    assert len(set(F.MARKER.values())) == 5 and len(set(F.COLOR.values())) == 5
