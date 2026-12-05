import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_arxiv as P  # noqa: E402


def test_comment_only_lines_are_removed():
    assert P.strip_comments("a\n% note\nb\n") == "a\nb\n"
    assert P.strip_comments("  % indented note\n") == "\n"


def test_code_before_comment_keeps_the_percent():
    assert P.strip_comments("\\label{x}% end of main\n") == "\\label{x}%\n"


def test_escaped_percent_is_text():
    assert P.strip_comments("56\\,\\% of items % note\n") == "56\\,\\% of items %\n"


def test_blank_lines_survive():
    assert P.strip_comments("a\n\nb\n") == "a\n\nb\n"


def test_left_check_ignores_kept_line_end_percent():
    assert P.LEFT.search("\\label{x}%\nnext") is None
    assert P.LEFT.search("text % note") is not None
