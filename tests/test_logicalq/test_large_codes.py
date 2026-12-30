"""A surface code with many qubits: its checks are compared with those of the family as numbers."""

import pytest

from scalerqec.logicalq import _code_text as code_text
from scalerqec.logicalq.library import Surface

BY = "theorem member : sheet.code = Surface.code {0} := {1}(by decide +kernel)"


def lines(d):
    return str(Surface(d).proof.lean).split("\n")


def test_only_a_large_code_needs_the_numbers():
    small, large = lines(5), lines(15)
    assert "theorem member : sheet.code = Surface.code 5 := by decide +kernel" in small
    assert "import LogicalQ.library.SurfaceWords" not in small
    assert BY.format(15, "Surface.code_of_words (d := 15) (c := sheet) ") in large
    assert "import LogicalQ.library.SurfaceWords" in large


def test_the_text_is_read_back():
    p = code_text.read("\n".join(lines(11)))
    assert code_text.check(p) == ("distance ≥ 11",)


@pytest.mark.parametrize("old, new", [("code_of_words", "code_of_word"), ("sheet)", "sheet")])
def test_another_line_is_not_read(old, new):
    text = "\n".join(lines(11))
    line = next(x for x in text.split("\n") if x.startswith("theorem member"))
    with pytest.raises(ValueError):
        code_text.read(text.replace(line, line.replace(old, new)))
