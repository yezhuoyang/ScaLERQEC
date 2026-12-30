"""Sets of edges in tables for Lean: the text has the places of the bits."""

import re

import pytest

from scalerqec.certify import _lean as lean
from scalerqec.certify import _masks


def sets(text):
    """What Lean makes of the text."""
    name, base, most = text.split(" ")[:3]
    base, most = int(base), int(most)

    def mask(code):
        out = 0
        for _ in range(most):
            if not code:
                break
            code, place = divmod(code, base)
            out |= 1 << place - 1
        return out

    rows = eval(text.split(" ", 3)[3])
    if name == "LerProof.masksOf":
        return [[mask(c) for c in row] for row in rows]
    return [[(mask(c), k) for c, k in row] for row in rows]


ROWS = [[1 << 70, 0, 1 << 341 | 1 << 3], [5], [], [1 << 64 | 1 << 65 | 1]]
SHARES = [[(x, k + 1) for k, x in enumerate(row)] for row in ROWS]


def test_the_same_sets():
    assert sets(_masks.masks_of(ROWS)) == ROWS
    assert sets(_masks.shares_of(SHARES)) == SHARES
    assert _masks.coded(1 << 70, 1024) == 71
    assert _masks.masks_of([[0]]) == "LerProof.masksOf 1 0 [[0]]"


def test_every_place_has_a_digit():
    for places in (1, 2, 3, 63, 64, 127, 128, 255, 256):
        row = [[1 << i for i in range(places)] + [(1 << places) - 1]]
        assert sets(_masks.masks_of(row)) == row
    with pytest.raises(ValueError, match="bit 8 has no digit in base 8"):
        _masks.coded(1 << 8, 8)


def test_no_two_codes_have_the_same_last_bits():
    """This is what makes the table quick: the sets themselves can have the same last 64 bits."""
    masks = [1 << i for i in range(64, 342)]
    assert {x % 2**64 for x in masks} == {0}
    codes = re.findall(r"\d+", _masks.masks_of([masks]).partition("[[")[2])
    assert len({int(x) % 2**64 for x in codes}) == len(masks)


def test_lean_makes_the_same_sets(library, tmp_path):
    text = f"""import {_masks.IMPORT}
theorem same : {_masks.masks_of(ROWS)} = {ROWS} := by decide +kernel
theorem shares : {_masks.shares_of(SHARES)} = {SHARES} := by decide +kernel
#print axioms same
#print axioms shares
"""
    (tmp_path / "Masks.lean").write_text(text, encoding="utf-8", newline="\n")
    said = lean.compile_file(tmp_path, "Masks").messages
    for name in ("same", "shares"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS
