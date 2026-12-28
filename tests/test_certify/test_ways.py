"""The small file with the ways of a lower end: Lean computes all other numbers from it."""

import pytest

from scalerqec import SI1000NoiseModel
from scalerqec.certify import _lean as lean
from scalerqec.certify._walks import find_walks
from scalerqec.certify._walks.numbers import pack
from scalerqec.certify._walks.ways import ways

from .test_walks import after_surgery, surface

PRIME = 2**127 - 1

TEXT = """import LerProof.{}
import LerProof.LoadWays
open Lean LerProof.Load
strip_tables B "ways.txt"
door_tables B "ways.txt"
door_rows B 0 20
door_rows B 20 {}
run_cmd do
  let lines ← (List.range {}).mapM fun i => do
    let page ← fetch Nat (item `B "page" i)
    let low ← fetch Nat (item `B "low" i)
    return s!"{{page % {}}} {{low % {}}}"
  IO.FS.writeFile "rows.txt" ("\\n".intercalate lines)
"""


def circuits():
    yield "stim", surface(3, 2), {}
    yield "x", surface(3, 1, 3e-3, "x"), {}
    yield "every", surface(3, 2), {"every": True}
    yield "shares", surface(3, 1), {"every": True, "shared": True}
    yield "weak", surface(3, 2, 1e-5), {"ratio": (5, 4)}
    yield "strong", surface(3, 1, 1e-2), {"loss": 0}
    yield "si1000", SI1000NoiseModel(1e-3).apply(surface(3, 2, 0)), {}
    yield "surgery", after_surgery(2), {}


@pytest.mark.parametrize(
    ("circuit", "options"), [pytest.param(c, o, id=n) for n, c, o in circuits()]
)
def test_the_rows_follow(circuit, options, library, tmp_path):
    """Lean computes the same rows as the search, from a file that is much smaller than they are."""
    table = find_walks(circuit, **options).table
    text = "\n".join(ways(table)) + "\n"
    (tmp_path / "ways.txt").write_text(text, encoding="utf8")
    count, kind = len(table.own), "ToldCircuit" if "shared" in options else "AnyDecoder"
    source = TEXT.format(kind, count, count, PRIME, PRIME)
    (tmp_path / "Rows.lean").write_text(source, encoding="utf8")
    lean.compile_file(tmp_path, "Rows", memory=4000)
    pages = [
        pack(2 * table.block, own) | pack(2 * table.block, gap) << table.block
        for own, gap in zip(table.own, table.gap, strict=True)
    ]
    lows = [a | b << table.block for a, b in zip(table.own_weight, table.gap_weight, strict=True)]
    found = (tmp_path / "rows.txt").read_text().split("\n")
    assert found == [f"{page % PRIME} {low % PRIME}" for page, low in zip(pages, lows, strict=True)]
    size = sum(x.bit_length() for x in [*pages, *lows]) // 8
    assert (20 if "shared" in options else 200) * len(text) < size


def test_the_head_says_how_it_is_written():
    circuit = surface(3, 1)
    doors, more = (
        next(ways(find_walks(circuit, **options).table))
        for options in ({}, {"every": True, "shared": True})
    )
    assert "#   door    place.back.ahead.hold" in doors and "This lower end is for every" in more
