"""BP+OSD with one turn and a sweep: its answer needs no more errors than those that happened, if these come first in its order."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from scalerqec import decoders, theorem
from scalerqec.claims.derived import read_back
from scalerqec.claims.no_more import ordered
from scalerqec.decoder_language import Graph, WrittenProgram

sys.path.insert(0, str(Path(__file__).parents[1] / "verified/prob"))
import bicycle72

sys.path.pop(0)

FANO = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]
"""Seven lines through seven points: two of them share one point."""
PAIRS = [*combinations(range(6), 2)]
DOILY = [
    tuple(PAIRS.index(p) for p in (a, b, c))
    for a, b, c in combinations(PAIRS, 3)
    if len({*a, *b, *c}) == 6
]
"""Fifteen lines through fifteen points, without a triangle."""


def basis(ends: list[tuple[int, ...]], fired: int) -> set[int]:
    """What the elimination finds: an edge is in it if those before it do not flip the same detectors."""
    more = [sum(1 if fired >> d & 1 else -1 for d in e) for e in ends]
    rows: dict[int, int] = {}
    found = set()
    for e in sorted(range(len(ends)), key=lambda e: (-more[e], -e)):
        new = sum(1 << d for d in ends[e])
        while new and (low := new & -new) in rows:
            new ^= rows[low]
        if new:
            rows[new & -new] = new
            found.add(e)
    return found


def corrections(ends: list[tuple[int, ...]], detectors: int) -> list[int | None]:
    """The set of edges that the machine code finds for each syndrome. Each edge has an observable of its own, so the answer is the set."""
    graph = Graph(detectors, len(ends), [(e, 1 << i, 1) for i, e in enumerate(ends)])
    built = WrittenProgram(decoders.one_turn_sweep(), graph)
    det = np.arange(2**detectors, dtype="<u4")[:, None].view(np.uint8)[:, : (detectors + 7) // 8]
    out, verdict, _ = built._run(det, 1)
    rows = [int.from_bytes(row.tobytes(), "little") for row in out]
    return [None if none else row for row, none in zip(rows, verdict, strict=True)]


def syndrome(ends: list[tuple[int, ...]], edges: int) -> int:
    """The detectors that a set of edges flips."""
    s = 0
    for i, e in enumerate(ends):
        if edges >> i & 1:
            s ^= sum(1 << d for d in e)
    return s


def test_the_promise_on_random_graphs():
    """No more edges than any set with this syndrome that has at most one edge outside of the basis, and no answer if there is no set."""
    r = np.random.default_rng(7)
    for _ in range(60):
        n, m = int(r.integers(1, 6)), int(r.integers(0, 8))
        ends = [(*map(int, np.flatnonzero(r.integers(0, 2, n))),) for _ in range(m)]
        some: dict[int, list[int]] = {}
        for edges in range(1 << m):
            some.setdefault(syndrome(ends, edges), []).append(edges)
        for s, c in enumerate(corrections(ends, n)):
            assert (c is not None) == (s in some)
            if c is not None:
                inside = sum(1 << e for e in basis(ends, s))
                few = [t.bit_count() for t in some[s] if (t & ~inside).bit_count() <= 1]
                assert c in some[s] and c.bit_count() <= min(few)


@pytest.mark.parametrize(("ends", "most"), [(FANO, 2), (DOILY, 3)], ids=["Fano", "doily"])
def test_few_errors_come_first(ends, most):
    """More of their checks fire, so at most one of them is outside of the basis, and the correction has no more errors."""
    points = len(ends)
    assert ordered(Graph(points, 1, [(e, 0, 1) for e in ends])) == most
    found = corrections(ends, points)
    for size in range(most + 1):
        for t in combinations(range(len(ends)), size):
            s = syndrome(ends, sum(1 << e for e in t))
            assert len({*t} - basis(ends, s)) <= 1
            c = found[s]
            assert c is not None and syndrome(ends, c) == s and c.bit_count() <= size


@pytest.fixture(scope="module")
def large():
    return theorem(bicycle72.sweep())


def test_the_errors_of_the_bicycle_code_come_first(large):
    """This is a theorem for all sets of at most three errors, and here some of them are looked at."""
    graph = large.built.graph
    ends = [d for d, *_ in graph.edges]
    assert ordered(graph) == 3
    r = np.random.default_rng(3)
    for _ in range(200):
        t = {*map(int, r.choice(72, 3, replace=False))}
        assert len(t - basis(ends, syndrome(ends, sum(1 << e for e in t)))) <= 1


def test_the_lines_of_the_derivation(large):
    lines = read_back(large.proof.lean).lines
    assert [x.text for x in lines[1:7]] == [
        "{ any s } OneTurnSweep { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s ∧ |T ∖ B| ≤ 1 → |C| ≤ |T| }",
        "∀ T, |T| ≤ 3: |T ∖ B| ≤ 1, for the errors of T come first: more of their checks fire",
        "∀ T, |T| ≤ 3: { s = ∂T } OneTurnSweep { c ≠ ⊥ }",
        "∀ T, |T| ≤ 3: { s = ∂T } OneTurnSweep { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ |C| ≤ |T| }",
        "each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ 6 is one of 84 sets of 6 errors",
        "∀ T, |T| ≤ 3: { s = ∂T } OneTurnSweep { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ M, ∂M = ∂T → |C| ≤ |M| }",
    ]
    assert lines[-1].text == (
        "for every decoder that reads d: ℙ[E] ≥ Σ (|F| − 1)·p³·(1 − p)⁶⁹ = 744·p³·(1 − p)⁶⁹"
    )


def test_what_the_kernel_looks_at(large):
    """Facts about the graph. There is no syndrome, no table of answers, and nothing that the decoder computes."""
    text = str(large.proof.lean)
    assert "Board.sparse_right (by decide +kernel)" in text
    assert "Board.thin_right (by decide +kernel)" in text
    assert "OneTurnSweep.sweeps OneTurnSweep.same_source" in text


def test_other_graphs_have_no_such_argument():
    """In the small bicycle code two errors share two checks."""
    ours = bicycle72.text("ℙ[ E ] ≤ 90·p² + 816·p³", bicycle72.SMALL, 4, 9, decoders.one_turn_sweep)
    assert "two errors share at most one" in theorem(ours).proof.gap
