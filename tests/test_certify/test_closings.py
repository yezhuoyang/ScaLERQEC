"""Few ways to close a cycle: the numbers of the generator are compared with brute force, and the
kernel accepts them and rejects better ones.
"""

import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import reduce
from itertools import combinations
from operator import xor
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.certify import cluster, codes, lean

SMALL = {
    "toric": (3, 3, [(0, 0), (1, 0)], [(0, 0), (0, 1)]),
    "three": (3, 3, [(0, 0), (1, 0), (0, 1)], [(0, 0), (2, 0), (0, 2)]),
}
"""Two codes with 18 qubits: each edge has two detectors in the first one and three in the second
one.
"""

AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


@pytest.fixture(autouse=True)
def small_codes(monkeypatch):
    for name, polynomials in SMALL.items():
        monkeypatch.setitem(codes.BICYCLE, name, polynomials)


def random_circuit(seed: int) -> stim.Circuit:
    """One qubit for each edge of a random graph. Each edge has up to three detectors and flips the
    observable or not.
    """
    rng = random.Random(seed)
    n, m, single = rng.randrange(12, 17), rng.randrange(7, 12), rng.randrange(1, 4)
    edges = rng.sample([e for k in (2, 3) for e in combinations(range(m), k)], n - single)
    edges = sorted(edges + rng.sample([(c,) for c in range(m)], single))
    flips = [rng.randrange(2) for _ in edges]
    qubits = " ".join(map(str, range(n)))
    lines = [f"R {qubits}", f"X_ERROR(0.001) {qubits}", f"M {qubits}"]
    for c in range(m):
        lines.append("DETECTOR " + " ".join(f"rec[{j - n}]" for j in range(n) if c in edges[j]))
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{j - n}]" for j in range(n) if flips[j]))
    return stim.Circuit("\n".join(lines))


def most_ways(graph: cluster.ClusterGraph, last: int) -> list[int]:
    """For each number up to ``last``: how many irreducible cycles contain the same edges and have
    so many more, at most.
    """
    flips = np.zeros(1, dtype=np.int64)
    for ends in graph.edges:
        flips = np.concatenate([flips, flips ^ sum(1 << c for c in ends)])
    closed = np.flatnonzero(flips == 0)[1:]
    cycles = [int(z) for z in closed if np.count_nonzero(closed & ~z == 0) == 1]
    out = []
    for r in range(last + 1):
        count: Counter[int] = Counter()
        for z in cycles:
            edges = [1 << i for i in range(z.bit_length()) if z >> i & 1]
            if r < len(edges):
                count.update(z - sum(new) for new in combinations(edges, r))
        out.append(max(count.values(), default=0))
    return out


def test_numbers_are_large_enough():
    lengths: Counter[tuple[int, int]] = Counter()
    for seed in range(100):
        graph = cluster.cluster_graph(random_circuit(seed))
        forest = cluster.search(graph, cluster.no_symmetries(graph), 7)
        assert forest is not None and forest.degree == max(
            Counter(c for ends in graph.edges for c in ends).values()
        )
        last = len(forest.ways) - 1
        assert all(true <= ours for true, ours in zip(most_ways(graph, last), forest.ways)), seed
        lengths[forest.girth, last] += forest.small is not None
    # the cases with ``l < g`` and ``l = g`` have both occurred, and even and odd numbers ``g``
    assert lengths[3, 2] and lengths[3, 3] and lengths[4, 3] and lengths[5, 3]


@pytest.mark.parametrize("name, ways", [("toric", [1, 1, 2]), ("three", [1, 1, 3])])
def test_numbers_of_small_codes(name, ways):
    graph = cluster.cluster_graph(
        codes.capacity(*codes.bicycle(name), 0.01, place=codes.places(name))
    )
    for moves in (cluster.symmetries(graph), cluster.no_symmetries(graph)):
        assert cluster.search(graph, moves, 6).ways == ways == most_ways(graph, 2)


@pytest.mark.parametrize(
    "name, rounds, size, ways, gain",
    [
        ("bb72", 0, 8, [1, 1, 1, 3, 12], 1),
        ("bb144", 0, 10, [1, 1, 1, 2, 2, 6], 3),
        ("bb144", 12, 8, [1, 1, 1, 2, 6], 8),
        ("bb144", 12, 10, [1, 1, 1, 2, 6, 14], 20),
    ],
)
def test_numbers_of_known_codes(name, rounds, size, ways, gain):
    """The bound is ``gain`` times better than without lists of small cycles."""
    code, places = codes.bicycle(name), codes.places(name)
    circuit = (
        codes.phenomenological(*code, rounds, 1e-3, 1e-3, place=places)
        if rounds
        else codes.capacity(*code, 1e-3, place=places)
    )
    graph = cluster.cluster_graph(circuit)
    forest = cluster.search(graph, cluster.symmetries(graph), size)
    assert forest.ways == ways
    if rounds:
        # six cycles with five edges contain the same measurement error, so six is the best number
        # for four edges
        assert forest.girth == 5 and max(len(sizes[0]) for sizes in forest.small.cycles) == ways[4]
    old = replace(forest, small=None)
    assert old.ways == [1, 1, 1]
    [new_bound], [old_bound] = cluster.bounds(graph, forest), cluster.bounds(graph, old)
    assert gain * new_bound.value <= old_bound.value


def test_lists_are_complete():
    """In this graph a search for cycles with up to four edges has more states than the one for up
    to five edges.
    """
    graph = cluster.cluster_graph(random_circuit(1839))
    forest = cluster.search(graph, cluster.no_symmetries(graph), 5)
    # without symmetries, each cycle is in the list of each of its edges
    found = Counter(c for sizes in forest.small.cycles for rows in sizes for c in rows)
    assert found and all(number == len(c) for c, number in found.items())


def test_large_lists_are_left_out(monkeypatch):
    graph = cluster.cluster_graph(
        codes.capacity(*codes.bicycle("bb72"), 0.01, place=codes.places("bb72"))
    )
    moves = cluster.symmetries(graph)
    monkeypatch.setattr(cluster, "MOST_CYCLES", 50)
    forest = cluster.search(graph, moves, 8)
    assert forest.ways == [1, 1, 1, 3] and [len(rows) for rows in forest.small.cycles[0]] == [10]
    monkeypatch.setattr(cluster, "MOST_CYCLES", 5)
    assert cluster.search(graph, moves, 8).small is None


# --------------------------------------------------------------------------------------------------
# Certificates
# --------------------------------------------------------------------------------------------------


@dataclass
class Case:
    """A circuit and its certificate."""

    circuit: stim.Circuit
    graph: cluster.ClusterGraph
    moves: cluster.Symmetries
    forest: cluster.Forest

    @classmethod
    def of(cls, circuit: stim.Circuit, size: int, symmetries: bool = True) -> "Case":
        graph = cluster.cluster_graph(circuit)
        moves = cluster.symmetries(graph) if symmetries else cluster.no_symmetries(graph)
        return cls(circuit, graph, moves, cluster.search(graph, moves, size))

    def having(self, **small) -> "Case":
        """The same case, where the certificate says something else about small cycles."""
        return replace(self, forest=replace(self.forest, small=replace(self.forest.small, **small)))

    def listing(
        self, start: int, size: int, change: Callable[[list[tuple[int, ...]]], object]
    ) -> "Case":
        """The same case with a change in the list of the cycles with ``size`` edges through a start
        edge.
        """
        cycles = [[list(rows) for rows in sizes] for sizes in self.forest.small.cycles]
        rows = cycles[start][size - self.forest.girth]
        change(rows)
        rows.sort(key=lambda c: reduce(xor, (1 << e for e in c)))
        return self.having(cycles=cycles)

    @property
    def bounds(self) -> list[cluster.Bound]:
        return cluster.bounds(self.graph, self.forest, [Fraction(1, 10)])


def check(
    folder: Path,
    cases: dict[str, Case],
    claims: dict[str, list[cluster.Bound]] | None = None,
    more: str = "",
) -> list[str]:
    """Have Lean check a certificate for each case, all of them in one file. Returns the
    messages.
    """
    lines = ["import LerProof.LoadCluster"]
    for name, case in cases.items():
        text = cluster.certificate_text(
            case.graph, case.moves, case.forest, (claims or {}).get(name, case.bounds)
        )
        (folder / f"{name}.stim").write_text(
            str(case.circuit) + "\n", encoding="utf8", newline="\n"
        )
        (folder / f"{name}.txt").write_text(text, encoding="utf8", newline="\n")
        lines.append(f'cluster_certificate {name} "{name}.stim" "{name}.txt"')
    (folder / "Cases.lean").write_text(
        "\n".join([*lines, more]) + "\n", encoding="utf8", newline="\n"
    )
    return lean.compile_file(folder, "Cases", memory=3000).messages


@pytest.fixture(scope="module")
def cases() -> dict[str, Case]:
    """A code with perfect syndromes, the same code with noisy rounds, where the symmetries need
    extra edges, and two random graphs. In the last one the smallest cycles have three edges, and
    the numbers also go up to ``l = 3``.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(codes.BICYCLE, "three", SMALL["three"])
        code, places = codes.bicycle("three"), codes.places("three")
    return {
        "perfect": Case.of(codes.capacity(*code, 1e-3, place=places), 7),
        "noisy": Case.of(codes.phenomenological(*code, 4, 1e-3, 1e-3, place=places), 5),
        "even": Case.of(random_circuit(125), 7, symmetries=False),
        "odd": Case.of(random_circuit(18), 6, symmetries=False),
    }


def test_cases_are_different(cases):
    assert [case.forest.ways for case in cases.values()] == [
        [1, 1, 3],
        [1, 1, 3],
        [1, 1, 3, 7],
        [1, 1, 3, 10],
    ]
    assert [case.forest.girth for case in cases.values()] == [4, 4, 4, 3]
    assert cases["noisy"].moves.extra and len(cases["noisy"].moves.starts) > 1


def test_lean_accepts(library, tmp_path, cases):
    """The kernel proves the bounds of the generator, with lists of small cycles and without
    them.
    """
    for name, case in list(cases.items()):
        cases[f"{name}_old"] = replace(case, forest=replace(case.forest, small=None))
    messages = check(
        tmp_path, cases, more="\n".join(f"#print axioms {name}.bound" for name in cases)
    )
    said = [m for m in messages if m.startswith("logical error rate at most")]
    for name, case, text in zip(cases, cases.values(), said, strict=True):
        found = [Fraction(int(x), int(y)) for x, y in re.findall(r"at most (\d+)/(\d+)", text)]
        assert found[: len(case.bounds)] == [
            Fraction(b.numerator, b.denominator) for b in case.bounds
        ]
        assert lean.axioms_of(messages, f"{name}.bound") == AXIOMS


def rejected(
    folder: Path, cases: dict[str, Case], claims: dict[str, list[cluster.Bound]] | None = None
) -> dict[str, str]:
    """The error message for each certificate that Lean rejects."""
    names = dict(enumerate(cases, 2))  # the first line of the file imports the library
    try:
        check(folder, cases, claims)
    except lean.LeanError as e:
        return {
            names[int(line)]: text
            for line, text in re.findall(r"^line (\d+): (.*)$", str(e), re.MULTILINE)
        }
    return {}


def test_lean_rejects_wrong_lists(library, tmp_path, cases):
    """The list of the cycles with ``s`` edges through a start edge must be complete, and all of
    them must be cycles.
    """
    case = cases["even"]
    s, n = 4, len(case.graph.edges)
    lists = [set(sizes[0]) for sizes in case.forest.small.cycles]
    q = max(range(n), key=lambda q: min(len(lists[q]) - 1, len(case.forest.small.cycles[q][2])))
    x, own = case.moves.starts[q][0], min(lists[q])
    # without symmetries each edge is a start edge, so all cycles are in the lists
    elsewhere = next(c for c in set().union(*lists) if x not in c)
    other = next(c for c in combinations(range(n), s) if x in c and c not in lists[q])
    longer = tuple(sorted([*own, *[next(e for e in range(n) if e not in own)] * 2]))
    changes: dict[str, tuple[int, Callable[[list[tuple[int, ...]]], object]]] = {
        "missing": (s, lambda rows: rows.pop()),
        "twice": (s, lambda rows: rows.append(rows[0])),
        "copied": (s, lambda rows: rows.__setitem__(0, rows[1])),
        "elsewhere": (s, lambda rows: rows.__setitem__(0, elsewhere)),
        "unclosed": (s, lambda rows: rows.__setitem__(0, other)),
        "repeated": (s + 2, lambda rows: rows.__setitem__(0, longer)),
        "more": (s + 2, lambda rows: rows.append(longer)),
    }
    assert len(lists[q]) > 1 and case.forest.small.cycles[q][2]
    errors = rejected(
        tmp_path, {name: case.listing(q, size, change) for name, (size, change) in changes.items()}
    )
    assert errors.keys() == changes.keys()
    for name, (size, _) in changes.items():
        assert (
            f"the cycles with {size} edges through the edge {x} are not as the certificate says"
            in errors[name]
        )


def test_lean_rejects_better_numbers(library, tmp_path, cases):
    """No number in the certificate may be smaller than it is, and ``l`` may not be larger than the
    size of the smallest cycles.
    """
    case = cases["even"]
    small, g = case.forest.small, case.forest.girth
    assert small.caps == [[3, 2, 2], [3, 3, 3], [3, 3, 2]]
    wrong = {}
    for i, j in ((0, 0), (0, 1), (1, 0), (2, 0), (2, 2)):
        caps = [list(row) for row in small.caps]
        caps[i][j] -= 1
        caps[i][j:] = [min(c, caps[i][j]) for c in caps[i][j:]]
        wrong[f"cap{g + i}_{j + 1}"] = case.having(caps=caps)
    for r in range(4):
        wrong[f"ways{r}"] = case.having(ways=[b - (r == i) for i, b in enumerate(small.ways)])
    # one more edge, with all lists that are needed, and with numbers that are certainly large
    # enough
    larger = Case.of(case.circuit, 2 * g - 1, symmetries=False)
    rows = [
        [
            sorted((c for c in found if len(c) == s), key=lambda c: sum(1 << e for e in c))
            for s in range(g, 2 * g)
        ]
        for found in (
            cluster._cycles_through(larger.graph, larger.moves, larger.forest, i, 2 * g - 1)
            for i in range(len(larger.moves.starts))
        )
    ]
    for last in (g, g + 1):
        generous = cluster.SmallCycles(
            [10**6] * (last + 1), [[10**3] * last for _ in range(g, 2 * g)], rows
        )
        wrong[f"length{last}"] = replace(larger, forest=replace(larger.forest, small=generous))
    # the lists are right, but the search was too small to prove it
    wrong["short"] = replace(
        case, forest=replace(Case.of(case.circuit, 5, symmetries=False).forest, small=small)
    )
    claims = {"bound": [replace(b, numerator=b.numerator * 99 // 100) for b in case.bounds]}
    errors = rejected(tmp_path, {**wrong, "bound": case}, claims)
    assert errors.keys() == wrong.keys() - {f"length{g}"} | {"bound"}
    for name, text in errors.items():
        if name.startswith("cap"):
            assert f"the cycles with {name[3]} edges through the edge" in text
        elif name == "bound":
            assert "is too small" in text
        else:
            assert "there may be more ways to close a cycle than the certificate says" in text
