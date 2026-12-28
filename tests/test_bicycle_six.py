"""Six rounds of the bicycle code [[72,12,6]] with flipped results: the numbers that Lean proves belong to the circuit of the theorem."""

import sys
from fractions import Fraction
from itertools import combinations, pairwise
from math import prod
from pathlib import Path

import pytest

from scalerqec import theorem
from scalerqec.claims.derived import lean, read_back
from scalerqec.claims.ends import at

FOLDER = Path(__file__).parents[1] / "verified/prob"


@pytest.fixture(scope="module")
def six():
    limit, path = sys.getrecursionlimit(), list(sys.path)
    sys.path.insert(0, str(FOLDER))
    sys.setrecursionlimit(10_000)
    import bicycle_six

    yield bicycle_six
    sys.setrecursionlimit(limit)
    sys.path[:] = path


def test_the_files_for_lean_are_what_the_program_writes(six):
    counted = six.Counted()
    for name, text in six.modules(counted).items():
        assert (six.FOLDER / f"{name}.lean").read_text(encoding="utf-8") == text, name
    text = lean(six.derivation(theorem(six.text()), counted))
    assert six.FOLDER.with_suffix(".lean").read_text(encoding="utf-8") == text


@pytest.fixture(scope="module")
def noise(six):
    import bicycle_noise

    return bicycle_noise


@pytest.fixture(scope="module")
def written(noise):
    """The derivations for the inputs Z̄ = 1 and X̄ = 1, and what an error of one round flips."""
    counted = noise.Counted()
    of = {basis: theorem(noise.text(basis)) for basis in "ZX"}
    flips = {basis: noise.round_of(x.experiment) for basis, x in of.items()}
    size = noise.SHARES, noise.PARTS, noise.SCALE
    return flips, {
        basis: noise.derivation(x, counted, *size, flips["X"] if basis == "X" else None)
        for basis, x in of.items()
    }


def test_the_files_with_x_y_and_z_are_what_the_program_writes(six, noise, written):
    flips, derivations = written
    for name, text in noise.modules(flips["Z"], flips["X"]).items():
        assert (six.FOLDER / f"{name}.lean").read_text(encoding="utf-8") == text, name
    for basis, d in derivations.items():
        assert (FOLDER / f"BicycleSix{basis}.lean").read_text(encoding="utf-8") == lean(d)


def test_outcomes_with_the_same_effect_are_one_error(six, written):
    """X and Y flip the same Z checks, and Y and Z the same X checks. The graph of the Z checks is that of `bicycle_six.py`."""
    flips, derivations = written
    old = theorem(six.text()).experiment.errors
    for d, same, other in zip(derivations.values(), ("X or Y", "Y or Z"), "ZX", strict=True):
        assert (d.errors.count, d.errors.parts) == (648, 3)
        assert d.errors.shares == ((2,) * 72 + (3,) * 36) * 6
        lines = read_back(lean(d))
        assert (
            f"T ≔ the errors that happen, out of 432 times {same} on a qubit, each with probability 2·p/3, and 216 times a flipped result, each with probability p, independent"
            in lines.about
        )
        step = lines.lines[1]
        assert step.rule == ""  # by the kernel
        assert step.text == (
            f"on each qubit {same.replace('or', 'and')} flip the same, so they are one error with probability 2·p/3, and {other} flips nothing; 216 of the flipped results flip nothing"
        )
        with pytest.raises(ValueError, match="not the same at every place"):
            _ = d.of.errors
    assert derivations["Z"].errors.flips == old.flips
    assert flips["Z"] != flips["X"]


def test_the_x_checks_are_the_z_checks_with_other_names(six, noise, written):
    """The new names keep the checks of each error, and the logical operators that follow. The sets of three errors of a family stay a family."""
    flips, _ = written
    old, new = flips["Z"], flips["X"]
    names = noise.Names(old, new)
    assert sorted(names.qubits) == [*range(72)] and sorted(names.checks) == [*range(36)]
    for q, v in enumerate(new):
        there = old[names.qubits[q]]
        lit = {i for i in range(36) if v >> 12 + i & 1}
        assert {names.checks[i] for i in lit} == {i for i in range(36) if there >> 12 + i & 1}
        together = 0
        for i, follows in enumerate(names.values):
            together ^= follows * (there >> i & 1)
        assert v % (1 << 12) == together

    def families(of):
        sets, kind, kinds = six.groups(of)
        return {frozenset(x) for x in sets}, sorted(kinds[k] for k in kind)

    def moved(h):
        return sum(1 << names.qubits[q] for q in range(72) if h >> q & 1)

    (a, kinds_a), (b, kinds_b) = families(old), families(new)
    assert kinds_a == kinds_b
    assert a == {frozenset(map(moved, x)) for x in b}


def test_the_sums_of_the_ends(noise, written):
    """The numbers of `Search`, again by sums over sizes, and what the ends are for some p."""
    import rounds

    search = written[1]["Z"].search
    for a, b in ((6, 0), (4, 3), (3, 6), (0, 9)):
        errors, h = [2] * a + [3] * b, (a + b + 1) // 2
        every = sum(map(prod, combinations(errors, h)))  # each choice of h places
        assert search.cost(a, b) == (every if b else 2**h * rounds.half(a))
    low, high = (written[1]["Z"].poly(x) for x in _ends(written[1]["Z"]))
    p = Fraction(1, 1000)
    assert at(low, p) == Fraction(3968, 3) * p**3 - 21760 * p**4 - 170000 * p**5
    assert 1.08 < at(high, p) / at(low, p) < 1.09
    assert at(high, p / 10) / at(low, p / 10) < 1.006


def _ends(d):
    """The numbers below and above ℙ[E] in the theorem."""
    ends = dict(d.of.tree.ends)
    return ends["≥"], ends["≤"]


def test_the_places_are_those_of_the_circuit(six):
    """`flipped` in LogicalQ/RoundPlaces.lean, for each error and each flipped result of the theorem."""
    one = theorem(six.bicycle72.text()).experiment.errors
    errors = theorem(six.text()).experiment.errors
    n, m, rounds = six.QUBITS, six.CHECKS, six.ROUNDS
    assert (errors.count, errors.detectors) == (rounds * (n + m), (rounds + 1) * m)
    low = (1 << m) - 1
    expected = []
    for t in range(rounds):
        expected += [(v & low) << t * m | v >> m << (rounds + 1) * m for (v,) in one.flips]
        expected += [1 << t * m + i | 1 << (t + 1) * m + i for i in range(m)]
    assert [v for (v,) in errors.flips] == expected


def test_the_families_of_the_lower_end(six):
    """All but one of the sets of a family end in the event: 744 of 1392 sets of three errors, in each round."""
    flips = [
        v >> six.CHECKS | (v % (1 << six.CHECKS)) << six.LOGICAL
        for (v,) in theorem(six.bicycle72.text()).experiment.errors.flips
    ]
    groups, kind, kinds = six.groups(flips)
    assert (len(groups), sum(map(len, groups)), sum(len(x) - 1 for x in groups)) == (648, 1392, 744)
    assert [(kind.count(i), *x) for i, x in enumerate(kinds)] == [
        (120, 2, 0, 288, 1084),
        (432, 2, 28, 144, 1156),
        (96, 3, 18, 117, 1110),
    ]
    assert six.BOTH.startswith(f"{six.ROUNDS * 744}·p³")


def test_the_polynomials_for_the_kernel(six):
    """`lowest` is a lower end, and `both` cuts the range where it is not negative."""
    import rounds

    whole, small, large = rounds.both([0, 0, 1, -8], [-1, 10], Fraction(1, 2))
    assert small[0] == 0 and small[-1] == large[0] and large[-1] == whole // 2
    for low, high in pairwise(small):
        for u in (Fraction(low, whole), Fraction(low + high, 2 * whole), Fraction(high, whole)):
            assert (
                0 <= rounds.lowest([0, 0, 1, -8], low, high, whole) <= whole**4 * (u**2 - 8 * u**3)
            )
    with pytest.raises(ValueError, match="negative"):
        rounds.both([0, -1], [-1, 4], Fraction(1, 2))


def test_a_large_graph_has_its_lists_in_the_text(six):
    """Lean checks the lists of edges and does not search for them. The texts for small graphs stay as they are."""
    lean = str(theorem(six.text()).built.proof.lean)
    assert "import DecoderProof.TablesQuick\n" in lean
    line = next(x for x in lean.splitlines() if x.startswith("def nears "))
    lists = [
        [int(e) for e in x.split(", ")] for x in line.split(":= [[")[1].rstrip("]").split("], [")
    ]
    assert (len(lists), sum(map(len, lists)), max(map(len, lists))) == (
        252,
        6 * (72 * 3 + 36 * 2),
        8,
    )
    assert "TablesQuick" not in str(theorem(six.bicycle72.text()).built.proof.lean)
