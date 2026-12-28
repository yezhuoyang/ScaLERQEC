"""Six rounds of the bicycle code [[72,12,6]] with flipped results: the numbers that Lean proves belong to the circuit of the theorem."""

import sys
from pathlib import Path

import pytest

from scalerqec import theorem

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
    for name, text in six.modules().items():
        assert (six.FOLDER / f"{name}.lean").read_text(encoding="utf-8") == text, name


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


def test_the_groups_of_the_lower_end(six):
    """All but one of the sets of a group end in the event: 744 of 1392 sets of three errors, in each round."""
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
