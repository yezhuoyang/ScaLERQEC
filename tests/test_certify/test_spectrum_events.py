"""The first numbers of an event about the last few detectors, if the others do not fire."""

import random
from fractions import Fraction
from math import prod

import pytest

from scalerqec.certify import Unsupported
from scalerqec.certify._kept import Table
from scalerqec.certify._spectrum_events import event_curve

SMALLEST = Table(4, 3, (((5, 1),), ((3, 1),), ((2, 1),)))
"""Three qubits, the checks ZZI and IZZ, and then the first qubit itself"""


def _likely(table: Table, share: Fraction) -> list[Fraction]:
    """The probability of each pattern, if a share is worth so much."""
    out = [Fraction(0)] * (1 << table.detectors)
    out[0] = Fraction(1)
    for row in table.rows:
        new = [x * (1 - share * sum(k for _, k in row)) for x in out]
        for v, k in row:
            for s, x in enumerate(out):
                new[s ^ v] += share * k * x
        out = new
    return out


def _some(seed: int) -> Table:
    """Nine places. At some of them there is one error, and at the others there are two and their product."""
    draw = random.Random(seed)
    rows: list[tuple[tuple[int, int], ...]] = []
    for _ in range(9):
        a, b = draw.sample(range(1, 64), 2)
        rows.append(((a, 2), (b, 2), (a ^ b, 2)) if draw.random() < 0.5 else ((a, 5),))
    return Table(1000, 6, tuple(rows))


def test_the_smallest_example():
    # p² = (1 − p)³·(p² + 3p³ + …)
    found = event_curve(SMALLEST, 1, 0b1100, 4)
    assert found.numbers == (0, 0, 1, 3)
    assert found.units == ((1, 3),)
    assert (found.renamed, found.names, found.back) == (12, (2, 4), (1, 2))


@pytest.mark.parametrize("seed", range(6))
def test_the_numbers_are_those_of_the_event(seed):
    table, first, count = _some(seed), 3, 7
    patterns = random.Random(seed).randrange(1, 256)
    found = event_curve(table, first, patterns, count)
    for share in (Fraction(1, 10**4), Fraction(1, 10**6)):
        likely = _likely(table, share)
        event = sum(likely[w << first] for w in range(8) if patterns >> w & 1)
        none = prod((1 - rate * share) ** many for rate, many in found.units)
        rest = event / none - sum(n * share**k for k, n in enumerate(found.numbers))
        assert 0 <= rest < (100 * share) ** count


def test_two_parts_of_a_sum():
    # what two disjoint events have together
    table = _some(1)
    one, other = (event_curve(table, 3, some).numbers for some in (0b00001111, 0b11110000))
    both = event_curve(table, 3, 0b11111111).numbers
    assert tuple(a + b for a, b in zip(one, other)) == both


def test_too_many_sets_at_a_time():
    wide = Table(1000, 40, tuple(((1 << a | 1 << b, 1),) for a in range(40) for b in range(a)))
    with pytest.raises(Unsupported, match="open at a time"):
        event_curve(wide, 36, 1)
