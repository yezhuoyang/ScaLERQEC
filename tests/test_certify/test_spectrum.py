"""The sum over all sets of detectors for shots that are kept only if no detector fires: against the law of small circuits, and its steps."""

import math
from fractions import Fraction

import pytest

from scalerqec.certify import Unsupported
from scalerqec.certify import _kept as kept
from scalerqec.certify import _spectrum as spectrum

from .circuits import NOISE, capacity, distribution, surface

CASES = {
    "capacity": capacity(3, 1e-2),
    "one round": surface(1, p=0.002),
    "phenomenological": NOISE["phenomenological"],
}


def odd(bits, x):
    return sum(x >> b & 1 for b in bits) % 2


def value(found, denominator):
    """The steps with fractions, slot by slot, as they are defined in Lean."""
    entries = {0: Fraction(1)}
    for step in (x for part in found.parts for x in part):
        match step:
            case ("times", _, gens, places):
                factor = math.prod(
                    1 - 2 * Fraction(sum(k for k, some in place if 0 in some), denominator)
                    for place in places
                )
                entries = {
                    u: x * factor if any(odd(g, u) for g in gens) else x for u, x in entries.items()
                }
            case ("next", j, _, _):
                entries = {u: (x + entries[u ^ 1 << j]) / 2 for u, x in entries.items()}
            case ("grow", _):
                entries |= {u + len(entries): x for u, x in entries.items()}
            case ("drop", _):
                half = len(entries) // 2
                entries = {u: (entries[u] + entries[u + half]) / 2 for u in range(half)}
            case ("cut",):
                entries = {u: entries[u] for u in range(len(entries) // 2)}
    return entries[0]


def places_of(found):
    """What the errors of each place flip, from the names of the slots."""
    names, out = [], []
    for step in (x for part in found.parts for x in part):
        match step:
            case ("times", _, gens, places):
                flips = [0] * len(gens)
                for i, g in enumerate(gens):
                    for b in g:
                        flips[i] ^= names[b]
                for place in places:
                    row = []
                    for share, some in place:
                        v = 0
                        for i in some:
                            v ^= flips[i]
                        row.append((v, share))
                    out.append(tuple(row))
            case ("next", j, name, _):
                names[j] = name
            case ("grow", name):
                names.append(name)
            case ("drop", _) | ("cut",):
                names.pop()
    assert not names
    return out


@pytest.mark.parametrize("name", CASES)
def test_the_ends_against_the_law(name):
    circuit = CASES[name]
    table = kept.table_of(circuit)
    low, high = spectrum.kept_share(table).kept
    exact = value(spectrum.kept_share(table), table.denominator)
    assert low <= exact <= high <= low + Fraction(2, 10**10)
    if name != "phenomenological":
        assert math.isclose(exact, sum(map(float, distribution(circuit)[0])), rel_tol=1e-9)
    few, many = kept.kept_rate(table).kept
    assert few <= exact <= many


def test_the_steps_are_about_the_places_of_the_circuit():
    table = kept.table_of(surface(2, p=0.002))
    found = spectrum.kept_share(table)
    rows = [row for row in map(kept._row, spectrum.only_detectors(table).rows) if row]
    assert sorted(places_of(found)) == sorted(rows)
    # Lean has the rows sorted by the last detector, and then they are dealt
    now = sorted(rows, key=lambda row: max(v for v, _ in row).bit_length())
    for number in found.deals:
        hands = [], []
        for k, row in enumerate(now):
            hands[number >> k & 1].append(row)
        now = hands[0] + hands[1]
    assert now == places_of(found)


@pytest.mark.parametrize(
    "order", [[0], [1, 0], [2, 0, 1], [4, 1, 3, 0, 2], [*range(16, -1, -1)]], ids=len
)
def test_dealing_sorts_to_every_order(order):
    now = sorted(order)
    for number in spectrum._deals(order):
        assert number < 1 << len(order)
        now = [x for b in (0, 1) for k, x in enumerate(now) if number >> k & 1 == b]
    assert now == order


def test_a_long_sum_has_parts(monkeypatch):
    table = kept.table_of(CASES["one round"])
    whole = spectrum.kept_share(table)
    monkeypatch.setattr(spectrum, "PART", 2000)
    parts = spectrum.kept_share(table)
    assert len(whole.parts) == 1 < len(parts.parts)
    assert whole.parts[0] == tuple(x for part in parts.parts for x in part)


def test_what_is_not_covered(monkeypatch):
    # two errors at one place, and one is more likely than the other
    with pytest.raises(Unsupported, match="not equally likely"):
        spectrum.kept_share(kept.Table(10, 2, (((1, 1), (2, 2)),)))
    with pytest.raises(Unsupported, match="more likely than not"):
        spectrum.kept_share(kept.Table(10, 1, (((1, 6),),)))
    monkeypatch.setattr(spectrum, "MOST", 3)
    with pytest.raises(Unsupported, match="sets of detectors are open at a time, and at most 3"):
        spectrum.kept_share(kept.table_of(surface(3)))


def test_a_step_as_text():
    assert spectrum.step_text(("times", 13107, ((0, 1),), (((1, (0,)),),))) == (
        ".times 13107 [[0, 1]] [[(1, [0])]]"
    )
    assert spectrum.step_text(("next", 2, 5, (0, 3))) == ".next 2 5 [0, 3]"
    assert spectrum.step_text(("cut",)) == ".cut"
