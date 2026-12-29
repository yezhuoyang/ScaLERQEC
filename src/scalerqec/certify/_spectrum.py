"""How likely it is that no detector fires, for circuits with too many detectors for the table of ``_kept``.

The probability is the mean over all sets of detectors of a product over the places of errors: a place has the factor
1 − 2·(the probability that its error flips an odd number of the detectors in the set). If its errors are all products of a few
generators, each equally likely, this factor is 1 or one other number. So a place needs a few operations for a whole table, and
not a few for each of its errors, and places with the same generators are one step.

Lean does the sums in the same way (``LogicalQ.Spectrum``). A slot of its table is a bit of the set, and it is needed from the first
place that uses it to the last one. This module chooses the bits and the order. It does the sums with floating-point numbers, to
know the ends, and nothing of it is trusted.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ._kept import Table, _basis, _dual, _functionals, _odd, _order, _row
from ._model import Unsupported

BITS = 44
"""The entries and the factors have so many bits after the point."""
WIDTH = 2 * BITS + 1
MOST = 21
"""So many slots are practical. Then a table has 23 MB."""
PART = 1 << 30
"""The numbers of one part of the sum have about so many bytes together. The kernel keeps them until the part is done."""

Step = tuple
"""``("times", C, gens, places)``, ``("next", slot, name, φ)``, ``("grow", name)``, ``("drop", φ)`` or ``("cut",)``, as in Lean."""


@dataclass(frozen=True)
class Spectrum:
    """The steps, in parts, and two ends for the probability that no detector fires."""

    parts: tuple[tuple[Step, ...], ...]
    deals: tuple[int, ...]
    """How the places of the circuit are sorted for the steps: dealt to two lists by the bits of each number."""
    slots: int
    kept: tuple[Fraction, Fraction]


def _reduced(row) -> tuple[int, ...]:
    """A name for all products of the errors at a place."""
    basis = sorted(_basis(v for v, _ in row), reverse=True)
    for i, a in enumerate(basis):
        for j in range(i):
            if basis[j] >> (a.bit_length() - 1) & 1:
                basis[j] ^= a
    return tuple(basis)


def _light(basis: list[int], entry) -> list[int]:
    """Generators of the same products that are in few slots."""
    products = [0]
    for v in basis:
        products += [p ^ v for p in products]
    out: list[int] = []
    for v in sorted(products[1:], key=lambda v: (len(entry(v)), v)):
        if len(_basis([*out, v])) > len(out):
            out.append(v)
    return out


def _product(v: int, gens: list[int]) -> tuple[int, ...]:
    """Which generators have this product."""
    for size in range(len(gens) + 1):
        for some in itertools.combinations(range(len(gens)), size):
            left = v
            for i in some:
                left ^= gens[i]
            if not left:
                return some
    raise AssertionError("no product of the generators")


def _hits(place, x: int) -> int:
    return sum(k for k, some in place if sum(x >> i & 1 for i in some) % 2)


def _deals(order: list[int]) -> tuple[int, ...]:
    """The numbers that sort `0, 1, 2, …` to this order. A list is dealt by the bits of a number, and both parts are put together again."""
    place = {i: k for k, i in enumerate(order)}
    now, out = sorted(order), []
    for b in range((len(order) - 1).bit_length()):
        apart: tuple[list[int], list[int]] = ([], [])
        number = 0
        for k, i in enumerate(now):
            bit = place[i] >> b & 1
            number |= bit << k
            apart[bit].append(i)
        out.append(number)
        now = apart[0] + apart[1]
    assert now == order
    return tuple(out)


@dataclass(frozen=True)
class Plan:
    """The steps of a sum, before they are cut into parts.

    Attributes:
        steps: The steps.
        slots: So many sets of detectors are open at a time.
        order: The order of the places.
        names: The names of the slots that are there at the start.
        back: For each detector that is open at the start, the slots whose names have this detector as their product.
    """

    steps: list[Step]
    slots: int
    order: list[int]
    names: list[int]
    back: list[int]


def _steps(table: Table, together: int = 1 << 30, begin: Sequence[int] = ()) -> Plan:
    """The steps, with at most so many places together in one step. The table at the start has a slot for each detector in `begin`."""
    rows = [row for row in map(_row, table.rows) if row]
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(_reduced(row), []).append(i)
    first = [rows[some[0]] for some in groups.values()]
    order = _order(first, table.detectors, sum(1 << d for d in begin))
    vectors, at = [1 << d for d in begin], [-1] * len(begin)
    for k, i in enumerate(order):
        for v in _basis(flips for flips, _ in first[i]):
            vectors.append(v)
            at.append(k)
    sets, span = _functionals(vectors, table.detectors)
    names = _dual(sets)
    open_ = {j: (at[a[0]], at[a[1]]) for j, a in enumerate(span) if a is not None}
    # those that are open for long get the low slots
    taken: list[list[int]] = []
    slot: dict[int, int] = {}
    for j in sorted(open_, key=lambda j: (open_[j][0] >= 0, open_[j][0] - open_[j][1], j)):
        apart = (
            all(open_[i][1] < open_[j][0] or open_[i][0] > open_[j][1] for i in others)
            for others in taken
        )
        k = next((k for k, free in enumerate(apart) if free), len(taken))
        if k == len(taken):
            taken.append([])
        taken[k].append(j)
        slot[j] = k
    odd = {j: tuple(b for b in range(table.detectors) if sets[j] >> b & 1) for j in open_}
    out: list[Step] = []
    size = len(begin)
    now = [some[0] for some in taken[:size]]
    assert all(open_[j][0] < 0 for j in now)
    begun = [names[j] for j in now]
    back = [sum(1 << k for k, j in enumerate(now) if sets[j] >> d & 1) for d in begin]
    waiting = [
        [j for j in sorted(some, key=lambda j: open_[j]) if open_[j][0] >= 0] for some in taken
    ]

    def next_name(k: int) -> int:
        """The name that this slot has the next time."""
        return names[waiting[k][0]] if waiting[k] else 0

    def entry(v: int) -> tuple[int, ...]:
        return tuple(sorted(slot[j] for j in now if _odd(sets[j], v)))

    def close(k: int) -> None:
        """The mean over the slots that no later place needs."""
        nonlocal size
        for j in [j for j in now if open_[j][1] == k]:
            now.remove(j)
            if slot[j] == size - 1:
                out.append(("drop", odd[j]))
                size -= 1
                used = {slot[i] for i in now}
                while size and size - 1 not in used:
                    # a slot that is free, too: it has the name of its next use, or none
                    if out_name(out, size - 1, begun) != 0:
                        break
                    out.append(("cut",))
                    size -= 1
            else:
                out.append(("next", slot[j], next_name(slot[j]), odd[j]))

    close(-1)
    groups_ = [*groups.values()]
    for k, i in enumerate(order):
        for j in [j for j in open_ if open_[j][0] == k]:
            while size <= slot[j]:
                out.append(("grow", next_name(size)))
                size += 1
        for j in [j for j in open_ if open_[j][0] == k]:
            assert waiting[slot[j]].pop(0) == j
            now.append(j)
        gens = _light(_basis(v for v, _ in first[i]), entry)
        places = [
            tuple((share, _product(flips, gens)) for flips, share in rows[r]) for r in groups_[i]
        ]
        for start in range(0, len(places), together):
            some = tuple(places[start : start + together])
            factor = Fraction(1)
            for place in some:
                hit = {_hits(place, x) for x in range(1, 1 << len(gens))}
                if len(hit) > 1:
                    raise Unsupported(
                        "the products of the errors at a place are not equally likely"
                    )
                factor *= 1 - Fraction(2 * hit.pop(), table.denominator)
            if not 0 <= factor < 1:
                raise Unsupported("an error is more likely than not")
            number = math.floor(factor * (1 << BITS))
            out.append(("times", number, tuple(entry(g) for g in gens), some))
        close(k)
    assert size == 0 and not now
    return Plan(out, len(taken), [r for i in order for r in groups_[i]], begun, back)


def out_name(steps: list[Step], k: int, begun: Sequence[int] = ()) -> int:
    """The name of the slot `k` after these steps."""
    size, names = len(begun), dict(enumerate(begun))
    for step in steps:
        if step[0] == "grow":
            names[size] = step[1]
            size += 1
        elif step[0] == "next":
            names[step[1]] = step[2]
        elif step[0] in ("drop", "cut"):
            size -= 1
    return names[k]


def _sum(steps: list[Step]) -> float:
    """The same sum with floating-point numbers."""
    entries, size = np.ones(1), 0
    index = np.arange(1, dtype=np.uint32)
    for step in steps:
        if step[0] == "grow":
            entries, size = np.concatenate([entries, entries]), size + 1
        elif step[0] == "drop":
            size -= 1
            entries = (entries[: 1 << size] + entries[1 << size :]) / 2
        elif step[0] == "cut":
            size -= 1
            entries = entries[: 1 << size]
        elif step[0] == "next":
            if len(index) != len(entries):
                index = np.arange(1 << size, dtype=np.uint32)
            entries = (entries + entries[index ^ (1 << step[1])]) / 2
        else:
            if len(index) != len(entries):
                index = np.arange(1 << size, dtype=np.uint32)
            some = np.zeros(1 << size, dtype=bool)
            for g in step[2]:
                one = np.zeros(1 << size, dtype=np.uint32)
                for b in g:
                    one ^= index >> b
                some |= (one & 1).astype(bool)
            entries = np.where(some, entries * (step[1] / (1 << BITS)), entries)
    return float(entries[0])


def _work(step: Step, size: int, width: int = WIDTH) -> int:
    """How many bytes the numbers of a step have, if an entry has so many bits."""
    many = {"grow": 3, "drop": 4, "cut": 1, "next": 9}.get(step[0]) or 6 + sum(
        1.5 * len(g) for g in step[2]
    )
    return int(many * (width << size) / 8)


def _parts(steps: list[Step], width: int = WIDTH, size: int = 0) -> Iterator[tuple[Step, ...]]:
    now: list[Step] = []
    work = 0
    for step in steps:
        size += {"grow": 1, "drop": -1, "cut": -1}.get(step[0], 0)
        cost = _work(step, size, width)
        if now and work + cost > PART:
            yield tuple(now)
            now, work = [], 0
        now.append(step)
        work += cost
    yield tuple(now)


def only_detectors(table: Table) -> Table:
    """The same circuit without its observable."""
    every = (1 << table.detectors) - 1
    rows = tuple(tuple((flips & every, share) for flips, share in row) for row in table.rows)
    return Table(table.denominator, table.detectors, rows)


def kept_share(table: Table, digits: int = 10) -> Spectrum:
    """The steps and both ends, with so many digits. What the errors do to the observable does not matter, and the steps are about the detectors alone."""
    table = only_detectors(table)
    plan = _steps(table)
    steps, slots, order = plan.steps, plan.slots, plan.order
    if slots > MOST:
        raise Unsupported(
            f"{slots} sets of detectors are open at a time, and at most {MOST} are practical"
        )
    value, unit = Fraction(_sum(steps)), 10**digits
    lost = Fraction(2 * len(steps) + 2, 1 << BITS) + Fraction(1, 10**13)
    ends = (
        Fraction(math.floor((value - lost) * unit), unit),
        Fraction(math.ceil((value + lost) * unit), unit),
    )
    # Lean lists the places in the order of time, sorted by the last detector that they flip
    rows = [row for row in map(_row, table.rows) if row]
    lasts = [max(flips for flips, _ in row).bit_length() for row in rows]
    place = {r: k for k, r in enumerate(sorted(range(len(rows)), key=lasts.__getitem__))}
    return Spectrum(tuple(_parts(steps)), _deals([place[r] for r in order]), slots, ends)


def _text(x) -> str:
    return "[" + ", ".join(map(_text, x)) + "]" if isinstance(x, (tuple, list)) else str(x)


def step_text(step: Step) -> str:
    """A step as a term of the type ``LogicalQ.Noise.Spectrum.Step``."""
    if step[0] != "times":
        return " ".join([f".{step[0]}", *map(_text, step[1:])])
    places = [
        "[" + ", ".join(f"({share}, {_text(some)})" for share, some in place) + "]"
        for place in step[3]
    ]
    return f".times {step[1]} {_text(step[2])} [{', '.join(places)}]"
