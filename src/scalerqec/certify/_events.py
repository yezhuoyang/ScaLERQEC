"""How likely an event is, for every p: an event about some of the outputs, while all others are 0.

The probability is the sum over all sets of outputs of a product over the places of errors, times a sign for each way in which
the event happens. ``_spectrum`` sums the products for the event "no output is flipped". Here the table begins with the signs of the event,
with one slot for each output that the event is about, and the steps are the same. Lean does it in the same way (verified/prob/LogicalQ/AnyEvent.lean).

At each of ``n`` places something happens with the probability p, and its errors have the shares 1/S, 2/S, … of it. The result is

    N₀·(1 − p)ⁿ + N₁·(p/S)·(1 − p)ⁿ⁻¹ + N₂·(p/S)²·(1 − p)ⁿ⁻² + …

The numbers N are the digits of one long number, which the steps find with x = −2^b. Nothing here is trusted: the kernel does the steps again.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from ._kept import _basis, _dual, _functionals, _odd, _order, _row
from ._model import Unsupported
from ._spectrum import PART, Step, _deals, _hits, _light, _product, _reduced, _work

Row = tuple[tuple[int, int], ...]
"""The errors at a place: what each one flips, and its share."""
MOST = 18
"""So many slots are practical here, as the entries are long."""


@dataclass(frozen=True)
class Event:
    """The steps for an event, and its first numbers N."""

    outputs: int
    about: tuple[int, ...]
    """The outputs that the event is about, in the order of the bits that it gets."""
    share: int
    """S: the shares at each place have this sum."""
    places: tuple[Row, ...]
    numbers: tuple[int, ...]
    parts: tuple[tuple[Step, ...], ...]
    deals: tuple[int, ...]
    slots: int
    digit: int
    """b: a digit has so many bits."""
    modulus: int
    width: int

    @property
    def rest(self) -> int:
        """C: all other terms are together at most C·p^m, where m is the number of the numbers N."""
        return math.comb(len(self.places), len(self.numbers))


def _spans(rows: Sequence[Row], order: Sequence[int], bits: int, about: Sequence[int]):
    """Sets of outputs, and from where to where each one is open. The first ones are open from the beginning: one for each output in ``about``, and
    this output is in no other set.
    """
    others = [b for b in range(bits) if b not in about]
    vectors, at = [], []
    for k, i in enumerate(order):
        for v in _basis(flips for flips, _ in rows[i]):
            vectors.append(v)
            at.append(k)
    small = [sum((v >> b & 1) << i for i, b in enumerate(others)) for v in vectors]
    found, span = _functionals(small, len(others))
    sets = [sum((f >> i & 1) << b for i, b in enumerate(others)) for f in found]
    last = {a[1]: f for f, a in zip(sets, span, strict=True) if a is not None}
    first: list[int] = []
    spans: list[tuple[int, int] | None] = []
    for b in about:
        f = 1 << b
        while True:
            end = max((i for i, v in enumerate(vectors) if _odd(f, v)), default=None)
            if end is None or end not in last:
                break
            f ^= last[end]
        first.append(f)
        spans.append((-1, -1 if end is None else at[end]))
    spans += [None if a is None else (at[a[0]], at[a[1]]) for a in span]
    return [*first, *sets], spans


def _cost(spans, count: int) -> float:
    return sum(2.0 ** sum(a is not None and a[0] <= k <= a[1] for a in spans) for k in range(count))


def _steps(
    rows: Sequence[Row], bits: int, about: Sequence[int]
) -> tuple[list[Step], int, list[int]]:
    """The steps, the number of slots, and the order of the places, as in ``_spectrum``. In the beginning there is one slot for each output in ``about``."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(_reduced(row), []).append(i)
    first = [rows[some[0]] for some in groups.values()]
    count = len(first)
    ways = [_order(first, bits), list(range(count))]
    ways += [way[::-1] for way in ways]
    order = min(ways, key=lambda way: _cost(_spans(first, way, bits, about)[1], count))
    sets, spans = _spans(first, order, bits, about)
    names = _dual(sets)
    open_ = {j: a for j, a in enumerate(spans) if a is not None}
    taken = [[j] for j in range(len(about))]
    slot = {j: j for j in range(len(about))}
    for j in sorted(open_, key=lambda j: (open_[j][0] - open_[j][1], j)):
        if j in slot:
            continue
        free = (
            all(open_[i][1] < open_[j][0] or open_[i][0] > open_[j][1] for i in some)
            for some in taken
        )
        k = next((k for k, yes in enumerate(free) if yes), len(taken))
        if k == len(taken):
            taken.append([])
        taken[k].append(j)
        slot[j] = k
    if len(taken) > MOST:
        raise Unsupported(
            f"{len(taken)} sets of outputs are open at a time, and at most {MOST} are practical"
        )
    odd = {j: tuple(b for b in range(bits) if sets[j] >> b & 1) for j in open_}
    waiting = [sorted(some, key=lambda j: open_[j]) for some in taken]
    out: list[Step] = []
    size = len(about)
    now: list[int] = [waiting[k].pop(0) for k in range(size)]
    held = [names[j] for j in now]  # the name of each slot

    def next_name(k: int) -> int:
        return names[waiting[k][0]] if waiting[k] else 0

    def entry(v: int) -> tuple[int, ...]:
        return tuple(sorted(slot[j] for j in now if _odd(sets[j], v)))

    def close(at: int) -> None:
        nonlocal size
        for j in [j for j in now if open_[j][1] == at]:
            now.remove(j)
            if slot[j] == size - 1:
                out.append(("drop", odd[j]))
                size -= 1
                held.pop()
                used = {slot[i] for i in now}
                while size and size - 1 not in used and held[size - 1] == 0:
                    out.append(("cut",))
                    size -= 1
                    held.pop()
            else:
                name = next_name(slot[j])
                out.append(("next", slot[j], name, odd[j]))
                held[slot[j]] = name

    close(-1)
    for k, i in enumerate(order):
        opening = [j for j in open_ if open_[j][0] == k]
        for j in opening:
            while size <= slot[j]:
                held.append(next_name(size))
                out.append(("grow", held[-1]))
                size += 1
        for j in opening:
            assert waiting[slot[j]].pop(0) == j
            now.append(j)
        gens = _light(_basis(v for v, _ in first[i]), entry)
        places = [
            tuple((share, _product(flips, gens)) for flips, share in rows[r])
            for r in [*groups.values()][i]
        ]
        for place in places:
            if len({_hits(place, x) for x in range(1, 1 << len(gens))}) > 1:
                raise Unsupported("the products of the errors at a place are not equally likely")
        for place in places:  # one factor for each step
            out.append(("times", 0, tuple(entry(g) for g in gens), (place,)))
        close(k)
    assert size == 0 and not now
    return out, len(taken), [r for i in order for r in [*groups.values()][i]]


def _parts(steps: list[Step], width: int, size: int) -> Iterator[tuple[Step, ...]]:
    """Parts of the steps whose numbers fit in memory together, where ``size`` slots are open in the beginning."""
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


def _run(steps: list[Step], table: list[int], base: int, modulus: int) -> int:
    """The steps with x = −base, modulo 2^modulus. A mean is a sum here."""
    cut = (1 << modulus) - 1
    for step in steps:
        if step[0] == "grow":
            table = table + table
        elif step[0] == "drop":
            half = len(table) // 2
            table = [a + b & cut for a, b in zip(table[:half], table[half:], strict=True)]
        elif step[0] == "cut":
            table = table[: len(table) // 2]
        elif step[0] == "next":
            table = [a + table[u ^ 1 << step[1]] & cut for u, a in enumerate(table)]
        else:
            factor = math.prod(1 + 2 * _hits(place, 1) * base for place in step[3])
            masks = [sum(1 << b for b in g) for g in step[2]]
            table = [
                a * factor & cut if any((u & m).bit_count() & 1 for m in masks) else a
                for u, a in enumerate(table)
            ]
    (last,) = table
    return last


def _signs(happens: Callable[[int], bool], size: int) -> list[int]:
    """`Σ_y (−1)^{u·y}` over all y with the event"""
    table = [int(happens(y)) for y in range(1 << size)]
    for j in range(size):
        for u in range(1 << size):
            if not u >> j & 1:
                a, b = table[u], table[u | 1 << j]
                table[u], table[u | 1 << j] = a + b, a - b
    return table


def event(
    rows: Sequence[Row],
    outputs: int,
    about: Sequence[int],
    happens: Callable[[int], bool],
    count: int = 8,
) -> Event:
    """The first ``count`` numbers of an event, and the steps that find them.

    Args:
        rows: The errors at each place, with their shares. All places have the same sum of shares: what is left for no error is in it, with flips = 0.
        outputs: So many outputs there are.
        about: The event is about these outputs, and all others are 0.
        happens: Whether it happens, for the bits of ``about`` as a number.
    """
    (share,) = {sum(k for _, k in row) for row in rows}
    seen = [row for row in map(_row, rows) if row]
    steps, slots, order = _steps(seen, outputs, about)
    n = len(rows)
    digit = max(math.comb(n, k) * share**k for k in range(count)).bit_length()
    halves = sum(step[0] in ("drop", "next") for step in steps)
    modulus = halves + digit * count
    base = 1 << digit
    signs = _signs(happens, len(about))
    left = _run(steps, [a % (1 << modulus) for a in signs], base, modulus)
    if left % (1 << halves):
        raise AssertionError("the steps do not end in one entry")
    left >>= halves
    top, q, numbers = base**count, share * base + 1, []
    for k in range(count):
        power = pow(q, n - k, top)
        number = left // base**k * pow(power, -1, top) * (-1) ** k % base
        numbers.append(number)
        left = (left - number * (-base) ** k * power) % top
    if any(number > math.comb(n, k) * share**k for k, number in enumerate(numbers)):
        raise AssertionError("a number is larger than possible")
    room = max(
        math.prod(1 + 2 * _hits(place, 1) * base for place in step[3]).bit_length()
        for step in steps
        if step[0] == "times"
    )
    width = modulus + room + 1
    return Event(
        outputs,
        tuple(about),
        share,
        tuple(rows),
        tuple(numbers),
        tuple(_parts(steps, width, len(about))),
        _deals(order),
        slots,
        digit,
        modulus,
        width,
    )
