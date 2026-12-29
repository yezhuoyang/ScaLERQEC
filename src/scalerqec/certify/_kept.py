"""The rate of an experiment that keeps a shot only if no detector fires.

There is no decoder. The rate is the probability that the observable is flipped and no detector fires,
divided by the probability that no detector fires. Lean adds up both over all errors, one place after
the other, in a table whose entries say how likely it is that the errors so far flip one set of
results (``LerProof.Kept``). A set of results needs a bit of the table only from the first place that
flips it to the last one. This module chooses these sets and the order of the places, so that few bits
are open at a time, and does the same sums to know the numbers. Nothing of it is trusted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import stim

from ._model import Unsupported, denominator, noisy_operations, read_circuit

BITS = 80
"""Probabilities have so many bits after the point."""
MOST = 15
"""So many bits of the table are practical. 13 need 15 seconds in the kernel."""
_WIDTH = 200  # so many ways are followed in the search for an order

Row = tuple[tuple[int, int], ...]
"""The errors at one place, of which at most one occurs: what each of them flips, and its share."""


@dataclass(frozen=True)
class Table:
    """What the errors of a circuit flip: the detectors are the lowest bits, the observable is the next one."""

    denominator: int
    detectors: int
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Kept:
    """Two ends for the probability that a shot is kept, and two for the rate of the shots that are kept."""

    kept: tuple[Fraction, Fraction]
    rate: tuple[Fraction, Fraction]
    steps: tuple[tuple, ...]
    slots: int
    width: int
    flipped: int
    """The entry of the table for the observable alone."""


def table_of(circuit: stim.Circuit) -> Table:
    """The table of a circuit with one observable."""
    if circuit.num_observables != 1:
        raise Unsupported(f"{circuit.num_observables} observables instead of one")
    program, den = read_circuit(circuit), denominator(circuit)
    names = [1 << i for i in range(circuit.num_detectors + 1)]
    places = [
        tuple((flips, int(p * den)) for p, flips in op) for op in noisy_operations(program, names)
    ]
    return Table(den, circuit.num_detectors, tuple(places[::-1]))


def _odd(a: int, b: int) -> bool:
    return (a & b).bit_count() % 2 == 1


def _basis(vectors) -> list[int]:
    out: list[int] = []
    for v in vectors:
        for b in out:
            v = min(v, v ^ b)
        if v:
            out.append(v)
    return out


def _inside(vectors, basis: list[int]) -> bool:
    return len(_basis([*basis, *vectors])) == len(basis)


def _row(row: Row) -> Row:
    """The row as Lean lists it: from the last error to the first, each set once, without the empty one."""
    shares: dict[int, int] = {}
    for flips, share in reversed(row):
        if flips:
            shares[flips] = shares.get(flips, 0) + share
    return tuple(shares.items())


def _order(rows: list[Row], detectors: int, begun: int = 0) -> list[int]:
    """An order of the rows: detector after detector, each with all rows that flip it. Those in `begun` are open from the start."""
    union = [0] * len(rows)
    for i, row in enumerate(rows):
        for flips, _ in row:
            union[i] |= flips
    kinds: dict[int, int] = {}
    for flips, row in zip(union, rows, strict=True):
        kinds[flips] = kinds.get(flips, 0) + len(row)
    used = begun
    for flips in kinds:
        used |= flips
    names = [d for d in range(detectors) if used >> d & 1]
    about = {d: [(flips, many) for flips, many in kinds.items() if flips >> d & 1] for d in names}
    ways: dict[int, tuple[float, int, tuple[int, ...]]] = {0: (0.0, begun, ())}
    for _ in names:
        longer: dict[int, tuple[float, int, tuple[int, ...]]] = {}
        for done, (cost, seen, path) in ways.items():
            for d in names:
                if done >> d & 1:
                    continue
                price, now = cost, seen
                for flips, many in about[d]:
                    if not flips & done:
                        now |= flips
                        price += many * 2.0 ** (now & ~done).bit_count()
                key = done | 1 << d
                if key not in longer or price < longer[key][0]:
                    longer[key] = (price, now, (*path, d))
        ways = dict(sorted(longer.items(), key=lambda way: way[1][0])[:_WIDTH])
    ((_, _, path),) = ways.values()
    place = {d: k for k, d in enumerate(path)}
    first = [
        min((place[d] for d in names if flips >> d & 1), default=len(names)) for flips in union
    ]
    spans = [_basis(flips for flips, _ in row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: (first[i], len(spans[i]), i))
    # a row waits for a larger one that needs the same bits anyway
    large: list[int] = []
    home: dict[int, int] = {}
    for i in sorted(order, key=lambda i: -len(spans[i])):
        home[i] = next((j for j in large if _inside(spans[i], spans[j])), i)
        if home[i] == i:
            large.append(i)
    at = {i: k for k, i in enumerate(order)}
    return sorted(order, key=lambda i: (at[home[i]], len(spans[i]), i))


def _functionals(vectors: list[int], bits: int) -> tuple[list[int], list[tuple[int, int] | None]]:
    """Independent sets of results, and the first and the last vector that shares an odd number with each.

    No two have the same first one, and no two the same last one. So as few as possible are open anywhere.
    """

    def ends(f: int) -> tuple[int, int] | None:
        at = [i for i, v in enumerate(vectors) if _odd(f, v)]
        return (at[0], at[-1]) if at else None

    sets = [1 << i for i in range(bits)]
    span = [ends(f) for f in sets]
    changed = True
    while changed:
        changed = False
        for side in (0, 1):
            holder: dict[int, int] = {}
            for i in range(bits):
                while (a := span[i]) is not None:
                    j = holder.setdefault(a[side], i)
                    b = span[j]
                    if j == i or b is None:
                        break
                    if a[1] - a[0] < b[1] - b[0]:
                        holder[a[side]], i, j = i, j, i
                    sets[i] ^= sets[j]
                    span[i] = ends(sets[i])
                    changed = True
    return sets, span


def _dual(sets: list[int]) -> list[int]:
    """The vectors ``a`` such that ``a[j]`` shares an odd number with ``sets[i]`` if and only if ``i = j``."""
    n = len(sets)
    rows = [(f, 1 << i) for i, f in enumerate(sets)]
    for c in range(n):
        p = next(i for i in range(c, n) if rows[i][0] >> c & 1)
        rows[c], rows[p] = rows[p], rows[c]
        for i in range(n):
            if i != c and rows[i][0] >> c & 1:
                rows[i] = (rows[i][0] ^ rows[c][0], rows[i][1] ^ rows[c][1])
    return [sum((rows[c][1] >> j & 1) << c for c in range(n)) for j in range(n)]


def _steps(table: Table) -> tuple[list[tuple], int, int]:
    """The steps without their shifts, the number of slots, and the entry for the observable."""
    rows, bits = [_row(row) for row in table.rows], table.detectors + 1
    rows = [row for row in rows if row]
    order, vectors, at = _order(rows, table.detectors), [], []
    for k, i in enumerate(order):
        for v in _basis(flips for flips, _ in rows[i]):
            vectors.append(v)
            at.append(k)
    vectors.append(1 << table.detectors)
    at.append(len(order))
    sets, span = _functionals(vectors, bits)
    names = _dual(sets)
    open_ = {j: (at[a[0]], at[a[1]]) for j, a in enumerate(span) if a is not None}
    # those that are open for long get the low slots
    taken: list[list[int]] = []
    slot: dict[int, int] = {}
    for j in sorted(open_, key=lambda j: (open_[j][0] - open_[j][1], j)):
        apart = (
            all(open_[i][1] < open_[j][0] or open_[i][0] > open_[j][1] for i in others)
            for others in taken
        )
        k = next((k for k, free in enumerate(apart) if free), len(taken))
        if k == len(taken):
            taken.append([])
        taken[k].append(j)
        slot[j] = k
    slots = [0] * len(taken)
    out: list[tuple] = []
    now: list[int] = []

    def entry(flips: int) -> int:
        return sum(1 << slot[j] for j in now if _odd(sets[j], flips))

    for k in range(len(order) + 1):
        for j in [j for j in open_ if open_[j][0] == k]:
            now.append(j)
            slots[slot[j]] = names[j]
            odd = tuple(b for b in range(bits) if sets[j] >> b & 1)
            out.append(("enter", slot[j], names[j], odd, tuple(slots)))
        if k == len(order):
            break
        row = rows[order[k]]
        common = math.gcd(table.denominator, *(share for _, share in row))
        kind = tuple((share // common, entry(flips)) for flips, share in row)
        out.append(("errors", table.denominator // common, common, kind))
        for j in [j for j in now if open_[j][1] == k]:
            now.remove(j)
            slots[slot[j]] = 0
            out.append(("leave", slot[j], tuple(slots)))
    return out, len(taken), entry(1 << table.detectors)


def kept_rate(table: Table, digits: int = 10) -> Kept:
    """Do the sums of Lean, with whole numbers that are rounded down, and count what is lost."""
    plan, slots, flipped = _steps(table)
    if slots > MOST:
        raise Unsupported(
            f"{slots} sets of detectors are open at a time, and at most {MOST} are practical"
        )
    scale, shift, bound, lost, width = 1 << BITS, 0, 1 << BITS, 0, BITS + 1
    entries, steps = {0: 1 << BITS}, []
    for step in plan:
        if step[0] == "leave":
            entries = {u: a for u, a in entries.items() if not u >> step[1] & 1}
        elif step[0] == "errors":
            _, den, common, kind = step
            r = den.bit_length()
            if scale * den >> (shift + r - 1) <= 1 << BITS:
                r -= 1  # so the scale stays between a half and one
            rest = den - sum(share for share, _ in kind)
            new: dict[int, int] = {}
            for u, a in entries.items():
                new[u] = new.get(u, 0) + rest * a
                for share, flips in kind:
                    new[u ^ flips] = new.get(u ^ flips, 0) + share * a
            entries = {u: a >> r for u, a in new.items()}
            width = max(width, (bound * den).bit_length() + 1)
            scale, shift, bound, lost = (
                scale * den,
                shift + r,
                bound * den >> r,
                (lost * den >> r) + 2,
            )
            step = ("errors", den, common, r, kind)
        steps.append(step)
    none, one = entries.get(0, 0), entries.get(flipped, 0)
    unit = 1
    while one and one * unit < 10 ** (digits - 1) * (none + one):
        unit *= 10
    low, high = one * unit // (none + lost + one), -(-(one + lost) * unit // (none + one + lost))
    few = ((none + one) * unit << shift) // scale
    many = -(-((none + one + 2 * lost) * unit << shift) // scale)
    ends = (Fraction(few, unit), Fraction(many, unit)), (Fraction(low, unit), Fraction(high, unit))
    return Kept(*ends, tuple(steps), slots, width, flipped)


def _list(items) -> str:
    return "[" + ", ".join(map(str, items)) + "]"


def steps_text(kept: Kept) -> str:
    """The steps as a term of the type ``List LerProof.Kept.Step``."""
    lines = []
    for name, *numbers in kept.steps:
        words = (_list(x) if isinstance(x, tuple) else str(x) for x in numbers)
        lines.append(" ".join([f".{name}", *words]))
    return "[" + ",\n  ".join(lines) + "]"


def theorem_text(kept: Kept, name: str, circuit: str, steps: str) -> str:
    """The theorem about ``circuit``, whose steps are the definition ``steps``."""
    unit = math.lcm(*(x.denominator for x in (*kept.kept, *kept.rate)))
    ends = [int(x * unit) for x in (*kept.kept, *kept.rate)]
    said = " ".join(f"({x} / {unit})" for x in ends)
    return (
        f"theorem {name} : LerProof.Kept.Rate {circuit} {said} :=\n"
        f"  LerProof.Kept.ok_sound (w := {kept.width}) (n := {kept.slots}) (s := {BITS}) (steps := {steps})"
        f" (u := {kept.flipped}) (by decide +kernel)\n"
    )
