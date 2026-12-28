"""Lower bounds on the logical error rate that hold for every decoder.

A *line* is a list of sets of detectors, its slots, which together flip nothing but the observable:
a logical operator, cut into the steps that single faults can do. For each slot some noisy
operations are listed, with those of their faults that flip exactly the set of the slot. If the
listed faults occur in more than half of the slots of a line, and nothing else happens in its
operations, then the same detectors fire as for the faults in the other slots, but the observable
differs. A decoder sees the detectors only, so it is wrong in one of the two cases, and the less
likely case is a lower bound for its failures. Lines that share no operation add up.

:func:`find` chooses the lines, :func:`text` writes them as a certificate for the Lean command
``circuit_floor``, and :func:`prove` has Lean check it. A *slab* (:func:`find_slab`) is the same
idea for all shortest logical operators in the faults of one round at once: it lists every set of
more than half of the steps of any of them, each set at most once, and is much larger than what
lines give when the distance is large. The slabs of all rounds (:func:`find_slabs`) add up.
:func:`best` takes the best of the three. The kernel repeats the pass through the circuit and the
sums, so a wrong certificate is refused. :func:`best_decoder` computes the exact optimum for tiny
circuits, to compare.

A matching decoder reads only the detectors in the part of its graph that the observable crosses,
the *strip* (:func:`strip_detectors`). With ``keep`` set to these detectors, all of the above is
done for the circuit in which the other detectors never fire. The result is a floor for the decoders
of the given circuit that read only these detectors. It is larger than the floor for all decoders,
because faults that differ in the other detectors alone then count as the same step.
"""

from __future__ import annotations

import heapq
import math
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import stim

from . import lean
from .model import Program, Unsupported, circuit_text, error_model, matching_graph, read_circuit

if TYPE_CHECKING:
    from .runs import Runs

_SILENT = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}


def _places(number: str) -> int:
    body, _, exponent = number.strip().lower().partition("e")
    return max(0, len(body.partition(".")[2]) - int(exponent or 0))


def denominator(circuit: stim.Circuit) -> int:
    """The common denominator ``15 * 10**k`` that Lean's reader gives to all probabilities of the
    circuit.
    """
    k = 0
    for line in circuit_text(circuit).splitlines():
        found = re.match(r"\s*(\w+)\(([^)]*)\)", line)
        if found and found.group(1).upper() not in _SILENT:
            k = max([k, *(_places(a) for a in found.group(2).split(","))])
    return 15 * 10**k


def fault_effects(program: Program) -> list[list[tuple[Fraction, int]]]:
    """For each noisy operation, in the order of the circuit, the probability and the effect of each
    of its faults.

    The effect is a number with bit ``d`` for detector ``d`` and the bits above for the observables.
    """
    record = [0] * program.results
    for d, members in enumerate(program.detectors + program.observables):
        for i in members:
            record[i] ^= 1 << d
    qubits = 1
    for op in program.ops:
        touched = (
            [q for f in op[1] for q in (*f.x, *f.z)]
            if op[0] == "noise"
            else op[1 : 2 if op[0] == "M" else 3]
        )
        qubits = max([qubits, *(q + 1 for q in touched)])
    x, z = [0] * qubits, [0] * qubits
    out = []
    for op in reversed(program.ops):
        kind = op[0]
        if kind == "noise":
            faults = []
            for f in op[1]:
                e = 0
                for q in f.x:
                    e ^= x[q]
                for q in f.z:
                    e ^= z[q]
                for i in f.m:
                    e ^= record[i]
                faults.append((f.p, e))
            out.append(faults)
        elif kind == "H":
            x[op[1]], z[op[1]] = z[op[1]], x[op[1]]
        elif kind == "S":
            x[op[1]] ^= z[op[1]]
        elif kind == "CX":
            x[op[1]] ^= x[op[2]]
            z[op[2]] ^= z[op[1]]
        elif kind == "CZ":
            x[op[1]], x[op[2]] = x[op[1]] ^ z[op[2]], x[op[2]] ^ z[op[1]]
        elif kind == "R":
            x[op[1]] = z[op[1]] = 0
        else:
            x[op[1]] ^= record[op[2]]
    out.reverse()
    return out


@dataclass
class Line:
    """A logical operator in steps. Slot ``r`` flips ``names[r]``; ``ops[r]`` gives for each of its
    noisy operations the mask of the listed faults, ``q[r]`` is the numerator of the listed faults,
    and ``m[r]`` that of all faults of these operations.
    """

    names: list[int]
    ops: list[dict[int, int]]
    q: list[int]
    m: list[int]
    h: int = 0
    cap: int = 0
    low: int = 0
    floor: int = 0
    """The numerator of the floor of this line, over ``den ** (2 * n)``."""
    mass: int = 0
    """The numerator of the probability that the line is in one of the listed patterns, at most,
    over ``den ** n``.
    """


def _symmetric(den: int, xs: list[int]) -> list[int]:
    """Entry ``j`` is the sum over all choices of ``j`` of the numbers of their products, times
    ``den`` for each other one.
    """
    c = [1]
    for v in xs:
        c = [den * a + v * b for a, b in zip([*c, 0], [0, *c])]
    return c


def settle(den: int, line: Line) -> None:
    """Choose ``h``, ``cap`` and ``low`` of a line, and compute its floor and its mass as the kernel
    does.
    """
    n = len(line.q)
    h = n // 2 + 1
    low, top = min(line.q), max(line.q)

    def dominated(cap: int) -> bool:
        return cap**h * den ** (n - h) <= low ** (n - h) * den**h

    a, b = low, top  # the largest cap with `dominated`; it holds for `low`
    while a < b:
        mid = (a + b + 1) // 2
        a, b = (mid, b) if dominated(mid) else (a, mid - 1)
    line.h, line.cap, line.low = h, a, low
    quiet = math.prod(den - m for m in line.m)
    line.floor = (
        quiet * _symmetric(den, [min(v, a) for v in line.q])[h]
        if low > 0 and max(line.m) <= den
        else 0
    )
    whole = _symmetric(den, line.q)
    line.mass = whole[h] + whole[n - h]


@dataclass
class Floor:
    """A certificate for a lower bound: the lines, and the claim ``x / y``."""

    den: int
    detectors: int
    lines: list[Line] = field(default_factory=list)
    x: int = 0
    y: int = 1
    keep: list[int] | None = None
    """If this is set, the certificate is about the decoders that read only these detectors."""

    @property
    def bound(self) -> Fraction:
        """The claim, which is the exact value rounded down to six digits."""
        return Fraction(self.x, self.y)

    @property
    def exact(self) -> Fraction:
        """What the lines give: the sum of their floors, times one minus the sum of their masses."""
        if not self.lines:
            return Fraction(0)
        width = max(len(t.q) for t in self.lines)
        one = self.den**width
        floors = sum(t.floor * self.den ** (2 * (width - len(t.q))) for t in self.lines)
        masses = sum(t.mass * self.den ** (width - len(t.q)) for t in self.lines)
        return Fraction(floors * max(0, one - masses), one**3)

    def claim(self) -> None:
        """Set ``x / y`` to the exact value, rounded down to six digits."""
        self.x, self.y = _rounded(self.exact)


def _rounded(value: Fraction) -> tuple[int, int]:
    """``value`` rounded down to six digits, as a fraction with a power of ten below."""
    if value <= 0:
        return 0, 1
    places = 0
    while value * 10**places < 100000:
        places += 1
    return int(value * 10**places), 10**places


def _graph_like(effect: int, detectors: int) -> bool:
    return effect != 0 and (effect & ((1 << detectors) - 1)).bit_count() <= 2


@dataclass
class _Faults:
    """The faults of a circuit that flip one or two detectors, as a graph: its nodes are the
    detectors and the boundary.
    """

    den: int
    count: int
    effects: list[list[tuple[Fraction, int]]]
    share: list[dict[int, int]]
    """For each noisy operation, the numerator of its faults with each graph-like effect."""
    whole: list[int]
    """The numerator of all faults of each noisy operation."""
    mass: dict[int, int]
    givers: dict[int, list[int]]
    ends: dict[int, tuple[int, int, int]]
    """The two nodes of an effect, and whether it flips the observable."""
    near: list[list[int]]


def strip_detectors(circuit: stim.Circuit) -> list[int]:
    """The detectors that a matching decoder for the circuit reads: those in the part of
    PyMatching's graph that the observable crosses.

    Raises:
        Unsupported: if there is no such graph, or if the observable crosses more than one of its
            parts.
    """
    from .chain import find_strip  # which needs this module's neighbours only

    model, _ = error_model(circuit)
    return sorted(find_strip(matching_graph(model)).detectors)


def _faults(circuit: stim.Circuit, keep: list[int] | None = None) -> _Faults:
    program = read_circuit(circuit)
    if len(program.observables) != 1:
        raise Unsupported("a floor needs a circuit with exactly one observable")
    if keep is not None:
        _keep_only(program, keep)
    den = denominator(circuit)
    count = len(program.detectors)
    out = _Faults(
        den, count, fault_effects(program), [], [], {}, {}, {}, [[] for _ in range(count + 1)]
    )
    for j, faults in enumerate(out.effects):
        mine: dict[int, int] = {}
        total = 0
        for p, e in faults:
            share = p * den
            if share.denominator != 1:
                raise Unsupported(f"the denominator {den} does not fit the probability {p}")
            total += int(share)
            if _graph_like(e, count):
                mine[e] = mine.get(e, 0) + int(share)
        out.share.append(mine)
        out.whole.append(total)
        for e, mass in mine.items():
            out.mass[e] = out.mass.get(e, 0) + mass
            out.givers.setdefault(e, []).append(j)
    for e in out.mass:
        dets = e & ((1 << count) - 1)
        u = (dets & -dets).bit_length() - 1 if dets else count
        rest = dets & (dets - 1)
        v = rest.bit_length() - 1 if rest else count
        out.ends[e] = (u, v, e >> count)
        out.near[u].append(e)
        if v != u:
            out.near[v].append(e)
    return out


def _made(faults: _Faults, paths: list[list[int]]) -> Floor:
    """The lines for these paths. An operation with faults for several slots goes to one of them:
    first to the slot for which it has the largest share, and then to the slot where it adds most.
    """
    den = faults.den
    slot_of: dict[int, tuple[int, int]] = {}
    for t, path in enumerate(paths):
        for r, e in enumerate(path):
            slot_of.setdefault(e, (t, r))
    wanted = [(j, [e for e in mine if e in slot_of]) for j, mine in enumerate(faults.share)]
    wanted = [(j, es) for j, es in wanted if es]

    def build(score) -> Floor:
        lines = [
            Line(list(path), [{} for _ in path], [0] * len(path), [0] * len(path)) for path in paths
        ]
        for j, es in wanted:
            e = max(es, key=lambda e: (score(j, e), -e))
            t, r = slot_of[e]
            lines[t].ops[r][j] = sum(
                1 << i for i, (_, effect) in enumerate(faults.effects[j]) if effect == e
            )
            lines[t].q[r] += faults.share[j][e]
            lines[t].m[r] += faults.whole[j]
        out = Floor(den, faults.count, [t for t in lines if min(t.q) > 0])
        for line in out.lines:
            settle(den, line)
        return out

    first = build(lambda j, e: faults.share[j][e])
    value = {id(t): Fraction(t.floor, den ** (2 * len(t.q))) for t in first.lines}
    where = {e: (t, r) for t in first.lines for r, e in enumerate(t.names)}

    def gain(j: int, e: int) -> Fraction:
        if e not in where:
            return Fraction(0)
        t, r = where[e]
        return value[id(t)] * faults.share[j][e] / t.q[r]

    second = build(gain)
    out = max(first, second, key=lambda f: f.exact)
    # in the order of time, so that a stretch of the circuit refers to slots that are near each
    # other
    out.lines.sort(key=lambda t: min(min(ops, default=0) for ops in t.ops))
    _prune(out)
    out.claim()
    return out


def _greedy(faults: _Faults, most: int | None, least: float) -> list[list[int]]:
    """Each time the most likely path that flips the observable and no detector, among the
    operations that are still free.
    """
    mass = dict(faults.mass)
    free = [True] * len(faults.effects)
    paths: list[list[int]] = []
    floors = Fraction(0)
    while most is None or len(paths) < most:
        path = _lightest(faults.count, faults.near, faults.ends, mass, faults.den)
        if path is None:
            break
        line = Line(path, [], [], [])
        for e in path:
            ops = [j for j in faults.givers[e] if free[j]]
            for j in ops:
                free[j] = False
                for other, v in faults.share[j].items():
                    mass[other] -= v
            line.q.append(sum(faults.share[j][e] for j in ops))
            line.m.append(sum(faults.whole[j] for j in ops))
        settle(faults.den, line)
        scaled = Fraction(line.floor, faults.den ** (2 * len(path)))
        if scaled <= 0 or scaled < least * floors:
            break
        floors += scaled
        paths.append(path)
    return paths


def _shortest(
    faults: _Faults,
) -> tuple[int, list[tuple[int, tuple[int, int], tuple[int, int], int]]]:
    """All paths with the least number of effects that flip the observable and no detector, in one
    of the two directions.

    A node is a detector or the boundary, together with the parity of the observable so far. Returns
    the length of the paths and their steps ``(layer, from, to, effect)``; each effect is in one
    step.
    """
    count, ends, near = faults.count, faults.ends, faults.near
    start, goal = (count, 0), (count, 1)
    far = {start: 0}
    queue = [start]
    for s in queue:
        for e in near[s[0]]:
            a, b, flip = ends[e]
            t = (b if a == s[0] else a, s[1] ^ flip)
            if t not in far:
                far[t] = far[s] + 1
                queue.append(t)
    if goal not in far:
        return 0, []
    n = far[goal]
    steps = set()
    for e, (a, b, flip) in ends.items():
        for u, v in ((a, b), (b, a)):
            for parity in (0, 1):
                s, t = (u, parity), (v, parity ^ flip)
                # by symmetry, the goal is as far from `t` as the start is from `t` with the other
                # parity
                if (
                    far.get(s, n) + 1 == far.get(t, -1)
                    and far[t] + far.get((t[0], t[1] ^ 1), n + 1) == n
                    and s != goal
                    and t != start
                ):
                    steps.add((far[t], s, t, e))
    # the paths in the other direction use the same effects: keep one side
    group: dict[tuple[int, int], tuple[int, int]] = {}

    def root(x: tuple[int, int]) -> tuple[int, int]:
        while group.setdefault(x, x) != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    for k, s, t, _ in steps:
        if 1 < k < n:
            group[root(s)] = root(t)
    sides: dict[tuple[int, int], list] = {}
    for step in steps:
        k, s, t, _ = step
        sides.setdefault(root(t if k < n else s), []).append(step)
    if n == 1:
        sides = {start: sorted(steps)}
    best = max(sides.values(), key=lambda side: (len(side), -min(e for *_, e in side)))
    seen: set[int] = set()
    out = []
    for step in sorted(best):
        if step[3] not in seen:
            seen.add(step[3])
            out.append(step)
    return n, out


def _flow(faults: _Faults, most: int | None) -> list[list[list[int]]]:
    """Sets of paths that share no effect, of the least length, with the largest product of the
    masses of all their effects: a flow of least cost. Returns the set for one path, for two paths
    and so on, at growing steps.
    """
    _, steps = _shortest(faults)
    if not steps:
        return []
    start, goal = (faults.count, 0), (faults.count, 1)
    number: dict[tuple[int, int], int] = {start: 0, goal: 1}
    for _, s, t, _ in steps:
        number.setdefault(s, len(number))
        number.setdefault(t, len(number))
    scale = math.log(faults.den)
    # arc 2i goes forward, arc 2i + 1 back
    to: list[int] = []
    room: list[int] = []
    cost: list[float] = []
    out_of: list[list[int]] = [[] for _ in number]
    for _, s, t, e in steps:
        c = max(0.0, scale - math.log(faults.mass[e]))
        out_of[number[s]].append(len(to))
        to += [number[t], number[s]]
        room += [1, 0]
        cost += [c, -c]
        out_of[number[t]].append(len(to) - 1)
    potential = [0.0] * len(number)
    found: list[list[list[int]]] = []
    paths = 0
    check = 1
    while most is None or paths < most:
        dist = [math.inf] * len(number)
        back = [-1] * len(number)
        dist[0] = 0.0
        queue = [(0.0, 0)]
        while queue:
            d, u = heapq.heappop(queue)
            if d > dist[u]:
                continue
            for i in out_of[u]:
                if room[i]:
                    new = d + cost[i] + potential[u] - potential[to[i]]
                    if new < dist[to[i]] - 1e-12:
                        dist[to[i]] = new
                        back[to[i]] = i
                        heapq.heappush(queue, (new, to[i]))
        if back[1] < 0:
            break
        potential = [p + (d if d < math.inf else 0.0) for p, d in zip(potential, dist)]
        at = 1
        while at != 0:
            i = back[at]
            room[i] -= 1
            room[i ^ 1] += 1
            at = to[i ^ 1]
        paths += 1
        if paths == check:
            check = max(check + 1, check * 5 // 4)
            found.append(_split(steps, room, number))
    if not found or len(found[-1]) != paths:
        found.append(_split(steps, room, number))
    return found


def _split(steps: list, room: list[int], number: dict[tuple[int, int], int]) -> list[list[int]]:
    """The paths of a flow: the steps whose arc is used."""
    used: dict[int, list[tuple[int, int]]] = {}
    for i, (_, s, t, e) in enumerate(steps):
        if not room[2 * i]:
            used.setdefault(number[s], []).append((number[t], e))
    paths = []
    while used.get(0):
        at, path = 0, []
        while at != 1:
            at, e = used[at].pop()
            path.append(e)
        paths.append(path)
    return paths


def find(
    circuit: stim.Circuit,
    *,
    most: int | None = None,
    least: float = 1e-6,
    keep: list[int] | None = None,
) -> Floor:
    """Choose lines for a circuit with one observable.

    The faults that flip one or two detectors form a graph, and a line is a path in it that flips
    the observable and no detector. Two ways to choose paths are tried, and the better result is
    returned: a flow of least cost through the shortest such paths, which gives many paths that
    share no effect; and, greedily, each time the most likely path among the operations that are
    still free.

    Args:
        most: The largest number of lines.
        least: The greedy choice stops when a line adds less than this part of what the lines before
            it gave.
        keep: Only these detectors can fire: the floor is for the decoders that read no others.
    """
    faults = _faults(circuit, keep)
    tried = [_made(faults, _greedy(faults, most, least))]
    tried += [_made(faults, paths) for paths in _flow(faults, most)]
    out = max(tried, key=lambda f: f.exact)
    out.keep = None if keep is None else sorted(keep)
    return out


def _prune(out: Floor) -> None:
    """Leave out the weakest lines while this raises the bound, which is
    ``(sum of floors) * (1 - sum of masses)``.
    """
    best = out.exact
    while len(out.lines) > 1:
        den = out.den
        weakest = min(
            out.lines,
            key=lambda t: (
                Fraction(t.floor, den ** (2 * len(t.q)))
                / max(Fraction(t.mass, den ** len(t.q)), Fraction(1, 10**30))
            ),
        )
        rest = Floor(den, out.detectors, [t for t in out.lines if t is not weakest])
        if rest.exact <= best:
            break
        out.lines, best = rest.lines, rest.exact


def _lightest(
    count: int,
    near: list[list[int]],
    ends: dict[int, tuple[int, int, int]],
    mass: dict[int, int],
    den: int,
):
    """The most likely path from the boundary to the boundary that flips the observable, as the list
    of its effects.
    """
    start = (count, 0)
    cost = {start: 0.0}
    back: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    queue = [(0.0, count, 0)]
    scale = math.log(den)
    while queue:
        c, u, parity = heapq.heappop(queue)
        if c > cost.get((u, parity), math.inf):
            continue
        if u == count and parity == 1:
            path, at = [], (u, parity)
            while at != start:
                at, e = back[at]
                path.append(e)
            return path[::-1]
        for e in near[u]:
            v = mass[e]
            if v <= 0:
                continue
            a, b, flip = ends[e]
            to = (b if a == u else a, parity ^ flip)
            if a == b and not flip:
                continue
            # the masses of an effect add up over the operations and can exceed one: a cost is never
            # negative
            new = c + max(0.0, scale - math.log(v))
            if new < cost.get(to, math.inf):
                cost[to] = new
                back[to] = ((u, parity), e)
                heapq.heappush(queue, (new, *to))
    return None


@dataclass
class Slab:
    """A certificate for a lower bound from the faults of one round: a graph in layers, see
    :func:`find_slab`.

    Slot ``r`` is the arc number ``r`` of the layers, in their order. ``names``, ``ops``, ``q`` and
    ``m`` are as for a :class:`Line`. The nodes are numbered from the start, ``pots[v]`` is what a
    path from the start to node ``v`` flips, and ``reach[v]`` are the nodes behind ``v``. The
    numerators of the slots count up to ``theta`` only; ``cap`` and ``low`` are the numerators for
    the sums over the paths and for the least slot. The listed patterns have ``c`` or ``k`` slots
    on. ``value`` is the numerator, over ``den ** c``, of the sum over the sets of ``c`` arcs on a
    path.
    """

    den: int
    detectors: int
    names: list[int]
    ops: list[dict[int, int]]
    q: list[int]
    m: list[int]
    layers: list[list[tuple[int, int]]]
    pots: list[int]
    reach: list[list[int]]
    theta: int
    cap: int
    low: int
    c: int
    k: int
    value: int
    x: int = 0
    y: int = 1
    keep: list[int] | None = None
    """If this is set, the certificate is about the decoders that read only these detectors."""

    @property
    def bound(self) -> Fraction:
        """The claim, which is the exact value rounded down to six digits."""
        return Fraction(self.x, self.y)

    @property
    def exact(self) -> Fraction:
        """What the slab gives: the probability that its slots are quiet, at least, times the sum
        over the sets.
        """
        if any(m > self.den for m in self.m):
            return Fraction(0)
        return Fraction(
            math.prod(self.den - m for m in self.m) * self.value, self.den ** (len(self.q) + self.c)
        )

    @property
    def mass(self) -> int:
        """The numerator, over ``den ** len(q)``, of the probability that ``c`` or ``k`` slots are
        on, at most.
        """
        whole = _symmetric(self.den, self.q)
        return whole[self.c] + whole[self.k]

    def claim(self) -> None:
        """Set ``x / y`` to the exact value, rounded down to six digits."""
        self.x, self.y = _rounded(self.exact)


@dataclass
class Slabs:
    """A certificate for a lower bound from several slabs that share no operation, and the claim
    ``x / y``.

    In the certificate each slab says what it adds, its ``value`` and its ``mass``, and Lean checks
    the slabs in pieces, which takes less memory than the check of a single :class:`Slab`.
    """

    den: int
    detectors: int
    slabs: list[Slab]
    x: int = 0
    y: int = 1
    keep: list[int] | None = None
    """If this is set, the certificate is about the decoders that read only these detectors."""

    @property
    def bound(self) -> Fraction:
        """The claim, which is the exact value rounded down to six digits."""
        return Fraction(self.x, self.y)

    @property
    def exact(self) -> Fraction:
        """What the slabs give, as the kernel computes it: the sum of their floors, times one minus
        the sum of the probabilities, at most, that a slab shows a listed pattern.
        """
        den = self.den
        width = max(len(t.q) for t in self.slabs)
        one = den**width
        floors = 0
        masses = 0
        for t in self.slabs:
            quiet = math.prod(den - m for m in t.m) if max(t.m) <= den else 0
            floors += quiet * t.value * den ** (2 * width - len(t.q) - t.c)
            masses += t.mass * den ** (width - len(t.q))
        return Fraction(floors * max(0, one - masses), one**3)

    def claim(self) -> None:
        """Set ``x / y`` to the exact value, rounded down to six digits."""
        self.x, self.y = _rounded(self.exact)


def _layers(
    faults: _Faults, inside: set[int]
) -> tuple[int, set[tuple[int, tuple[int, int], tuple[int, int], int]]] | None:
    """The shortest paths that flip the observable alone, among the effects ``inside``, as arcs
    ``(layer, tail, head, effect)``. A node is a detector, or the boundary, with the observable so
    far. Every effect is used for one arc, and every arc is on a path from the start to the end.
    """
    count = faults.count
    near: dict[int, list[int]] = {}
    for e in inside:
        a, b, _ = faults.ends[e]
        near.setdefault(a, []).append(e)
        if b != a:
            near.setdefault(b, []).append(e)
    start, end = (count, 0), (count, 1)
    dist = {start: 0}
    queue = [start]
    for s in queue:
        for e in near.get(s[0], []):
            a, b, flip = faults.ends[e]
            t = (b if a == s[0] else a, s[1] ^ flip)
            if t not in dist:
                dist[t] = dist[s] + 1
                queue.append(t)
    if end not in dist:
        return None
    n = dist[end]
    arcs = set()
    for e in inside:
        a, b, flip = faults.ends[e]
        for u, v in ((a, b), (b, a)):
            for parity in (0, 1):
                s, t = (u, parity), (v, parity ^ flip)
                if s == end or t == start or s not in dist or t not in dist:
                    continue
                if dist[t] == dist[s] + 1 and dist[t] + dist.get((t[0], t[1] ^ 1), math.inf) == n:
                    arcs.add((dist[t], s, t, e))
    # a path and its mirror image use the same effects: keep one of the two directions
    after: dict[tuple[int, int], list[tuple[tuple[int, int], int]]] = {}
    for _, s, t, e in arcs:
        after.setdefault(s, []).append((t, e))
    lasts: dict[tuple[int, int], set[int]] = {}
    for _, s, _, _ in sorted(arcs, reverse=True):
        if s not in lasts:
            lasts[s] = set().union(*({e} if t == end else lasts.get(t, set()) for t, e in after[s]))
    opposite: dict[int, set[int]] = {}
    firsts = set()
    for _, s, t, e in arcs:
        if s == start:
            firsts.add(e)
            for other in {e} if t == end else lasts.get(t, set()):
                opposite.setdefault(e, set()).add(other)
                opposite.setdefault(other, set()).add(e)
    colour: dict[int, int] = {}
    for e in sorted(firsts):
        if e in colour:
            continue
        colour[e] = 0
        todo = [e]
        while todo:
            a = todo.pop()
            for b in opposite.get(a, ()):
                if b not in colour:
                    colour[b] = 1 - colour[a]
                    todo.append(b)
                elif colour[b] == colour[a]:
                    return None
    arcs = {
        a
        for a in arcs
        if not (a[1] == start and colour.get(a[3]) != 0)
        and not (a[2] == end and colour.get(a[3]) != 1)
    }
    arcs = _connected(arcs, start, end)
    seen: set[int] = set()
    once = set()
    for arc in sorted(arcs):
        if arc[3] not in seen:
            seen.add(arc[3])
            once.add(arc)
    return n, _connected(once, start, end)


def _connected(arcs: set, start, end) -> set:
    """The arcs that are on a path from the start to the end."""
    while True:
        heads = {a[2] for a in arcs} | {start}
        tails = {a[1] for a in arcs} | {end}
        new = {a for a in arcs if a[1] in heads and a[2] in tails}
        if new == arcs:
            return arcs
        arcs = new


def _sets(nodes: int, arcs: list[tuple[int, int, int]], behind: list[int], c: int) -> int:
    """The sum, over the sets of ``c`` arcs that lie on a path from node 0 to the last node, of the
    products of the numbers of their arcs. ``arcs`` are ``(tail, head, number)`` in the order of the
    layers, and ``behind[v]`` is the set of the nodes behind ``v``, as a mask.
    """
    last = [0] * nodes  # the sets so far whose last arc ends here
    for step in range(c):
        if step == 0:
            before = [1] * nodes
        else:
            before = list(last)
            for w in range(nodes):
                if last[w]:
                    mask = behind[w]
                    while mask:
                        low = mask & -mask
                        before[low.bit_length() - 1] += last[w]
                        mask ^= low
        last = [0] * nodes
        for s, t, v in arcs:
            last[t] += before[s] * v
    return sum(last)


def _bounded(nodes: int, arcs: list[tuple[int, int, int]], cap: int) -> bool:
    """Are the sums over the paths between any two nodes that are ``t`` layers apart at most
    ``cap ** t``.
    """
    out: list[list[tuple[int, int]]] = [[] for _ in range(nodes)]
    for s, t, v in arcs:
        out[s].append((t, v))
    for w in range(nodes):
        weights = {w: 1}
        bound = 1
        while weights:
            new: dict[int, int] = {}
            for s, a in weights.items():
                for t, v in out[s]:
                    new[t] = new.get(t, 0) + a * v
            bound *= cap
            if any(a > bound for a in new.values()):
                return False
            weights = new
    return True


def _graphs(faults: _Faults, circuit: stim.Circuit) -> list[tuple[int, set]]:
    """For each round of the circuit, the graph of :func:`_layers` among the faults whose first
    detector is in that round.
    """
    count = faults.count
    coords = circuit.get_detector_coordinates()
    times = sorted({v[-1] for v in coords.values() if v})
    round_of = [times.index(coords[d][-1]) if coords.get(d) else 0 for d in range(count)]
    by_round: dict[int, set[int]] = {}
    for e in faults.ends:
        dets = e & ((1 << count) - 1)
        by_round.setdefault(round_of[(dets & -dets).bit_length() - 1] if dets else 0, set()).add(e)
    out = []
    for inside in by_round.values():
        got = _layers(faults, inside)
        if got is not None and got[1]:
            out.append(got)
    return out


def _shares(
    faults: _Faults, effects: set[int], taken: set[int] | None = None
) -> tuple[dict[int, int], dict[int, int], dict[int, dict[int, int]]]:
    """Give every noisy operation, except those in ``taken``, to the one of these effects that it
    causes most often. For each effect: the numerator of its listed faults, the numerator of all
    faults of its operations, and the masks of the listed faults.
    """
    q = dict.fromkeys(effects, 0)
    m = dict.fromkeys(effects, 0)
    ops: dict[int, dict[int, int]] = {e: {} for e in effects}
    for j, mine in enumerate(faults.share):
        if taken is not None and j in taken:
            continue
        mine = {e: v for e, v in mine.items() if e in effects}
        if mine:
            e = max(mine, key=lambda e: (mine[e], -e))
            q[e] += mine[e]
            m[e] += faults.whole[j]
            ops[e][j] = sum(
                1 << i for i, (_, effect) in enumerate(faults.effects[j]) if effect == e
            )
    return q, m, ops


def _choose(
    faults: _Faults, n: int, arcs: set, q: dict[int, int], m: dict[int, int], lows: int
) -> tuple[float, set, float] | None:
    """Try several values for the least slot of a graph: the arcs that are kept and the cap of the
    slots for the best one, with its value in floating point.
    """
    import numpy as np

    den, count = faults.den, faults.count
    c = n // 2 + 1
    k = n - c
    best: tuple[float, set, float] | None = None
    values = sorted({q[a[3]] for a in arcs if q[a[3]] > 0})
    for low in values[: max(1, len(values) * 2 // 3)][:lows]:
        kept = _connected({a for a in arcs if q[a[3]] >= low}, (count, 0), (count, 1))
        if not kept:
            continue
        layer = {(count, 0): 0}
        for a in kept:
            layer[a[2]] = a[0]
        names = sorted(layer, key=lambda s: (layer[s], s))
        index = {s: i for i, s in enumerate(names)}
        size = len(names)
        weight = np.zeros((size, size))
        for _, s, t, e in kept:
            weight[index[s], index[t]] += q[e] / den
        level = np.array([layer[s] for s in names])
        apart = np.maximum(level[None, :] - level[:, None], 1)
        cap = (low / den) ** (k / c)

        def sums(a, size=size):
            total = np.zeros_like(a)
            power = np.eye(size)
            for _ in range(n):
                power = power @ a
                total += power
            return total

        def fine(theta: float, weight=weight, sums=sums, cap=cap, apart=apart) -> bool:
            return bool(
                (sums(np.minimum(weight, theta) * (weight > 0)) <= cap**apart * (1 - 1e-9)).all()
            )

        top = float(np.max(weight))
        if fine(top):
            theta = top
        else:
            a, b = 0.0, top
            for _ in range(30):
                mid = (a + b) / 2
                a, b = (mid, b) if fine(mid) else (a, mid)
            theta = a
        behind = (sums((weight > 0).astype(float)) > 0).astype(float)
        capped = np.minimum(weight, theta) * (weight > 0)
        run = np.zeros(size)
        for step in range(c):
            before = np.ones(size) if step == 0 else run + run @ behind
            run = before @ capped
        quiet = math.exp(sum(math.log1p(-min(m[e], den - 1) / den) for e in {a[3] for a in kept}))
        score = float(run.sum()) * quiet
        if best is None or score > best[0]:
            best = (score, kept, theta)
    return best


def _slab(faults: _Faults, n: int, kept: set, q: dict, m: dict, ops: dict, theta: float) -> Slab:
    """The slab of a graph, with exact numbers: the cap of the slots is lowered until the sums over
    the paths fit.
    """
    den, count = faults.den, faults.count
    c = n // 2 + 1
    k = n - c
    layer = {(count, 0): 0}
    for a in kept:
        layer[a[2]] = a[0]
    names = sorted(layer, key=lambda s: (layer[s], s))
    index = {s: i for i, s in enumerate(names)}
    ordered = sorted(kept, key=lambda a: (a[0], index[a[1]], index[a[2]], a[3]))
    low = min(q[a[3]] for a in ordered)
    a, b = 0, den  # the largest cap with cap^c den^k <= low^k den^c
    while a < b:
        mid = (a + b + 1) // 2
        a, b = (mid, b) if mid**c * den**k <= low**k * den**c else (a, mid - 1)
    cap = a
    limit = max(1, int(theta * den))
    while True:
        numbered = [(index[s], index[t], min(q[e], limit)) for _, s, t, e in ordered]
        if _bounded(len(names), numbered, cap) or limit <= 1:
            break
        limit -= max(1, limit // 10**6)
    behind = [0] * len(names)
    for _, s, t, _ in reversed(ordered):
        behind[index[s]] |= behind[index[t]] | 1 << index[t]
    layers: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for level, s, t, _ in ordered:
        layers[level - 1].append((index[s], index[t]))
    out = Slab(
        den=den,
        detectors=count,
        names=[a[3] for a in ordered],
        ops=[ops[a[3]] for a in ordered],
        q=[q[a[3]] for a in ordered],
        m=[m[a[3]] for a in ordered],
        layers=layers,
        pots=[(1 << v if v < count else 0) | par << count for v, par in names],
        reach=[_bits(mask) for mask in behind],
        theta=limit,
        cap=cap,
        low=low,
        c=c,
        k=k,
        value=_sets(len(names), numbered, behind, c),
    )
    out.claim()
    return out


def find_slab(
    circuit: stim.Circuit, *, lows: int = 12, keep: list[int] | None = None
) -> Slab | None:
    """Choose a slab for a circuit with one observable: the faults of one round, and the graph of
    the shortest paths in it that flip the observable alone.

    The window lists every set of ``c`` arcs that lies on such a path, where ``c`` is more than half
    of the length; a line is the case of one path. Each round of the circuit is tried, with several
    values for the least slot, and the best one is returned; ``None`` if there is no such graph. The
    numbers of the result are exact, and Lean checks them.

    Args:
        lows: How many values for the least numerator of a slot are tried in each round.
        keep: Only these detectors can fire: the floor is for the decoders that read no others.
    """
    faults = _faults(circuit, keep)
    best: tuple[float, tuple] | None = None
    for n, arcs in _graphs(faults, circuit):
        q, m, ops = _shares(faults, {a[3] for a in arcs})
        got = _choose(faults, n, arcs, q, m, lows)
        if got is not None and (best is None or got[0] > best[0]):
            best = (got[0], (n, got[1], q, m, ops, got[2]))
    if best is None:
        return None
    out = _slab(faults, *best[1])
    out.keep = None if keep is None else sorted(keep)
    return out


def find_slabs(
    circuit: stim.Circuit,
    *,
    lows: int = 12,
    most: int | None = None,
    least: float = 0.02,
    keep: list[int] | None = None,
) -> Slabs | None:
    """Choose a slab in every round of a circuit with one observable, see :func:`find_slab`.

    The rounds take their noisy operations one after the other, the best round first, so the slabs
    share no operation and their bounds add up, almost: the sum is multiplied by one minus the
    probability that any of them shows a listed pattern. Lean checks one slab after the other, so
    the time grows with their number.

    Args:
        lows: How many values for the least numerator of a slot are tried in each round.
        most: Keep at most this many slabs: those of the rounds that are best on their own.
        least: Leave out the slabs that give less than this part of the best one.
        keep: Only these detectors can fire: the floor is for the decoders that read no others.
    """
    faults = _faults(circuit, keep)
    alone = []
    for n, arcs in _graphs(faults, circuit):
        q, m, _ = _shares(faults, {a[3] for a in arcs})
        got = _choose(faults, n, arcs, q, m, lows)
        if got is not None:
            alone.append((got[0], n, arcs))
    alone.sort(key=lambda t: -t[0])
    taken: set[int] = set()
    slabs: list[Slab] = []
    for _, n, arcs in alone:
        if most is not None and len(slabs) >= most:
            break
        q, m, ops = _shares(faults, {a[3] for a in arcs}, taken)
        got = _choose(faults, n, arcs, q, m, lows)
        if got is None:
            continue
        slab = _slab(faults, n, got[1], q, m, ops, got[2])
        if slab.exact > 0 and (not slabs or slab.exact >= least * slabs[0].exact):
            slabs.append(slab)
            taken.update(j for mine in slab.ops for j in mine)
    if not slabs:
        return None
    slabs.sort(key=lambda slab: -slab.exact)
    out = Slabs(faults.den, faults.count, slabs[:most], keep=None if keep is None else sorted(keep))
    out.claim()
    return out


def best(
    circuit: stim.Circuit, *, most: int | None = None, keep: list[int] | None = None
) -> Floor | Slab | Slabs | Runs:
    """The best of the lines, the slab of one round, the slabs of all rounds (of ``most`` rounds),
    and the runs and gaps.

    The slabs of the rounds are preferred to one slab if they give at least 0.999 of it, since Lean
    checks them in pieces, with less memory. With ``keep``, only these detectors can fire: the floor
    is for the decoders that read no others.
    """
    from .runs import find_runs  # which needs this module

    out: Floor | Slab | Slabs | Runs = find(circuit, keep=keep)
    one, many = find_slab(circuit, keep=keep), find_slabs(circuit, most=most, keep=keep)
    if one is not None and many is not None and many.bound * 1000 >= one.bound * 999:
        one = None
    for other in (one, many, find_runs(circuit, keep=keep)):
        if other is not None and other.bound > out.bound:
            out = other
    return out


def _strip_line(floor: Floor | Slab | Slabs) -> list[str]:
    return [] if floor.keep is None else [f"strip {sum(1 << d for d in floor.keep)}"]


def _slot_lines(count: int, names: list[int]) -> list[str]:
    return [
        " ".join(["slot", str(name >> count), *[str(d) for d in _bits(name & ((1 << count) - 1))]])
        for name in names
    ]


@contextmanager
def long_numbers():
    """Python refuses to print numbers with more than 4300 digits unless it is told to; the masses
    of slabs are longer.
    """
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(limit)


def _slab_lines(floor: Slab | Slabs) -> str:
    slabs = [floor] if isinstance(floor, Slab) else floor.slabs
    count = floor.detectors
    lines = ["floor 2", f"bound {floor.x} {floor.y}", *_strip_line(floor)]
    listed = []
    first = 0
    for slab in slabs:
        lines += _slot_lines(count, slab.names)
        more = "" if isinstance(floor, Slab) else f" {slab.value} {slab.mass}"
        lines.append(
            f"slab 0 {len(slab.pots) - 1} {slab.theta} {slab.cap} {slab.low} {slab.c} {slab.k}{more}"
        )
        for pot in slab.pots:
            lines.append(
                " ".join(
                    ["node", str(pot >> count), *[str(d) for d in _bits(pot & ((1 << count) - 1))]]
                )
            )
        lines += [
            " ".join(["reach", str(v), *[str(u) for u in us]]) for v, us in enumerate(slab.reach)
        ]
        for arcs in slab.layers:
            lines.append("layer")
            lines += [f"arc {s} {t}" for s, t in arcs]
        listed += [
            (j, first + r, mask) for r, ops in enumerate(slab.ops) for j, mask in ops.items()
        ]
        first += len(slab.names)
    lines += [f"op {j} {r} {mask}" for j, r, mask in sorted(listed)]
    return "\n".join(lines) + "\n"


def text(floor: Floor | Slab | Slabs | Runs) -> str:
    """The certificate as the Lean command ``circuit_floor`` reads it."""
    from . import runs

    with long_numbers():
        if isinstance(floor, runs.Runs):
            return runs.text(floor)
        return _slab_lines(floor) if isinstance(floor, Slab | Slabs) else _line_lines(floor)


def _line_lines(floor: Floor) -> str:
    count = floor.detectors
    lines = ["floor 1", f"bound {floor.x} {floor.y}", *_strip_line(floor)]
    listed = []
    slot = 0
    for t in floor.lines:
        lines.append(f"line {len(t.q)} {t.h} {t.cap} {t.low}")
        for name, ops in zip(t.names, t.ops):
            dets = [str(d) for d in _bits(name & ((1 << count) - 1))]
            lines.append(" ".join(["slot", str(name >> count), *dets]))
            listed += [(j, slot, mask) for j, mask in ops.items()]
            slot += 1
    lines += [f"op {j} {r} {mask}" for j, r, mask in sorted(listed)]
    return "\n".join(lines) + "\n"


def _bits(x: int) -> list[int]:
    out = []
    while x:
        low = x & -x
        out.append(low.bit_length() - 1)
        x ^= low
    return out


def _keep_only(program: Program, keep: list[int]) -> None:
    """Empty the other detectors of a program, so that they never fire."""
    kept = set(keep)
    if not kept <= set(range(len(program.detectors))):
        raise ValueError("a detector to keep is not in the circuit")
    program.detectors = [
        members if d in kept else [] for d, members in enumerate(program.detectors)
    ]


def best_decoder(circuit: stim.Circuit, *, keep: list[int] | None = None) -> float:
    """The logical error rate of the best decoder, for a circuit with few detectors: the sum over
    all syndromes of the less likely value of the observable. With ``keep``, of the best decoder
    that reads only these detectors.
    """
    import numpy as np

    program = read_circuit(circuit)
    if keep is not None:
        _keep_only(program, keep)
    bits = len(program.detectors) + len(program.observables)
    if bits > 22:
        raise Unsupported("too many detectors for the exact distribution")
    law = np.zeros(2**bits)
    law[0] = 1.0
    index = np.arange(2**bits)
    for faults in fault_effects(program):
        new = law * (1.0 - float(sum(p for p, _ in faults)))
        for p, e in faults:
            new[index ^ e] += float(p) * law
        law = new
    count = len(program.detectors)
    by_syndrome = law.reshape(2 ** (bits - count), 2**count)
    return float((by_syndrome.sum(axis=0) - by_syndrome.max(axis=0)).sum())


def prove(
    folder: Path,
    circuit: stim.Circuit,
    floor: Floor | Slab | Slabs | Runs | None = None,
    *,
    memory: int = 6000,
    keep: list[int] | None = None,
) -> Fraction:
    """Write the certificate for a floor and have Lean check it. Returns the bound that Lean has
    proved.

    Without ``keep`` the bound holds for every decoder. The files in ``folder`` are ``floor.txt``,
    ``FloorProof.lean`` with the theorem ``run.floor``, ``FloorClaim.lean`` with the same theorem as
    ``floor_bound``, and the circuit, if it is not there yet.

    With ``keep``, or with a floor that was found for some detectors only, the bound holds for every
    decoder that reads only these detectors, see :func:`strip_detectors`. The files are
    ``strip.txt``, ``StripProof.lean`` with the theorem ``run.floor_strip``, and ``StripClaim.lean``
    with the same theorem as ``floor_strip_bound``, where the detectors are written out as a mask.
    The theorem is about the given circuit, with all its detectors.

    Raises:
        LeanError: if Lean refuses the certificate, if the proof uses other axioms than those of
            Lean's logic, or if the theorem is about another circuit.
    """
    folder.mkdir(parents=True, exist_ok=True)
    floor = floor or best(circuit, keep=keep)
    if keep is not None and floor.keep != sorted(keep):
        raise ValueError("the floor was found for other detectors")
    if not (folder / "circuit.stim").exists():
        (folder / "circuit.stim").write_text(circuit_text(circuit), encoding="utf8", newline="\n")
    name, file = ("Floor", "floor.txt") if floor.keep is None else ("Strip", "strip.txt")
    (folder / file).write_text(text(floor), encoding="utf8", newline="\n")
    # the kernel counts its steps over all checks of the command, and a large circuit needs more
    # than the usual limit
    source = (
        "import LerProof.LoadWindow\nimport LerProof.Show\nset_option Elab.async false\nset_option maxRecDepth 100000\n"
        f'set_option maxHeartbeats 0\ncircuit_floor run "circuit.stim" "{file}"\nshow_statement run "floorstatement.txt"\n'
    )
    (folder / f"{name}Proof.lean").write_text(source, encoding="utf8", newline="\n")
    said = lean.compile_file(folder, f"{name}Proof", memory=memory)
    found = next(
        (
            m
            for x in said.messages
            if (m := re.match(r"logical error rate at least (\d+)/(\d+) for every decoder", x))
        ),
        None,
    )
    if found is None:
        raise lean.LeanError("Lean has not stated a floor")
    x, y = int(found.group(1)), int(found.group(2))
    if floor.keep is None:
        theorem = "floor_bound"
        claim = (
            "import FloorProof\nopen DecoderProof LerProof\n\n/-- Every decoder of circuit.stim fails at least this often. -/\n"
            f"theorem floor_bound (D : Nat → Nat) : ({x} : Rat) / {y} ≤ run.circuit.ler D := run.floor D\n\n"
            "#print axioms floor_bound\n"
        )
    else:
        theorem = "floor_strip_bound"
        with long_numbers():
            mask = str(sum(1 << d for d in floor.keep))
        claim = (
            "import StripProof\nopen DecoderProof LerProof\n\n/-- Every decoder of circuit.stim that reads only the detectors of the "
            "mask fails at least this often. -/\n"
            f"theorem floor_strip_bound (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& {mask})) :\n"
            f"    ({x} : Rat) / {y} ≤ run.circuit.ler D := run.floor_strip D reads\n\n"
            "#print axioms floor_strip_bound\n"
        )
    (folder / f"{name}Claim.lean").write_text(claim, encoding="utf8", newline="\n")
    used = lean.axioms_of(
        lean.compile_file(folder, f"{name}Claim", memory=memory).messages, theorem
    )
    if not used <= lean.AXIOMS:
        raise lean.LeanError(f"the proof uses other axioms: {sorted(used - lean.AXIOMS)}")
    wrong = lean.differences(folder / "floorstatement.txt", read_circuit(circuit), None)
    if wrong:
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    return Fraction(x, y)
