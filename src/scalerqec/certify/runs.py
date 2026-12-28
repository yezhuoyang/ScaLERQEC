"""Floors from the runs and gaps of all shortest logical operators, with operations that serve
several of their steps.

A *window* is a set of rounds. The faults whose first detector lies in it span a graph, and its
shortest paths that flip the observable alone are the logical operators of the window. Its slots are
the arcs of this graph. A path of ``n`` arcs is cut into runs and gaps: the faults happen in the
layers of the runs, ``c`` of them, and the ``n - c`` layers of the gaps would explain the same
detectors with the other value of the observable. For fixed cuts and fixed nodes at the cuts let
``T`` be the product of the path sums of the runs and ``X`` that of the gaps. A decoder is wrong at
least with the probability ``min(T, X)``, times the probability that the operations of the window
show nothing else, and this adds up over all cuts.

The minimum is bounded from below by two products,

    min(T, X) >= ((j + 1) l T - l^(j+1) T^(j+1) / X^j) / j        for 0 <= l <= j / (j + 1),

whose sums over all cuts and nodes are found layer by layer. The exponent ``j`` and the factor ``l``
are chosen here; Lean checks the inequality for whatever is chosen.

Each noisy operation belongs to one window. Its faults are grouped by what they flip: a group for
each slot of the window that it can cause, the faults that flip nothing, which cost nothing, and the
others, which must not happen. Two slots of one operation must not lie on one path. An operation
that belongs to no window may do anything, so arcs that add less to the sum than their operations
cost are left out.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

import stim

from .floor import _bits, _connected, _Faults, _faults, _layers, _rounded, _slot_lines

__all__ = ["RunWindow", "Runs", "find_runs", "text"]


@dataclass
class RunWindow:
    """One window: a graph in layers with a slot for every arc."""

    pots: list[int]
    """For each node what it differs by from the start. Node 0 is the start, and the last node the
    end.
    """
    layers: list[list[tuple[int, int]]]
    """The arcs ``(tail, head)`` of each layer, ordered by their tails."""
    names: list[int]
    """For each arc, in the order of the layers, the effect of its faults."""
    q: list[int]
    """The numerators of the listed faults of each arc."""
    ops: dict[int, tuple[int, int, int, dict[int, int]]]
    """For each operation of the window: the numerator of the faults that can be seen, the numerator
    of all faults, the mask of the faults that flip nothing, and for each arc that it can cause the
    mask of these faults.
    """
    c: int
    """The number of layers in runs."""
    j: int = 1
    """The exponent of the inequality."""
    factor: Fraction = Fraction(0)
    """The factor ``l`` of the inequality, over ``den ** c``."""
    scale: int = 1
    """The quotients of the gaps are rounded up to multiples of ``2 ** -scale`` for each layer."""
    base: int = 1
    """The sums for each number of layers in runs are the digits of one number to the base
    ``2 ** base``.
    """
    delta: int = 0
    """The numerators of the arcs from a node have at most the sum ``2 ** delta``."""
    mu: int = 1
    """A layer has fewer than ``2 ** mu`` nodes."""
    x: int = 0
    """The claim: the numerator of the floor of this window."""
    mass: int = 0
    """The claim: the numerator of the probability that the runs or the gaps of any choice of cuts
    happen, or more.
    """

    @property
    def gaps(self) -> int:
        """The number of layers in gaps."""
        return len(self.layers) - self.c

    def reach(self) -> list[int]:
        """For each node the set of nodes that are reached from it, with itself, as a mask."""
        out = [1 << v for v in range(len(self.pots))]
        for layer in reversed(self.layers):
            for u, v in layer:
                out[u] |= out[v]
        return out


@dataclass
class Runs:
    """A certificate for a lower bound from windows with runs and gaps, and the claim ``x / y``."""

    den: int
    detectors: int
    windows: list[RunWindow]
    rounds: int
    """The number of rounds of a window."""
    z: int = 1
    """The claims of the windows are numerators over this number."""
    x: int = 0
    y: int = 1
    keep: list[int] | None = None
    """If this is set, the certificate is about the decoders that read only these detectors."""
    classes: list[list[int]] = field(default_factory=list)
    """For each window the numerators by which its operations are counted."""

    @property
    def bound(self) -> Fraction:
        """The claim, which is the exact value rounded down to six digits."""
        return Fraction(self.x, self.y)

    @property
    def exact(self) -> Fraction:
        """What the claims of the windows give together."""
        floors = Fraction(sum(w.x for w in self.windows), self.z)
        if len(self.windows) == 1:
            return floors
        return floors * max(Fraction(0), 1 - Fraction(sum(w.mass for w in self.windows), self.z))

    @property
    def quiet(self) -> list[float]:
        """For each window the probability, at least, that its operations show nothing."""
        return [
            math.exp(
                sum(
                    math.log1p(-self.classes[t][i] / self.den)
                    for i in _class_of(w, self.classes[t]).values()
                )
            )
            for t, w in enumerate(self.windows)
        ]


def _class_of(window: RunWindow, classes: list[int]) -> dict[int, int]:
    """For each operation the first class whose numerator is large enough."""
    return {j: next(i for i, v in enumerate(classes) if v >= op[0]) for j, op in window.ops.items()}


def _sweep(window: RunWindow, j: int, scale: int, base: int) -> tuple[int, int]:
    """The two sums over all cuts and nodes, with a factor ``2 ** base`` for each layer in a run, as
    the kernel computes them.
    """
    y = 1 << base
    fin = len(window.pots) - 1
    # for each node of the present layer: its path sums to the nodes behind, and the sums over the
    # groups from there on
    nodes: dict[int, tuple[dict[int, int], int, int, int, int]] = {fin: ({fin: 1}, 1, 1, 1, 1)}
    values: dict[int, tuple[int, int, int, int, int]] = {}
    at = len(window.q)
    for layer in reversed(window.layers):
        at -= len(layer)
        values = {v: (g << scale, a, b * y, c, d * y) for v, (g, a, b, c, d) in values.items()}
        values.update({v: (1 << scale, a, b * y, c, d * y) for v, (_, a, b, c, d) in nodes.items()})
        rows: dict[int, dict[int, int]] = {}
        for i, (u, v) in enumerate(layer):
            row = rows.setdefault(u, {})
            for w, x in nodes[v][0].items():
                row[w] = row.get(w, 0) + window.q[at + i] * x
        nodes = {}
        for u, row in rows.items():
            jr = jg = kr = kg = 0
            for w, x in row.items():
                if x:
                    g, a, b, c, d = values[w]
                    p = x**j
                    jr += x * b
                    jg += a
                    kr += p * x * d
                    kg += (g // p + 1) * c
            row[u] = 1
            nodes[u] = (row, jr, jg, kr, kg)
    _, jr, jg, kr, kg = nodes[0]
    return jr + jg, kr + kg


def _digit(value: int, base: int, c: int) -> int:
    return value >> base * c & (1 << base) - 1


def _sums(window: RunWindow, den: int):
    """The path sums between all nodes, in floating point: the numerators have hundreds of digits
    only together.
    """
    import numpy as np

    size = len(window.pots)
    out = np.eye(size)
    arcs = [a for layer in window.layers for a in layer]
    # the heads have larger numbers than the tails
    for (u, v), q in sorted(zip(arcs, window.q), reverse=True):
        out[u] += (q / den) * out[v]
    return out


def _moments(window: RunWindow, den: int, most: int = 5) -> tuple[float, int, float]:
    """The exponent ``j`` and the best factor ``l`` for it: returns the value without the quiet
    factor, ``j``, and ``l (j + 1) / j``. A larger exponent makes the numbers of the kernel longer,
    so it must gain at least half a percent.
    """
    import numpy as np

    sums = _sums(window, den)
    size, n, c = len(window.pots), len(window.layers), window.c
    level = np.zeros(size, dtype=int)
    for i, layer in enumerate(window.layers):
        for _, v in layer:
            level[v] = i + 1
    at = [np.flatnonzero(level == i) for i in range(n + 1)]
    on = (sums > 0) & ~np.eye(size, dtype=bool)
    # a factor for each layer that brings the sums near one: with large exponents their powers would
    # leave the floating point
    steps = level[None, :] - level[:, None]
    unit = float(np.exp(-np.median(np.log(sums[on]) / steps[on])))
    sums = np.where(on, sums * unit ** np.where(on, steps, 0), 0.0)

    def total(run, gap) -> float:
        runs, gaps = np.zeros((size, c + 1)), np.zeros((size, c + 1))
        first = np.zeros((size, c + 1))
        first[0, 0] = 1
        for i in range(1, n + 1):
            for k in range(i):
                here = np.ix_(at[k], at[i])
                if i - k <= c:
                    runs[at[i], i - k :] += run[here].T @ (gaps + first)[at[k], : c + 1 - (i - k)]
                gaps[at[i]] += gap[here].T @ (runs + first)[at[k]]
        return float(runs[size - 1, c] + gaps[size - 1, c])

    plain = np.where(on, sums, 0.0)
    inverse = np.where(on, 1 / np.where(on, sums, 1.0), 0.0)
    first = total(plain, on.astype(float))
    # with the scaled sums the factor ``f`` becomes ``g = f * shift``, and the values have the
    # factor ``shift * unit ** c``
    shift = unit ** (n - 2 * c)
    whole = first / unit**c / shift
    found = []
    for j in range(1, most + 1):
        second = total(plain ** (j + 1), inverse**j)
        share = j**j / (j + 1) ** (j + 1)
        if not 0 < second < math.inf:
            continue
        g = min(shift, (first / ((j + 1) * share * second)) ** (1 / j))
        found.append((whole * (g - share * g ** (j + 1) * second / first), j, g / shift))
    if not found:
        return 0.0, 1, 1.0
    enough = 0.995 * max(found)[0]
    return next(v for v in found if v[0] >= enough)


def _window(faults: _Faults, inside: set[int], ops: set[int] | None) -> RunWindow | None:
    """The window for some effects, with the operations ``ops`` or with all of them."""
    got = _layers(faults, inside)
    if got is None or not got[1]:
        return None
    n, arcs = got
    count = faults.count
    mine = {a[3]: [j for j in faults.givers[a[3]] if ops is None or j in ops] for a in arcs}
    start, end = (count, 0), (count, 1)
    arcs = _connected({a for a in arcs if mine[a[3]]}, start, end)
    if not arcs:
        return None
    level = {start: 0} | {a[2]: a[0] for a in arcs}
    nodes = sorted(level, key=lambda v: (level[v], v))
    number = {v: i for i, v in enumerate(nodes)}
    pots = [(0 if d == count else 1 << d) | side << count for d, side in nodes]
    layers: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    names = []
    for layer, s, t, e in sorted(arcs, key=lambda a: (a[0], number[a[1]], number[a[2]], a[3])):
        layers[layer - 1].append((number[s], number[t]))
        names.append(e)
    window = RunWindow(pots, layers, names, [0] * len(names), {}, n // 2 + 1)
    slot = {e: r for r, e in enumerate(names)}
    flat = [a for layer in layers for a in layer]
    reach = window.reach()
    for j in sorted({j for e in names for j in mine[e]}):
        groups: dict[int, int] = {}
        weight: dict[int, int] = {}
        seen = nothing = 0
        for i, (p, e) in enumerate(faults.effects[j]):
            v = int(p * faults.den)
            if e == 0:
                nothing |= 1 << i
                continue
            seen += v
            if e in slot and v:
                groups[slot[e]] = groups.get(slot[e], 0) | 1 << i
                weight[slot[e]] = weight.get(slot[e], 0) + v
        # two arcs on one path cannot both be listed for one operation: keep the more likely ones
        kept: dict[int, int] = {}
        for r in sorted(groups, key=lambda r: (-weight[r], r)):
            u, v = flat[r]
            if all(not reach[v] >> flat[o][0] & 1 and not reach[flat[o][1]] >> u & 1 for o in kept):
                kept[r] = groups[r]
        window.ops[j] = (seen, faults.whole[j], nothing, dict(sorted(kept.items())))
        for r in kept:
            window.q[r] += weight[r]
    if min(window.q) == 0:
        return _window(faults, {e for e, q in zip(names, window.q) if q}, ops)
    return window


def _split(faults: _Faults, round_of: list[int], rounds: int) -> list[RunWindow]:
    """The windows of so many rounds each, where each operation belongs to the window whose arcs it
    causes most often.
    """
    count = faults.count
    inside: dict[int, set[int]] = {}
    for e in faults.ends:
        dets = e & ((1 << count) - 1)
        inside.setdefault(
            (round_of[(dets & -dets).bit_length() - 1] if dets else 0) // rounds, set()
        ).add(e)
    first = {t: w for t in sorted(inside) if (w := _window(faults, inside[t], None)) is not None}
    if not first:
        return []
    least = min(len(w.layers) for w in first.values())
    first = {t: w for t, w in first.items() if len(w.layers) == least}
    if len(first) == 1:
        return list(first.values())
    where = {e: t for t, w in first.items() for e in w.names}
    own: dict[int, set[int]] = {t: set() for t in first}
    for j, mine in enumerate(faults.share):
        gain: dict[int, int] = {}
        for e, v in mine.items():
            if e in where:
                gain[where[e]] = gain.get(where[e], 0) + v
        if gain:
            own[max(gain, key=lambda t: (gain[t], -t))].add(j)
    out = [_window(faults, set(first[t].names), own[t]) for t in first]
    return [w for w in out if w is not None and len(w.layers) == least]


def _cost(op: tuple, den: int) -> float:
    """What an operation takes from the quiet factor of its window, as a logarithm."""
    return -math.log1p(-op[0] / den) if op[0] < den else math.inf


def _trim(faults: _Faults, window: RunWindow, kappa: float) -> RunWindow:
    """The window without the arcs whose share of the paths is less than ``kappa`` times the cost of
    their operations.

    An operation without an arc leaves the window: then its faults may do anything. Rare arcs also
    make the second sum of the inequality large, since a gap that only they cross has a small sum.
    """
    sums = _sums(window, faults.den)
    save = [0.0] * len(window.q)
    for op in window.ops.values():
        for r in op[3]:
            save[r] += _cost(op, faults.den) / len(op[3])
    arcs = [a for layer in window.layers for a in layer]
    kept = {
        e
        for e, (u, v), q, cost in zip(window.names, arcs, window.q, save)
        if sums[0, u] * (q / faults.den) * sums[v, -1] >= kappa * cost * sums[0, -1]
    }
    if len(kept) == len(window.q):
        return window
    out = _window(faults, kept, set(window.ops)) if kept else None
    return window if out is None or len(out.layers) != len(window.layers) else out


def _trimmed(faults: _Faults, window: RunWindow) -> RunWindow:
    """The best of a window and what is left of it after dropping arcs that are not worth their
    cost.
    """
    found = [(_estimate([window], faults.den), 0, window)]
    for i, kappa in enumerate((0.2, 0.5, 1.0, 2.0)):
        now = window
        for _ in range(3):
            then = _trim(faults, now, kappa)
            if then is now:
                break
            now = then
        if now is not window:
            found.append((_estimate([now], faults.den), -1 - i, now))
    return max(found, key=lambda f: f[:2])[2]


def _estimate(windows: list[RunWindow], den: int) -> float:
    """What the windows give together, about; sets the exponent and the factor of each window."""
    values = []
    for w in windows:
        value, w.j, f = _moments(w, den)
        w.factor = Fraction(max(1, round(f * 1024)), 1024) * Fraction(w.j, (w.j + 1) * den**w.c)
        if any(op[0] >= den for op in w.ops.values()):
            values.append(0.0)
            continue
        values.append(value * math.exp(-sum(_cost(op, den) for op in w.ops.values())))
    return sum(values)


def _classes(windows: Iterable[RunWindow], most: int) -> list[list[int]]:
    """For each window at most ``most`` numerators, such that no operation has a much larger one
    than its own.
    """
    out = []
    for w in windows:
        counts = Counter(op[0] for op in w.ops.values())
        values = sorted(counts)
        while len(values) > most:
            # give up the value whose operations lose the least when they move to the next larger
            # one
            i = min(
                range(len(values) - 1),
                key=lambda i: counts[values[i]] * (values[i + 1] - values[i]),
            )
            counts[values[i + 1]] += counts[values[i]]
            del values[i]
        out.append(values)
    return out


def _claim(out: Runs) -> None:
    """The numbers of all windows, exactly as the kernel computes them, and the claims."""
    den = out.den
    found = []
    for t, w in enumerate(out.windows):
        j = w.j
        # the scale makes the least quotient of a gap at least 2 ** 10
        level = {0: 0}
        for i, layer in enumerate(w.layers):
            for _, v in layer:
                level[v] = i + 1
        sums = _sums(w, den)
        w.scale = 1
        for u in range(len(w.pots)):
            for v in range(u + 1, len(w.pots)):
                if sums[u, v] > 0 and level[v] > level[u]:
                    steps = level[v] - level[u]
                    bits = j * (math.log2(sums[u, v]) + steps * math.log2(den)) + 10
                    w.scale = max(w.scale, math.ceil(bits / steps))
        # the room that the kernel wants for a digit, from the arcs of a node and the nodes of a
        # layer
        arcs = iter(w.q)
        q: Counter[int] = Counter()
        for layer in w.layers:
            for u, _ in layer:
                q[u] += next(arcs)
        w.delta = max((v - 1).bit_length() for v in q.values())
        w.mu = max(Counter(level.values()).values()).bit_length()
        w.base = len(w.layers) * (max(w.delta * (j + 1), w.scale + 1) + w.mu) + 2
        first, second = _sweep(w, j, w.scale, w.base)
        c, gaps = w.c, w.gaps
        a, b = w.factor.numerator, w.factor.denominator
        value = Fraction((j + 1) * a * _digit(first, w.base, c), b) - Fraction(
            a ** (j + 1) * den ** (gaps * j) * _digit(second, w.base, c),
            b ** (j + 1) << w.scale * gaps,
        )
        classes = out.classes[t]
        numbers = Counter(_class_of(w, classes).values())
        quiet = Fraction(
            math.prod((den - classes[i]) ** m for i, m in numbers.items()), den ** len(w.ops)
        )
        mass = Fraction(_digit(first, w.base, c), den**c) + Fraction(
            _digit(first, w.base, gaps), den**gaps
        )
        found.append((max(Fraction(0), quiet * value / j), mass))
    best = max(v for v, _ in found)
    out.z = 10 ** (_rounded(best)[1].bit_length() * 3 // 10 + 4) if best > 0 else 1
    for w, (value, mass) in zip(out.windows, found):
        w.x = math.floor(value * out.z)
        w.mass = out.z if len(out.windows) == 1 else min(out.z, math.ceil(mass * out.z))
    out.x, out.y = _rounded(out.exact)


def find_runs(
    circuit: stim.Circuit,
    *,
    rounds: int | Iterable[int] | None = None,
    keep: list[int] | None = None,
    classes: int = 64,
) -> Runs | None:
    """Choose windows of several rounds of a circuit with one observable, see the beginning of this
    module.

    Args:
        rounds: The number of rounds of a window, or the numbers to try. More rounds have more
            logical operators, but more operations that must show nothing.
        keep: Only these detectors can fire: the floor is for the decoders that read no others.
        classes: The kernel counts the operations of a window in at most so many classes.
    """
    faults = _faults(circuit, keep)
    count = faults.count
    coords = circuit.get_detector_coordinates()
    times = sorted({v[-1] for v in coords.values() if v})
    round_of = [times.index(coords[d][-1]) if coords.get(d) else 0 for d in range(count)]
    every = max(1, len(times))
    if rounds is None:
        rounds = [t for t in (1, 2, 3, 4, 5, 7, 10, 14) if t < every] + [every]
    found = []
    for t in [rounds] if isinstance(rounds, int) else rounds:
        windows = [_trimmed(faults, w) for w in _split(faults, round_of, t)]
        value = _estimate(windows, faults.den)
        if value > 0:
            found.append((value, t, windows))
    best: Runs | None = None
    # several windows are worth less than their sum: compute the claims until the best is at least
    # the next estimate
    for value, t, windows in sorted(found, key=lambda f: (-f[0], f[1])):
        if best is not None and best.bound >= value:
            break
        out = Runs(faults.den, count, windows, t, keep=None if keep is None else sorted(keep))
        out.classes = _classes(out.windows, classes)
        _claim(out)
        if out.x > 0 and (best is None or out.bound > best.bound):
            best = out
    return best


def text(floor: Runs) -> str:
    """The certificate as the Lean command ``circuit_floor`` reads it, where the nodes are numbered
    from the end.
    """
    count = floor.detectors
    first = max(len(c) for c in floor.classes)
    bits = (first + max(len(w.q) for w in floor.windows) - 1).bit_length()
    lines = ["floor 3", f"bound {floor.x} {floor.y}"]
    if floor.keep is not None:
        lines.append(f"strip {sum(1 << d for d in floor.keep)}")
    lines.append(f"format {bits} {first} {floor.z}")
    listed = []
    for t, w in enumerate(floor.windows):
        a, b = w.factor.numerator, w.factor.denominator
        numbers = [w.c, w.gaps, w.j, w.scale, w.base, w.delta, w.mu, a, b, w.x, w.mass]
        lines.append(" ".join(["window", *map(str, numbers)]))
        lines.append(" ".join(["classes", *map(str, floor.classes[t])]))
        last = len(w.pots) - 1
        for pot in reversed(w.pots):
            lines.append(
                " ".join(
                    ["node", str(pot >> count), *[str(d) for d in _bits(pot & ((1 << count) - 1))]]
                )
            )
        names = _slot_lines(count, w.names)
        r = 0
        for arcs in w.layers:
            lines.append("layer")
            for u, v in arcs:
                lines.append(f"arc {last - u} {last - v} {names[r].removeprefix('slot ')}")
                r += 1
        for j, i in _class_of(w, floor.classes[t]).items():
            _, _, nothing, cells = w.ops[j]
            entry = [j, t, i, nothing, *[x for r, mask in cells.items() for x in (r, mask)]]
            listed.append((j, " ".join(["op", *map(str, entry)])))
    lines += [line for _, line in sorted(listed)]
    return "\n".join(lines) + "\n"
