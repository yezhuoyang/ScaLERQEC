"""Where the qubits of a code stand in a picture. Nobody has to say it: it is found from the checks alone.

The first of these that fits is taken:

* a lattice, with or without a boundary, on which each check is small: surface, toric, XZZX, repetition codes;
* a graph in the plane whose checks are faces: color codes, and surface codes with other numbers;
* the four parts of a product of two codes: hypergraph products and lifted products;
* a torus or two rings on which all checks are a few shapes that are moved: bicycle codes and cyclic codes;
* a row for each block that is moved in the same way, or else a graph, or rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..QEC.layout import draw

Point = tuple[float, float]
Checks = Sequence[Mapping[int, str]]

RING = 12
"""So few qubits stand in a ring, if there is no lattice."""
GRAPH = 900
"""Up to so many qubits, a code without a lattice is drawn as a graph."""


@dataclass(frozen=True)
class Places:
    """A place for each qubit.

    Attributes:
        at: The places.
        around: The size of the torus if the lattice has no boundary.
        kind: "lattice", "graph", "product", "torus", "rings", "rows" or "grid".
        local: Whether the checks are faces between their qubits, and not lines to them.
        sites: A place for each check that is no face.
        same: For each check the number of its shape: all checks of one shape are the same, moved.
        shift: The number of blocks, and the rows and columns of a block, if moving in all blocks leaves the checks as they are.
        cells: Then the block, the row and the column of each qubit.
        turns: And by how many rows and columns each check is moved from the first one of its shape.
        parts: For a product of a matrix with r₁ rows and c₁ columns and one with r₂ and c₂: these four numbers, and the size of a block.
        boxes: Frames behind the qubits: x, y, width, height, and a text.
    """

    at: tuple[Point, ...]
    around: Point | None = None
    kind: str = "lattice"
    local: bool = True
    sites: tuple[Point, ...] = ()
    same: tuple[int, ...] = ()
    shift: tuple[int, int, int] = (0, 1, 1)
    cells: tuple[tuple[int, int, int], ...] = ()
    turns: tuple[tuple[int, int], ...] = ()
    parts: tuple[int, int, int, int, int] | None = None
    boxes: tuple[tuple[float, float, float, float, str], ...] = field(default=())

    def near(self, qubits: Sequence[int], by: Point | None = None) -> list[Point]:
        """The places of these qubits side by side, also if they are on both sides of the torus. With `by`, each is as near to that place as it can be."""
        found = [self.at[q] for q in qubits]
        if not self.around:
            return found
        if by:
            return [_nearest(p, by, self.around) for p in found]
        xs, ys = (_together([p[i] for p in found], self.around[i]) for i in (0, 1))
        return [*zip(xs, ys, strict=True)]


def _nearest(p: Point, to: Point, size: Point) -> Point:
    x, y = (p[i] - size[i] * round((p[i] - to[i]) / size[i]) for i in (0, 1))
    return x, y


def _together(values: Sequence[float], size: float) -> list[float]:
    """The same places on a circle, moved by whole turns, so that they are close to each other."""
    some = sorted({v % size for v in values})
    gaps = [(b - a, b) for a, b in zip(some, [*some[1:], some[0] + size], strict=True)]
    start = max(gaps, key=lambda g: (g[0], -g[1]))[1] % size
    return [(v - start) % size + start for v in values]


def _extent(points: Sequence[Point]) -> float:
    return max(max(p[i] for p in points) - min(p[i] for p in points) for i in (0, 1))


# A lattice with small checks


def _lattices(n: int) -> Iterator[Places]:
    """Rows and columns that the qubits could have: one array, two that are moved by half a step, and the edges of a torus."""
    for a in _divisors(n):
        b = n // a
        yield Places(tuple((float(i % b), float(i // b)) for i in range(n)))
        if a > 1 and b > 1:
            yield Places(
                tuple((float(i % b), float(i // b)) for i in range(n)), (float(b), float(a))
            )
    for a in range(2, n):
        b, left = divmod(n + a - 1, 2 * a - 1)  # a·b + (a − 1)·(b − 1) = n
        if left == 0 and b > 1:
            first = [(float(i % b), float(i // b)) for i in range(a * b)]
            second = [(i % (b - 1) + 0.5, i // (b - 1) + 0.5) for i in range((a - 1) * (b - 1))]
            yield Places((*first, *second))
            for one, two in ((b, b - 1), (b - 1, b)):  # row by row, a long and a short one in turn
                if (rows := _rows(n, one, two)) is not None:
                    yield Places(rows)
    for a in range(2, n):
        b, left = divmod(n + a, 2 * a - 1)  # a·(b − 1) + (a − 1)·b = n: the longer rows are inside
        if left == 0 and b > 2 and (rows := _rows(n, b - 1, b)) is not None:
            yield Places(rows)
    if (
        d := math.isqrt(4 * n // 3)
    ) % 2 and 3 * d * d + 1 == 4 * n:  # the triangle of a color code with hexagons
        m = 3 * (d - 1) // 2
        some = [(x, y) for y in range(m + 1) for x in range(m + 1 - y)]
        for left in range(3):
            points = [(x + 0.5 * y, 0.75**0.5 * y) for x, y in some if (x - y) % 3 != left]
            if len(points) == n:
                yield Places(tuple((0.5 * x, 0.5 * y) for x, y in points))
    for a in _divisors(n // 2) if n % 2 == 0 else ():
        if a > 1 and (b := n // 2 // a) > 1:
            for (x, y), (u, v) in (
                ((0.5, 0), (0, 0.5)),
                ((0, 0.5), (0.5, 0)),
                ((0, 0), (0.5, 0.5)),
            ):
                here = [(i % b + x, i // b + y) for i in range(n // 2)]
                there = [(i % b + u, i // b + v) for i in range(n // 2)]
                yield Places((*here, *there), (float(b), float(a)))


def _rows(n: int, one: int, two: int) -> tuple[Point, ...] | None:
    """Rows of these lengths in turn, the shorter ones moved by half a step, if there are as many qubits as in such rows."""
    out, y = list[Point](), 0
    while len(out) < n:
        many = one if y % 2 == 0 else two
        out += [(x + 0.5 * (many < max(one, two)), 0.5 * y) for x in range(many)]
        y += 1
    return tuple(out) if len(out) == n else None


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _lattice(some: list[list[int]], n: int) -> Places | None:
    """The lattice with the smallest checks, if all of them are small."""
    best: tuple[float, Places] | None = None
    for of in _lattices(n):
        few = some[:: max(1, len(some) // 7)]
        if sum(_extent(of.near(c)) > 1.05 for c in few) > (n > 200):
            continue
        sizes = [_extent(of.near(c)) for c in some]
        shape = [max(p[i] for p in of.at) - min(p[i] for p in of.at) for i in (0, 1)]
        large = sum(s > 1.05 for s in sizes)  # such as a check around a hole
        if large <= 0.01 * len(sizes) and (max(shape) > 1.01 or n < 5):
            cost = (
                sum(min(s, 1.0) for s in sizes) / len(sizes)
                + 0.01 * min(9, abs(shape[0] - shape[1]))
                + 0.2 * bool(of.around)
            )
            cost += 0.001 * (shape[0] < shape[1])
            if best is None or cost < best[0] - 1e-9:
                best = cost, of
    return best and best[1]


# A graph in the plane


def _graph(some: list[list[int]], n: int) -> Places:
    """Distances in the picture are like those in the graph of qubits and checks."""
    faces = [*dict.fromkeys(tuple(sorted(c)) for c in some)]
    links = np.array([(q, n + i) for i, c in enumerate(faces) for q in c], np.int64)
    if not len(links):
        return Places(tuple((float(i), 0.0) for i in range(n)), kind="graph")
    every = draw(n + len(faces), links, [*range(n + len(faces))])
    xy = every[:n]
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2) + 1e9 * np.eye(n)
    unit = np.median(gaps.min(0))
    corner, xy = xy.min(0), (xy - xy.min(0)) / unit
    number = {c: i for i, c in enumerate(faces)}
    sites = [(every[n + number[tuple(sorted(c))]] - corner) / unit for c in some]
    of = Places(_points(xy), kind="graph", sites=_points(sites))
    return replace(of, local=_flat(of, faces))


def _flat(of: Places, faces: Sequence[tuple[int, ...]]) -> bool:
    """Whether hardly any check has the place of another qubit inside of it."""
    xy, strangers = np.array(of.at), 0
    for c in faces:
        corners = np.array(hull([of.at[q] for q in c]))
        if len(corners) < 3:
            continue
        a, b = corners, np.roll(corners, -1, axis=0)
        side = (b[:, 0] - a[:, 0]) * (xy[:, 1, None] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            xy[:, 0, None] - a[:, 0]
        )
        inside = (side > 1e-6).all(axis=1)
        inside[[*c]] = False
        strangers += int(inside.sum())
    return strangers <= 0.12 * len(faces)


def _points(xy: Sequence[Sequence[float]] | np.ndarray) -> tuple[Point, ...]:
    return tuple((float(p[0]), float(p[1])) for p in xy)


# What can be moved


class _Moved:
    """The checks as a set, to see what a change of the qubits does to it."""

    def __init__(self, checks: Checks, n: int) -> None:
        self.n, self.rows = (
            n,
            [tuple(sorted((q, letter) for q, letter in c.items())) for c in checks],
        )
        self.number = {row: i for i, row in enumerate(self.rows)}

    def by(self, change: Callable[[int], int]) -> list[int] | None:
        """For each check the number of the one that comes out, if there is one for each."""
        to, out = [change(q) for q in range(self.n)], []
        for row in self.rows:
            found = self.number.get(tuple(sorted((to[q], letter) for q, letter in row)))
            if found is None:
                return None
            out.append(found)
        return out


@dataclass(frozen=True)
class Shift:
    """How a code can be moved: see `Places`."""

    shape: tuple[int, int, int]
    same: tuple[int, ...]
    cells: tuple[tuple[int, int, int], ...]
    turns: tuple[tuple[int, int], ...]

    def on(self, of: Places) -> Places:
        return replace(of, shift=self.shape, same=self.same, cells=self.cells, turns=self.turns)


def _shift(checks: Checks, n: int) -> Shift | None:
    """The largest blocks of a rows and b columns that can be moved, all in the same way.

    The qubits of a block have numbers side by side, or else those of a row of all blocks.
    """
    of, best = _Moved(checks, n), None
    for b in _divisors(n)[1:]:
        across = of.by(lambda q, b=b: q - q % b + (q + 1) % b)  # type: ignore[misc]
        if across is None:
            continue
        for a in _divisors(n // b):
            for step, size in dict.fromkeys(
                ((b, a * b), (n // a, n))
            ):  # how far a row is moved, and where that begins again
                if a == 1:
                    down: list[int] | None = [*range(len(of.rows))]
                else:
                    down = of.by(lambda q, d=step, g=size: q - q % g + (q % g + d) % g)  # type: ignore[misc]
                if down is not None and (best is None or a * b > best[0]):
                    best = a * b, a, b, step, across, down
    if best is None or best[0] < 5:
        return None
    size, a, b, step, across, down = best
    kind, turns = [-1] * len(of.rows), [(0, 0)] * len(of.rows)
    for i in range(len(kind)):
        todo = [(i, 0, 0)] if kind[i] < 0 else []
        while todo:
            j, row, column = todo.pop()
            if kind[j] < 0:
                kind[j], turns[j] = i, (row, column)
                todo += [(across[j], row, (column + 1) % b), (down[j], (row + 1) % a, column)]
    order = {k: i for i, k in enumerate(dict.fromkeys(kind))}
    blocks = n // size
    if a == 1 or step == b:
        cells = tuple((q // size, q % size // b, q % b) for q in range(n))
    else:
        cells = tuple((q // b % blocks, q // step, q % b) for q in range(n))
    return Shift((blocks, a, b), tuple(order[k] for k in kind), cells, tuple(turns))


def _cells(checks: Checks, of: Shift) -> Places | None:
    """The blocks on a torus, if all checks are small there: each qubit and each check stands in the middle of its neighbors.

    So it is for a color code or a toric code with several qubits in a cell. The places in one cell solve a linear system.
    """
    blocks, a, b = of.shape
    if min(a, b) < 2:
        return None
    shapes = [i for i, k in enumerate(of.same) if of.turns[i] == (0, 0) and of.same.index(k) == i]
    size = blocks + len(shapes)
    m, right = np.zeros((size, size)), np.zeros((size, 2))
    for j, i in enumerate(shapes):
        some = [of.cells[q] for q in checks[i]]
        xs, ys = (_together([float(c[k]) for c in some], (0, a, b)[k]) for k in (2, 1))
        for (block, _, _), x, y in zip(some, xs, ys, strict=True):
            u, v, d = blocks + j, block, np.array([x, y])
            m[u, u] += 1
            m[v, v] += 1
            m[u, v] -= 1
            m[v, u] -= 1
            right[u] += d
            right[v] -= d
    found = np.linalg.lstsq(m, right, rcond=None)[0]
    at = tuple((float(c + found[k, 0]), float(r + found[k, 1])) for k, r, c in of.cells)
    if len({(round(x % b, 3), round(y % a, 3)) for x, y in at}) < len(at):
        return None
    places = of.on(Places(at, (float(b), float(a)), "lattice"))
    if any(_extent(places.near([*checks[i]])) > 1.45 for i in shapes):
        return None
    return places


def _regular(checks: Checks, kinds: list[str], n: int) -> list[int]:
    """Sizes of blocks such that in each block of the check matrices all rows have as many ones, and all columns: so it is for a product over any group."""
    counts = [kinds.count(k) for k in dict.fromkeys(kinds)]
    out = []
    for g in _divisors(math.gcd(n, *counts))[:0:-1]:
        cells: dict[tuple[int, int], tuple[dict[int, int], dict[int, int]]] = {}
        for i, c in enumerate(checks):
            for q in c:
                rows, columns = cells.setdefault((i // g, q // g), ({}, {}))
                rows[i] = rows.get(i, 0) + 1
                columns[q] = columns.get(q, 0) + 1
        if all(len(x) == g and len({*x.values()}) == 1 for cell in cells.values() for x in cell):
            out.append(g)
    return out


# A product of two codes


def _product(checks: Checks, kinds: list[str], n: int, g: int, w: int) -> Places | None:
    """The four parts of a product, with blocks of `g` qubits in rows of `w`: qubits for two columns, qubits for two rows, and between them the X and the Z checks.

    Each X check has qubits in its own column of the first part and in its own row of the second one, and each Z check the other way round.
    """
    first, both = "", dict.fromkeys(kinds)
    if len(both) != 2 or "" in both or n % g:
        return None
    first = kinds[0]
    x, z = (
        [i for i, k in enumerate(kinds) if k == first],
        [i for i, k in enumerate(kinds) if k != first],
    )
    if len(x) % g or len(z) % g:
        return None
    for c2 in _divisors(len(x) // g):
        for c1 in _divisors(len(z) // g):
            r1, r2 = len(x) // g // c2, len(z) // g // c1
            if c1 * c2 + r1 * r2 != n // g or max(c1, c2) < 2 or min(r1, r2) < 1:
                continue
            found = _in_lines(checks, x, z, g, c1, c2, r2)
            if found:
                return _quarters(found, n, g, w, (r1, c1, r2, c2), len(checks))
    return None


Lines = tuple[dict[int, tuple[int | None, int | None]], dict[int, tuple[int | None, int | None]]]


def _in_lines(
    checks: Checks, x: list[int], z: list[int], g: int, c1: int, c2: int, r2: int
) -> Lines | None:
    """The row and the column of each check between the blocks, if it has one."""
    left = c1 * c2
    out: Lines = {}, {}
    for some, found, mine, other in ((x, out[0], 1, 0), (z, out[1], 0, 1)):
        for i in some:
            blocks = {q // g for q in checks[i]}
            one = {divmod(b, c2)[mine] for b in blocks if b < left}
            two = {divmod(b - left, r2)[other] for b in blocks if b >= left}
            if len(one) > 1 or len(two) > 1:
                return None
            found[i] = next(iter(one), None), next(iter(two), None)
    return out


def _quarters(
    found: Lines, n: int, g: int, w: int, sizes: tuple[int, int, int, int], number: int
) -> Places:
    (r1, c1, r2, c2), h = sizes, -(-g // w)
    gap = 0.9 if g > 1 else 0.0
    side = 1.6 if g > 1 else 1.4

    def place(row: int, column: int, i: int) -> Point:
        """The place of element i of the block in this row and column of blocks."""
        x = column * (w + gap) + side * (column >= c2) + i % w
        y = row * (h + gap) + side * (row >= c1) + i // w
        return float(x), float(y)

    at = []
    for q in range(n):
        b, i = divmod(q, g)
        row, column = (
            divmod(b, c2) if b < c1 * c2 else ((b - c1 * c2) // r2 + c1, (b - c1 * c2) % r2 + c2)
        )
        at.append(place(row, column, i))
    sites: list[Point] = [(0.0, 0.0)] * number
    x, z = found
    for j, (i, (one, two)) in enumerate(x.items()):
        block, h0 = divmod(j, g)
        sites[i] = place(
            c1 + (block // c2 if two is None else two), block % c2 if one is None else one, h0
        )
    for j, (i, (one, two)) in enumerate(z.items()):
        block, h0 = divmod(j, g)
        sites[i] = place(
            block // r2 if one is None else one, c2 + (block % r2 if two is None else two), h0
        )
    wide, high = c2 * (w + gap) - gap, c1 * (h + gap) - gap
    right, low = r2 * (w + gap) - gap, r1 * (h + gap) - gap
    u, v = c2 * (w + gap) + side, c1 * (h + gap) + side
    boxes = (
        (0.0, 0.0, wide, high, "qubits"),
        (u, v, right, low, "qubits"),
        (0.0, v, wide, low, "first"),
        (u, 0.0, right, high, "second"),
    )
    return Places(
        tuple(at), kind="product", local=False, sites=tuple(sites), parts=(*sizes, g), boxes=boxes
    )


# All together


def _sides(size: int) -> tuple[int, int] | None:
    """Two numbers u ≤ v with u·v = size that have no common divisor, as near to each other as possible."""
    some = [(u, size // u) for u in _divisors(size) if u * u < size and math.gcd(u, size // u) == 1]
    return some[-1] if some and some[-1][1] <= 5 * some[-1][0] else None


def _cyclic(n: int, blocks: int, size: int) -> tuple[Point, ...]:
    """One ring for each block."""
    turn, out = 2 * math.pi / size, []
    r = max(0.62 / math.sin(math.pi / size), 1.0)
    for q in range(n):
        b, i = divmod(q, size)
        far = r + 1.7 * (blocks - 1 - b)
        out.append((far * math.sin(turn * i), -far * math.cos(turn * i)))
    return tuple(out)


def arrange(checks: Checks, n: int, known: Sequence[Point] = ()) -> Places:
    """A place for each of `n` qubits.

    Args:
        checks: The letters of each check.
        n: How many qubits there are.
        known: Places for the qubits and then for the checks, if somebody has chosen them.
    """
    some = [sorted(c) for c in checks if len(c) > 1]
    kinds = [next(iter({*c.values()})) if len({*c.values()}) == 1 else "" for c in checks]
    of: Places | None
    if not some:
        b = math.ceil(math.sqrt(n))
        return Places(tuple((float(i % b), float(i // b)) for i in range(n)))
    if found := _lattice(some, n):
        return found
    if n <= 80 and (of := _graph([sorted(c) for c in checks], n)).local:
        return of
    if n <= RING:
        turn = [2 * math.pi * i / n for i in range(n)]
        r = max(1.0, 0.62 / math.sin(math.pi / n))
        at = [(r * math.sin(a), -r * math.cos(a)) for a in turn]
        return _sited(Places(tuple(at), None, "ring", False), checks)
    if of := _product(checks, kinds, n, 1, 1):
        return of
    moved = _shift(checks, n)
    if moved:
        blocks, a, b = moved.shape
        if found := _cells(checks, moved):
            return found
        w = b if a > 1 else math.ceil(math.sqrt(b))
        outer = a == 1 or moved.cells[b][0] == 0
        if blocks > 2 and outer and (of := _product(checks, kinds, n, a * b, w)):
            return moved.on(of)
        if a > 1 and blocks <= 2:
            at = [(column + 0.5 * k, row + 0.5 * k) for k, row, column in moved.cells]
            return _sited(moved.on(Places(tuple(at), (float(b), float(a)), "torus", False)), checks)
        if (
            a == 1 and blocks <= 2 and b > 150 and (sides := _sides(b))
        ):  # a cyclic group is a product of two, if its size is one of u and v without a common divisor
            u, v = sides
            at = [(i % v + 0.5 * k, i % u + 0.5 * k) for k, _, i in moved.cells]
            return _sited(moved.on(Places(tuple(at), (float(v), float(u)), "torus", False)), checks)
        if a == 1 and blocks <= 3 and b <= 1000:
            return _sited(moved.on(Places(_cyclic(n, blocks, b), None, "rings", False)), checks)
    for g in _regular(checks, kinds, n):
        if n // g > 2 and (of := _product(checks, kinds, n, g, math.ceil(math.sqrt(g)))):
            return moved.on(of) if moved else of
    if moved and moved.shape[0] > 2:
        blocks, a, b = moved.shape
        size = a * b
        columns = max(1, round(math.sqrt(n) / size))
        at = [
            (float(row * b + column + (k % columns) * (size + 1.5)), 1.4 * (k // columns))
            for k, row, column in moved.cells
        ]
        return _sited(moved.on(Places(tuple(at), None, "rows", False)), checks)
    if known:
        points = _points(np.asarray(known, float))
        return _sited(Places(points[:n], None, "grid", False, points[n:]), checks)
    if n <= GRAPH:
        of = _graph([sorted(c) for c in checks], n)
        return moved.on(of) if moved else of
    b = math.ceil(math.sqrt(n))
    return _sited(
        Places(tuple((float(i % b), float(i // b)) for i in range(n)), None, "grid", False), checks
    )


def _sited(of: Places, checks: Checks) -> Places:
    """With a place for each check: beside the qubits of its block if the checks are moved in their order, or else in the middle of its qubits."""
    if of.sites:
        return of
    out: list[Point] = []
    size = of.shift[1] * of.shift[2]
    if (
        of.kind == "torus"
        and size == len(of.at) // of.shift[0]
        and all(len({*of.same[i : i + size]}) == 1 for i in range(0, len(checks), size))
    ):
        for i in range(len(checks)):
            row, column = of.turns[i]
            x, y = of.at[of.cells.index((0, row, column))] if i % size else of.at[0]
            second = i // size % 2
            out.append((x + 0.5 * (not second), y + 0.5 * second))
        return replace(of, sites=tuple(out))
    for c in checks:
        near = of.near([*c]) or [(0.0, 0.0)]
        out.append((sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)))
    return replace(of, sites=tuple(out))


def hull(points: Sequence[Point]) -> list[Point]:
    """The corners of the smallest polygon around these points."""
    some = sorted({(round(x, 6), round(y, 6)) for x, y in points})
    if len(some) < 3:
        return some

    def side(row: Sequence[Point]) -> list[Point]:
        out: list[Point] = []
        for p in row:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) + 1e-9
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return [*side(some), *side(some[::-1])]
