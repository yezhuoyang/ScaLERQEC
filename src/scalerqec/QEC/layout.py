"""Where to draw qubits.

Nothing here changes what a circuit does: the positions end up in QUBIT_COORDS.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import KDTree

STRESSED = 1500  # vertices that are drawn with care
NEAREST = 0.45  # to each other, if an edge has the length 1: then all of them can be seen


def tiles(where: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> np.ndarray:
    """The qubits of a lifted product of two matrices with the shapes a = (rows, columns) and b, in
    the order of `lifted_product`: the data qubits, the X checks and the Z checks. Every element g
    of the group is a tile at the place where[g]. In a tile, the columns of a and b are at the even
    coordinates and their rows at the odd ones, as in the surface code.
    """
    (r1, c1), (r2, c2) = a, b
    down, across = (max(2 * c, 2 * r) + (max(r1, c1, r2, c2) > 1) for r, c in (a, b))

    def part(rows: Iterable[int], columns: Iterable[int]) -> np.ndarray:
        corner = np.array([(x, y) for y in rows for x in columns], float).reshape(-1, 1, 2)
        return (corner + where * (across, down)).reshape(-1, 2)

    checks, bits = [range(1, 2 * r, 2) for r in (r1, r2)], [range(0, 2 * c, 2) for c in (c1, c2)]
    return np.concatenate(
        [
            part(bits[0], bits[1]),
            part(checks[0], checks[1]),
            part(checks[0], bits[1]),
            part(bits[0], checks[1]),
        ]
    )


def beside(where: np.ndarray, pairs: np.ndarray, size: int) -> np.ndarray:
    """Positions for all `size` qubits if only the first ones have some: each of the others is near
    those that it has gates with. pairs: these gates; -1 is no qubit.
    """
    found, pairs = np.full((size, 2), np.nan), np.asarray(pairs, np.int64).reshape(-1, 2)
    a, b = pairs[(pairs >= 0).all(axis=1)].T
    found[: len(where)] = where
    a, b = np.append(a, b), np.append(b, a)
    while (lost := np.isnan(found[:, 0])).any():
        use = lost[a] & ~lost[b]
        if not use.any():  # they have no gates
            found[lost] = 0
            break
        count = np.bincount(a[use], minlength=size)
        new = np.flatnonzero(count)
        found[new] = np.stack(
            [np.bincount(a[use], found[b[use], k], size)[new] / count[new] for k in (0, 1)], axis=1
        )
    turns = 2.4 * np.arange(size - len(where))  # no two at the same place
    found[len(where) :] += 0.3 * np.stack([np.cos(turns), np.sin(turns)], axis=1)
    return found


def shelves(sizes: Sequence[tuple[float, float]], gap: float = 2.0) -> list[tuple[float, float]]:
    """Corners for boxes of these widths and heights, in rows that make about a square."""
    width = (
        max([w for w, _ in sizes] + [1.6 * sum((w + gap) * (h + gap) for w, h in sizes) ** 0.5])
        if sizes
        else 0.0
    )
    found, x, y, tall = [], 0.0, 0.0, 0.0
    for w, h in sizes:
        if x and x + w > width:
            x, y, tall = 0.0, y + tall + gap, 0.0
        found.append((x, y))
        x, tall = x + w + gap, max(tall, h)
    return found


def draw(size: int, links: np.ndarray, used: list[int]) -> np.ndarray:
    """Positions for the vertices of a graph, such that distances in the plane are like those in the
    graph. Its parts are drawn side by side.
    """
    where, edge = np.zeros((size, 2)), 0.0
    graph = sparse.csr_array(
        (
            np.ones(2 * len(links)),
            (np.append(links[:, 0], links[:, 1]), np.append(links[:, 1], links[:, 0])),
        ),
        (size, size),
    )
    rest = set(used)
    while rest:
        far = shortest_path(graph, unweighted=True, indices=min(rest))
        part = np.array(sorted(q for q in rest if np.isfinite(far[q])))
        rest -= {*part.tolist()}
        xy = _plane(sparse.csr_array(graph[part][:, part]))
        where[part] = xy - xy.min(axis=0) + (edge, 0)
        edge += np.ptp(xy[:, 0]) + 2
    return where


def _part(xy: np.ndarray) -> None:
    """Moves points away from each other that are too near, such as two checks of the same qubits."""
    for _ in range(50):
        pairs = KDTree(xy).query_pairs(NEAREST, output_type="ndarray")
        if not len(pairs):
            break
        a, b = pairs.T
        step = xy[a] - xy[b]
        length = np.linalg.norm(step, axis=1)[:, None] + 1e-9
        push = 0.505 * (NEAREST - length) * step / length  # each of the two goes half of the way
        np.add.at(xy, a, push)
        np.add.at(xy, b, -push)


def _plane(graph: sparse.csr_array) -> np.ndarray:
    """One connected graph: classical scaling with some landmarks, then stress majorization
    (Gansner, Koren and North, 2004) if it is not too large.
    """
    n = graph.shape[0]
    if n < 3:
        return np.stack([np.arange(n), np.zeros(n)], axis=1).astype(float)
    marks = np.unique(np.linspace(0, n - 1, min(n, STRESSED)).astype(int))
    far = shortest_path(graph, unweighted=True, indices=marks)
    square = far**2
    centred = -0.5 * (square - square.mean(axis=0) - square.mean(axis=1)[:, None] + square.mean())
    xy = centred.T @ np.linalg.eigh(centred @ centred.T)[1][:, :-3:-1]
    found = np.linalg.norm(xy[marks][:, None] - xy[None], axis=2)
    xy *= (far * found).sum() / (found**2).sum()
    xy += 1e-3 * np.random.default_rng(0).normal(size=xy.shape)
    if n <= STRESSED:
        weight = 1 / np.maximum(square, 1)
        np.fill_diagonal(weight, 0)
        for _ in range(60):
            step = xy[:, None] - xy[None]
            length = np.sqrt((step**2).sum(axis=2)) + 1e-9
            xy = (
                (weight[:, :, None] * (xy[None] + step * (far / length)[:, :, None])).sum(axis=1)
            ) / weight.sum(axis=1)[:, None]
        _part(xy)
    turn = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2]
    return (xy - xy.mean(axis=0)) @ turn.T
