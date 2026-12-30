"""Codes that are joined for a while, to measure a product of logical operators of theirs (lattice
surgery).

Let L be the product, of the kind X (all is the same with X and Z exchanged). New qubits are the
edges of a graph whose vertices are the qubits of L. They begin in the state 0. The new checks of
the kind X are

    A_v = X_v times X_e for all edges e at the vertex v,     so the product of all A_v is L,

because every edge has two ends. An old Z check that shares qubits with L gets the edges of paths
that join these in pairs, and then it commutes with all A_v. Every cycle of the graph is a Z check,
too: a product of qubits in the state 0 that commutes with all A_v. For two surface codes and a
graph like a ladder, this is the usual surgery, with the rungs as the qubits between the patches.

**Distance.** An X logical operator of the joined code is one of the old code times X_e for the
edges between a set S of vertices and the others, on the qubits L' + S. Let m(S) be the number of
vertices in S, or outside of S if these are fewer. If at least m(S) or d edges leave every set S, it
has a weight of d or more. This is so if m(S) edges leave every S in every block's own graph, which
`_spread` proves, and if neighbouring blocks are joined by at least d edges that share no vertex: of
two neighbours, one with less than half and one with more than half of its qubits in S, together
with their joint always have as many edges on the border of S as the smaller of them has vertices.

A Z logical operator of the joined code is one of the old code on the old qubits, so its weight
cannot fall below d. The measured operator itself is a product of checks as long as the codes are
joined. (Williamson and Yoder, arXiv:2410.02213; Swaroop et al., arXiv:2410.03628.)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import NamedTuple

import numpy as np
import stim
from pymatching import Matching
from scipy.linalg import block_diag
from scipy.optimize import Bounds, LinearConstraint, milp

from ..bp_osd import BpOsd
from .families import surface_code
from .ldpc import CheckMatrices, Matrix, Schedule, _array, _binary, _integers
from .tracking import Span


class Joined(NamedTuple):
    """Codes that are joined.

    The qubits are those of the codes, one after the other, and the new ones.

    Attributes:
        code: The checks as long as they are joined.
        new: How many qubits are new.
        old: For every check, X checks first, the code and the number of the check that it
            continues, or (-1, 0) for a new one.
    """

    code: CheckMatrices
    new: int
    old: list[tuple[int, int]]


def joined(
    kind: str, codes: Sequence[CheckMatrices], operators: Sequence[Matrix], width: int | None = None
) -> Joined:
    """The codes, joined so that the product of these logical operators of the kind "X" or "Z", one
    for each code, is a product of checks.
    """
    return placed(kind, codes, operators, width)[0]


def placed(
    kind: str, codes: Sequence[CheckMatrices], operators: Sequence[Matrix], width: int | None = None
) -> tuple[Joined, Matrix | None]:
    """The same, and where the qubits stand, if the codes have places beside each other."""
    pieces = [grid for code in codes if (grid := _grid(code, kind)) is not None]
    if len(pieces) < len(codes):
        if width is not None:
            raise ValueError("only between surface codes there is a strip with a width")
        return _by_graph(kind, codes, operators), None
    return _by_strip(kind, codes, pieces, width)


# Any codes, by a code that is given


def by_region(
    kind: str,
    codes: Sequence[CheckMatrices],
    operators: Sequence[Matrix],
    region: CheckMatrices,
    places: Sequence[int] | None = None,
) -> Joined:
    """The same, but the joined code is given, with the number in it of every qubit of the old
    codes. By default these are the first ones.

    The new qubits begin and end in states that the checks of the other kind do not change. So what
    is measured are the products of checks of this kind without a new qubit, and the checks of the
    other kind on the old qubits alone. These must be products of old checks, and of the operator
    that is wanted.
    """
    size, same = sum(code.n for code in codes), "XZ".index(kind)
    first = np.arange(size) if places is None else _array(places)
    if (
        first.shape != (size,)
        or not np.issubdtype(first.dtype, np.integer)
        or len({*first.tolist()} & {*range(region.n)}) < size
    ):
        raise ValueError(
            f"places must have a different number below {region.n} for each of the {size} data "
            "qubits of the blocks: which qubit of the region it is"
        )
    order = np.append(first, np.setdiff1d(np.arange(region.n), first))
    checks = [np.asarray(h)[:, order].astype(np.uint8) for h in region[:2]]
    before = [block_diag(*(code[z] for code in codes)).astype(np.uint8) for z in (0, 1)]
    (product,) = _integers(np.concatenate(operators)[None])
    # new qubits have the highest bits
    mine, allowed = Span(_integers(checks[same])), Span([product, *_integers(before[same])])
    if mine.reduce(product)[0]:
        raise ValueError(
            f"this region does not measure the product: it is no product of its {kind} checks"
        )
    if more := [v for v in mine.basis() if v.bit_length() <= size and allowed.reduce(v)[0]]:
        raise ValueError(
            f"this region measures more than the product: also {kind} on the qubits "
            f"{_ones(more[0])} of the blocks"
        )
    allowed = Span(_integers(before[1 - same]))
    if more := [v for v in _integers(checks[1 - same][:, :size]) if allowed.reduce(v)[0]]:
        raise ValueError(
            f"this region measures more than the product: also {'ZX'[same]} on the qubits "
            f"{_ones(more[0])} of the blocks"
        )
    old: list[tuple[int, int]] = []
    for z, owner in enumerate(_owners(codes)):
        # a check that is the same on the old qubits keeps its ancilla
        known = {row.tobytes(): who for row, who in zip(before[z], owner)}
        old += [known.pop(row[:size].tobytes(), (-1, 0)) for row in checks[z]]
    schedule = None
    if region.schedule is not None:
        steps_x, steps_z = region.schedule
        schedule = steps_x[:, order], steps_z[:, order]
    positions = (
        None
        if region.positions is None
        else np.vstack(
            [np.asarray(region.positions)[: region.n][order], region.positions[region.n :]]
        )
    )
    return Joined(CheckMatrices(checks[0], checks[1], schedule, positions), region.n - size, old)


def _owners(codes: Sequence[CheckMatrices]) -> tuple[list[tuple[int, int]], ...]:
    """For all X checks and for all Z checks of these codes: which code it belongs to, and its number
    among the checks of this code, X checks first.
    """
    return (
        [(i, j) for i, code in enumerate(codes) for j in range(len(code.hx))],
        [(i, len(code.hx) + j) for i, code in enumerate(codes) for j in range(len(code.hz))],
    )


def _ones(v: int) -> list[int]:
    return [i for i in range(v.bit_length()) if v >> i & 1]


# Any codes, by a graph


def lightest(
    code: CheckMatrices, kind: str, operator: Matrix, without: Sequence[int] = (), tries: int = 24
) -> Matrix:
    """A light logical operator that does the same as this one: their product is a product of
    checks. A decoder looks for it, so it need not be the lightest of all, and it is never heavier
    than the given one. The qubits in `without` are left out, whatever the weight is then.
    """
    others, partners = (code.hz, code.logicals[1]) if kind == "X" else (code.hx, code.logicals[0])
    seen = np.vstack([others, partners]).astype(np.uint8)
    shot = (seen @ np.asarray(operator, np.uint8) % 2).astype(bool)[None]
    best, random = None if len(without) else np.flatnonzero(operator), np.random.default_rng(0)
    seen[:, list(without)] = 0
    columns = [" ".join(f"D{i}" for i in np.flatnonzero(column)) for column in seen.T]
    for _ in range(tries):  # with other preferences every time
        errors = [
            f"error({p:.6f}) {column} L{q}"
            for q, (p, column) in enumerate(zip(0.02 * random.random(code.n) + 0.002, columns))
            if column
        ]
        found = np.flatnonzero(
            BpOsd(
                stim.DetectorErrorModel(
                    "\n".join(
                        [*errors, f"detector D{len(seen) - 1}", f"logical_observable L{code.n - 1}"]
                    )
                )
            ).decode_batch(shot)[0]
        )
        best = found if best is None else min(best, found, key=len)
    result = np.zeros(code.n, np.uint8)
    result[best] = 1
    return result


def _by_graph(kind: str, codes: Sequence[CheckMatrices], operators: Sequence[Matrix]) -> Joined:
    same = "XZ".index(kind)
    checks = [block_diag(*(code[z] for code in codes)).astype(np.uint8) for z in (0, 1)]
    old = _owners(codes)
    light = [lightest(code, kind, operator) for code, operator in zip(codes, operators)]
    vertices = np.flatnonzero(np.concatenate(light))
    shared = checks[1 - same][:, vertices]
    edges: list[tuple[int, int]] = []
    before = first = 0
    for operator in light:
        size = int(operator.sum())
        edges += [
            (first + a, first + b)
            for a, b in _spread(size, _pairs(shared[:, first : first + size]))
        ]
        # a ladder to the block before
        edges += [(before + j, first + j) for j in range(min(first - before, size))]
        before, first = first, first + size

    graph = Matching()
    for e, (a, b) in enumerate(edges):
        graph.add_edge(a, b, fault_ids=e, weight=1)
    # the shortest ones that join the shared qubits of every check
    paths = graph.decode_batch(shared).astype(np.uint8)
    # products of the checks. Those without old qubits are cycles
    known = Span(_integers(np.hstack([paths, checks[1 - same]])))
    cycles = [
        c
        for c in sorted(_cycles(len(vertices), edges), key=lambda c: (c.bit_count(), c))
        if known.add(c)
    ]
    stars = np.zeros((len(vertices), checks[same].shape[1] + len(edges)), np.uint8)
    stars[range(len(vertices)), vertices] = 1
    for e, edge in enumerate(edges, checks[same].shape[1]):
        stars[edge, e] = 1
    checks[same] = np.vstack([np.pad(checks[same], ((0, 0), (0, len(edges)))), stars])
    checks[1 - same] = np.vstack(
        [
            np.hstack([checks[1 - same], paths]),
            np.pad(_binary(cycles, len(edges)), ((0, 0), (stars.shape[1] - len(edges), 0))),
        ]
    )
    old[same].extend([(-1, 0)] * len(stars))
    old[1 - same].extend([(-1, 0)] * len(cycles))
    return Joined(CheckMatrices(*checks), len(edges), old[0] + old[1])


def fill(letters: dict[int, str], checks: list[tuple[str, frozenset[int]]]) -> int:
    """Give more qubits the letter X or Z, so that many of these checks have only qubits with their
    letter. Returns how many.
    """
    certain = 0
    while checks := [
        (kind, on) for kind, on in checks if all(letters.get(i, kind) == kind for i in on)
    ]:
        kind, on = min(checks, key=lambda check: len(check[1] - letters.keys()))
        letters |= dict.fromkeys(on, kind)
        checks, certain = [check for check in checks if check[1] is not on], certain + 1
    return certain


def injection(code: CheckMatrices) -> str:
    """How to make the state S|+> of the logical qubit 0 from one qubit in this state: a letter for
    every data qubit, Y for this one, and X or Z for those that begin in + or 0.

    The qubit is where a logical X and a logical Z operator meet, and the others of these operators
    begin in + and in 0. So their product, the logical Y, is known. The rest is chosen so that many
    checks have a certain outcome in the first round: these detect errors at once.
    """
    checks = [
        (kind, frozenset(np.flatnonzero(row).tolist()))
        for kind, rows in zip("XZ", (code.hx, code.hz))
        for row in rows
    ]
    x, best = np.flatnonzero(lightest(code, "X", code.logicals[0][0])).tolist(), (-1, "")
    for q in x:
        # what can be corrected can be avoided
        z = np.flatnonzero(
            lightest(code, "Z", code.logicals[1][0], [i for i in x if i != q], 4)
        ).tolist()
        letters = {**dict.fromkeys(z, "Z"), **dict.fromkeys(x, "X"), q: "Y"}
        certain = fill(letters, checks)
        best = max(
            best,
            (certain, "".join(letters.get(i, "Z") for i in range(code.n))),
            key=lambda choice: choice[0],
        )
    return best[1]


def _pairs(shared: Matrix) -> list[tuple[int, int]]:
    """Edges with which every check of the other kind needs few of them: one for each pair of
    vertices that it shares.
    """
    found: dict[tuple[int, int], None] = {}
    for left in sorted((np.flatnonzero(row).tolist() for row in shared), key=len):
        while left:
            a = left.pop(0)
            b = next((b for b in left if (a, b) in found), left[0])
            left.remove(b)
            found[a, b] = None
    return list(found)


def _spread(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The graph with more edges, until every set S with at most half of the vertices has |S| edges
    to the others.
    """
    edges = list(edges)
    while (inside := _narrow(n, edges)) is not None:
        degree = Counter(v for edge in edges for v in edge)
        known = {frozenset(edge) for edge in edges}
        free = [
            (a, b)
            for a in np.flatnonzero(inside).tolist()
            for b in np.flatnonzero(~inside).tolist()
            if frozenset((a, b)) not in known
        ]
        a, b = min(
            free,
            key=lambda pair: (
                max(degree[pair[0]], degree[pair[1]]),
                degree[pair[0]] + degree[pair[1]],
                pair,
            ),
        )
        edges.append((min(a, b), max(a, b)))
    return edges


def _narrow(n: int, edges: list[tuple[int, int]]) -> Matrix | None:
    """The set S of at most n / 2 vertices that has the most vertices more than edges to the others,
    as a mask, or None if there is none.

    An integer program: x_v says whether v is in S, and y_e whether e leaves S.
    """
    if n < 2:
        return None
    m = len(edges)
    across = np.zeros((2 * m + 1, n + m))
    for e, (a, b) in enumerate(edges):  # y_e >= x_a - x_b and y_e >= x_b - x_a
        across[2 * e, [a, b, n + e]] = -1, 1, 1
        across[2 * e + 1, [a, b, n + e]] = 1, -1, 1
    across[-1, :n] = 1
    low, high = np.append(np.zeros(2 * m), 1), np.append(np.full(2 * m, np.inf), n // 2)
    best = milp(
        np.append(-np.ones(n), np.ones(m)),
        constraints=LinearConstraint(across, low, high),
        integrality=np.ones(n + m),
        bounds=Bounds(0, 1),
    )
    if best.status != 0:
        raise RuntimeError(f"the graph for the surgery could not be checked: {best.message}")
    inside = best.x[:n] > 0.5
    leaving = sum(inside[a] != inside[b] for a, b in edges)
    return inside if leaving < inside.sum() else None


def _cycles(n: int, edges: list[tuple[int, int]]) -> set[int]:
    """Cycles of a connected graph, as sets of edges, one bit for each.

    The shortest ones that generate all others are among them (Horton).
    """
    near: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for e, (a, b) in enumerate(edges):
        near[a].append((b, e))
        near[b].append((a, e))
    found = set()
    for root in range(n):
        path, ring = {root: 0}, [root]
        for v in ring:  # breadth first: it grows while it is read
            for w, e in near[v]:
                if w not in path:
                    path[w] = path[v] | 1 << e
                    ring.append(w)
        found |= {path[a] ^ path[b] ^ 1 << e for e, (a, b) in enumerate(edges)}
    return found - {0}


# Surface codes


@cache
def _rectangle(n: int, height: int) -> CheckMatrices:
    return surface_code(height, n // height)


def _shape(code: CheckMatrices) -> tuple[int, int, bool] | None:
    """Height and width of a surface code, and whether its X and Z checks are exchanged."""
    for height in range(2, code.n // 2 + 1):
        if code.n % height == 0:
            other = _rectangle(code.n, height)
            for swapped in False, True:
                if all(
                    np.array_equal(ours, theirs)
                    for ours, theirs in zip((code.hx, code.hz), other[:2][:: -1 if swapped else 1])
                ):
                    return height, code.n // height, swapped
    return None


def _schedule(code: CheckMatrices) -> Schedule:
    """The schedule of a surface code. One without a schedule gets that of `surface_code`."""
    if code.schedule is not None:
        return code.schedule
    shape = _shape(code)
    assert shape is not None
    height, _, swapped = shape
    x, z = _schedule(_rectangle(code.n, height))
    return (z, x) if swapped else (x, z)


def quarter_turn(code: CheckMatrices) -> tuple[CheckMatrices, Matrix]:
    """The surface code with the checks of this one after a turn by 90 degrees, and the order of its
    data qubits. One that is not rotated is mirrored.
    """
    shape = _shape(code)
    if shape is None:
        try:
            return CheckMatrices(
                code.hz, code.hx, None if code.schedule is None else code.schedule[::-1]
            ), reflection(code)
        except ValueError:
            raise ValueError(
                "only a surface code can be turned by itself: give the order of the data qubits"
            ) from None
    height, width, swapped = shape
    if height % 2 == width % 2 == 0:
        raise ValueError(
            f"a surface code with {height} x {width} data qubits looks different after a turn, "
            "because both numbers are even"
        )
    # to the left or to the right, so that X checks come to the places of Z checks
    turns = 1 if width % 2 else -1
    code = _rectangle(code.n, width)
    return CheckMatrices(code.hx, code.hz, code.schedule) if swapped else CheckMatrices(
        code.hz, code.hx, _schedule(code)[::-1]
    ), np.rot90(np.arange(code.n).reshape(height, width), turns).ravel()


def reflection(code: CheckMatrices) -> Matrix:
    """The exchange of rows and columns in a product of one classical code with itself, such as the
    surface code that is not rotated.
    """
    for m in range(2, code.n):
        r = round((code.n - m * m) ** 0.5) if code.n >= m * m else -1
        if r >= 0 and m * m + r * r == code.n:
            fold = np.concatenate(
                [
                    np.arange(m * m).reshape(m, m).T.ravel(),
                    m * m + np.arange(r * r).reshape(r, r).T.ravel(),
                ]
            )
            if {tuple(row) for row in code.hx[:, fold].tolist()} == {
                tuple(row) for row in code.hz.tolist()
            }:
                return fold
    raise ValueError(
        "no way to fold this code is known: give the permutation of its data qubits that exchanges "
        "X and Z checks"
    )


# The corners of a face at the steps 1 to 4, as in `surface_code`, if the measured operator is a
# column
MEASURED, OTHER = ((1, 1), (1, 0), (0, 1), (0, 0)), ((1, 1), (0, 1), (1, 0), (0, 0))


def _grid(code: CheckMatrices, kind: str) -> tuple[Matrix, int] | None:
    """The data qubits of a surface code in rows and columns, so that the logical operator of this
    kind is a column, and whether the checks of this kind are the faces (r, c) with r + c even (0)
    or odd (1).
    """
    shape = _shape(code)
    if shape is None:
        return None
    height, width, swapped = shape
    grid = np.arange(code.n).reshape(height, width)
    return (grid, 0) if (kind == "Z") != swapped else (grid.T, 1)


def _by_strip(
    kind: str, codes: Sequence[CheckMatrices], pieces: list[tuple[Matrix, int]], width: int | None
) -> tuple[Joined, Matrix]:
    """Surface codes that are joined by a strip of new qubits, for the product of their logical
    operators of this kind.

    The blocks lie on the left and on the right of the strip, in turns. The new checks of this kind
    are all faces with qubits of the strip. A qubit of the strip is in two of them, and one at the
    edge of a block in one. So their product is that of the operators at these edges.
    """
    if width is None:
        least = 2 * max(len(grid) for grid, _ in pieces) - 1 if len(pieces) > 2 else 1
        for some in least, least + 1:  # one of them fits to the pattern of the faces
            try:
                return _by_strip(kind, codes, pieces, some)
            except ValueError:
                pass
        raise ValueError("no strip of new qubits fits between these blocks")
    at: dict[tuple[int, int], int] = {}  # place -> data qubit
    ends, offset = [0, 0], 0
    first: list[int] = []
    edges: set[int] = set()
    for i, (grid, parity) in enumerate(pieces):
        side = i % 2
        column = width if side else -grid.shape[1]
        row = ends[side] + (ends[side] + column + parity) % 2
        ends[side] = row + len(grid) + 1
        first.append(row)
        edges |= {offset + int(q) for q in grid[:, 0 if side else -1]}
        at |= {(row + r, column + c): offset + int(q) for (r, c), q in np.ndenumerate(grid)}
        offset += grid.size
    rows = [r for r, _ in at]
    strip = [(r, c) for r in range(min(rows), max(rows) + 1) for c in range(width)]
    new = {place: offset + i for i, place in enumerate(strip)}

    def face(r: int, c: int, corners: tuple[tuple[int, int], ...]) -> dict[int, int]:
        """The qubits of a face, and when it has its gates with them."""
        return {
            place[q]: step
            for step, (down, right) in enumerate(corners, 1)
            if (q := (r + down, c + right)) in place
        }

    place = at | new
    lonely = [
        q
        for q in strip
        if any(
            len(face(q[0] - a, q[1] - b, MEASURED)) == 1
            for a, b in MEASURED
            if (q[0] - a + q[1] - b) % 2 == 0
        )
    ]
    for q in lonely:  # corners of the strip that would be measured alone
        del new[q]
    new = {q: offset + i for i, q in enumerate(new)}
    place = at | new
    faces = sorted({(r - a, c - b) for r, c in new for a, b in MEASURED})
    measured = [face(r, c, MEASURED) for r, c in faces if (r + c) % 2 == 0]
    times = Counter(q for check in measured for q in check)
    if (
        len(pieces) == 2
        and first[0] != first[1]
        or times != Counter([*edges, *new.values(), *new.values()])
    ):
        raise ValueError(f"a strip of {width} columns does not fit between these blocks")
    starts = np.cumsum([0, *(code.n for code in codes)])
    which = "XZ".index(kind)
    # checks of the kind, and the others
    old: list[list[tuple[dict[int, int], tuple[int, int]]]] = [[], []]
    for i, code in enumerate(codes):
        for z, steps in enumerate(_schedule(code)):
            for j, row in enumerate(steps):
                old[z != which].append(
                    (
                        {int(starts[i]) + int(q): int(row[q]) for q in np.flatnonzero(row)},
                        (i, j + z * len(code.hx)),
                    )
                )
    others = {frozenset(check): (check, origin) for check, origin in old[1]}
    for r, c in faces:
        if (r + c) % 2:
            check = face(r, c, OTHER)
            before = frozenset(q for q in check if q < offset)
            if len(check) > 1 and all(len(check.keys() & m.keys()) % 2 == 0 for m in measured):
                others[before or frozenset(check)] = (
                    check,
                    others[before][1] if before in others else (-1, 0),
                )
    kinds = [[*old[0], *((m, (-1, 0)) for m in measured)], [*others.values()]]
    matrices = []
    for checks in kinds:
        matrix = np.zeros((len(checks), offset + len(new)), np.int32)
        for line, (check, _) in zip(matrix, checks):
            line[list(check)] = list(check.values())
        matrices.append(matrix)
    order = (0, 1) if kind == "X" else (1, 0)
    hx, hz = (matrices[i] for i in order)
    code = CheckMatrices((hx > 0).astype(np.uint8), (hz > 0).astype(np.uint8), (hx, hz))
    return (
        Joined(code, len(new), [origin for i in order for _, origin in kinds[i]]),
        np.array([(c, r) for (r, c), _ in sorted(place.items(), key=lambda x: x[1])]),
    )
