"""Finds a certificate for the distance of a code, or an error that shows that it is smaller.

`evidence` is for the lower end, and `light` for the upper end.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, product
from math import comb
from random import Random
from typing import TypeAlias

from ._algebra import Group, Word, plain, weight

MOST = 25_000
"""A table has at most so many errors. Lean computes with each of them, and needs about 100 kB for one."""
ROUNDS = 40
"""How often the copies of a logical operator may move to get out of each other's way."""
WORK = 30_000_000
"""The search for a light operator adds about so many rows. This takes some seconds."""


@dataclass(frozen=True)
class Tables:
    """What the checks see for each error on up to d/2 qubits, and what the error then does to the logical qubits.

    Attributes:
        d: The distance.
        inner, outer: Every error on fewer than d qubits is the product of one on `inner` and one on `outer`
            qubits.
        parts: One part for all errors, or two: for X errors and for Z errors. Each has for every qubit, the last
            one first, what an error can do there, and then the table. All of these are numbers whose bits are the
            checks and the logical operators that anticommute with the error.
        checks: The number of checks. They are the lowest bits.
        number: How many errors were looked at.
    """

    d: int
    inner: int
    outer: int
    parts: tuple[tuple[tuple[tuple[int, ...], ...], dict[int, int]], ...]
    checks: int
    number: int

    @property
    def rule(self) -> str:
        return "C-halves" if len(self.parts) == 2 else "C-search"

    def lean(self) -> tuple[list[str], str]:
        """Definitions, and then the proof."""
        out, steps = [], []
        for i, (columns, table) in enumerate(self.parts):
            rows = ", ".join(f"[{', '.join(map(hex, o))}]" for o in columns)
            out += [
                f"def columns{i} : List (List ℕ) := [{rows}]",
                f"def table{i} : Tree := {_tree(sorted(table.items()))}",
            ]
        count = range(len(self.parts))
        tables, columns_ = (" ".join(f"{name}{i}" for i in count) for name in ("table", "columns"))
        steps = ["(by decide +kernel)"] * (4 if len(self.parts) == 2 else 2)
        kind = "halves" if len(self.parts) == 2 else "search"
        proof = f"Sheet.C_{kind} {tables} {self.inner} {self.outer} {columns_} {' '.join(steps)}"
        return out, proof

    def __str__(self) -> str:
        kinds = " (X errors and Z errors apart)" if len(self.parts) == 2 else ""
        return (
            f"all {self.number} errors on up to {self.outer} qubit{'s' * (self.outer != 1)}{kinds} are in "
            "a table. Those that look the same to the checks do the same to the logical qubits. So the "
            f"product of two such errors does nothing if no check sees it, and every error on fewer than "
            f"{self.d} qubits is such a product"
        )


@dataclass(frozen=True)
class Copies:
    """For every logical operator `d` copies, no two of them on the same qubit.

    Attributes:
        d: The distance.
        of: For every logical operator, and for each copy, the checks in the product. They are the bits of a number.
    """

    d: int
    of: tuple[tuple[int, ...], ...]
    rule = "C-copies"

    def lean(self) -> tuple[list[str], str]:
        """Definitions, and then the proof."""
        rows = ",\n    ".join(f"[{', '.join(map(hex, row))}]" for row in self.of)
        given = [
            "/-- For every logical operator, and for each copy of it, which checks are in the product. -/",
            f"def copies : List (List ℕ) := [{rows}]",
        ]
        return given, "Sheet.C_copies 1 copies (by decide +kernel)"

    def __str__(self) -> str:
        return (
            f"every logical operator has {self.d} copies, which are products with checks, and no two of them "
            f"are on the same qubit. An error that changes the logical qubit has to touch each copy, so it "
            f"is on at least {self.d} qubits"
        )


Evidence: TypeAlias = Tables | Copies


def _tree(rows: Sequence[tuple[int, int]]) -> str:
    """A search tree in Lean."""
    if not rows:
        return ".leaf"
    middle = len(rows) // 2
    key, value = rows[middle]
    return f"(.node {_tree(rows[:middle])} {key:#x} {value:#x} {_tree(rows[middle + 1 :])})"


def separate(checks: Sequence[Word]) -> bool:
    """Whether every check has only X or only Z."""
    return all(not s.x or not s.z for s in checks)


def tables(n: int, d: int, checks: Sequence[Word], logical: Sequence[Word]) -> Tables | Word | None:
    """The certificate, or an error on fewer than d qubits that no check sees and that changes a logical qubit, or
    None if there are too many errors.
    """
    rows, m = [*checks, *logical], len(checks)
    inner, outer = (d - 1) // 2, d // 2
    letters = [[Word(0, 1, 0), Word(0, 0, 1), Word(0, 1, 1)]]
    if separate(checks):
        letters = [letters[0][:1], letters[0][1:2]]
    if sum(comb(n, w) * len(letters[0]) ** w for w in range(outer + 1)) > MOST:
        return None

    def does(p: Word, q: int) -> int:
        """What the error `p` does on the qubit `q`."""
        return sum(1 << i for i, r in enumerate(rows) if ((r.z >> q & p.x) + (r.x >> q & p.z)) % 2)

    parts, number = [], 0
    worst: Word | None = None
    for some in letters:
        columns = [tuple(does(p, q) for p in some) for q in range(n)]
        table: dict[int, tuple[int, Word]] = {}
        for size, error, value in _errors(columns, some, outer):
            number += 1
            low = value & (1 << m) - 1
            if low not in table:
                if size <= inner:
                    table[low] = value, error
            elif table[low][0] != value:
                bad = plain(error * table[low][1])
                if worst is None or weight(bad) < weight(worst):
                    worst = bad
        parts.append((tuple(reversed(columns)), {k: v for k, (v, _) in table.items()}))
    return worst or Tables(d, inner, outer, tuple(parts), m, number)


def _errors(
    columns: Sequence[tuple[int, ...]], letters: Sequence[Word], most: int
) -> Iterator[tuple[int, Word, int]]:
    """All errors on 0, 1, ..., `most` qubits, and what they do."""
    for size in range(most + 1):
        for qubits in combinations(range(len(columns)), size):
            for kinds in product(range(len(letters)), repeat=size):
                value = x = z = 0
                for q, i in zip(qubits, kinds):
                    value ^= columns[q][i]
                    x, z = x | letters[i].x << q, z | letters[i].z << q
                yield size, Word(0, x, z), value


class _Graph:
    """The checks as points, and X and Z on each qubit as lines between the checks that see them.

    The last point is the border. A line goes there if fewer than two checks see the error. A way that comes back to
    where it began is an operator that no check sees.
    """

    def __init__(self, n: int, checks: Sequence[Word], logical: Sequence[Word]) -> None:
        self.n, self.border, self.classes = n, len(checks), 1 << len(logical)
        self.lines: list[list[tuple[int, int, int, Word]]] = [[] for _ in range(self.border + 1)]
        self.good = True  # no error is seen by more than two checks
        for q in range(n):
            for error in (Word(0, 1 << q, 0), Word(0, 0, 1 << q)):
                seen = [i for i, s in enumerate(checks) if not s.commutes(error)]
                self.good &= len(seen) <= 2
                a, b = (*seen, self.border, self.border)[:2]
                kind = self.kind(error, logical)
                self.lines[a].append((b, kind, q, error))
                if a != b:
                    self.lines[b].append((a, kind, q, error))

    @staticmethod
    def kind(error: Word, logical: Sequence[Word]) -> int:
        """The logical operators that anticommute with it, as the bits of a number."""
        return sum(1 << i for i, p in enumerate(logical) if not p.commutes(error))

    def near(self, qubits: int) -> list[int]:
        """The points with a line on these qubits."""
        return [v for v, row in enumerate(self.lines) if any(qubits >> q & 1 for _, _, q, _ in row)]

    def ways(self, start: int, cost: Sequence[int]) -> dict[int, tuple[int, Word]]:
        """For every kind the cheapest way from `start` back to `start` (Dijkstra)."""
        far = {start * self.classes: 0}
        back: dict[int, tuple[int, Word]] = {}
        queue, done = [(0, start * self.classes)], set[int]()
        while queue:
            length, here = heappop(queue)
            if here in done:
                continue
            done.add(here)
            v, kind = divmod(here, self.classes)
            for w, more, q, error in self.lines[v]:
                there, new = w * self.classes + (kind ^ more), length + cost[q]
                if new < far.get(there, new + 1):
                    far[there], back[there] = new, (here, error)
                    heappush(queue, (new, there))
        out = {}
        for kind in range(1, self.classes):
            here, word = start * self.classes + kind, Word()
            if here in far:
                length = far[here]
                while here in back and here != start * self.classes:
                    here, error = back[here]
                    word *= error
                out[kind] = length, plain(word)
        return out


def copies(
    n: int, d: int, checks: Sequence[Word], xs: Sequence[Word], zs: Sequence[Word]
) -> Copies | Word | None:
    """The certificate, or an error on fewer than d qubits that no check sees and that changes a logical qubit, or
    None.

    It is looked for if each X and each Z on one qubit is seen by at most two checks, as in surface codes. Then a
    logical operator is a way through the graph of the checks.
    """
    logical = [*xs, *zs]
    if not 0 < len(logical) <= 6:
        return None
    graph = _Graph(n, checks, logical)
    if not graph.good:
        return None
    flat = [1] * n
    every = {v for p in logical for v in graph.near(p.qubits)}
    light = [way for v in sorted(every) for _, way in graph.ways(v, flat).values()]
    least = min(light, key=weight)
    if weight(least) < d:
        return least
    group, out = Group(n, checks), []
    for p, other in zip(logical, [*zs, *xs]):
        # every copy anticommutes with `other`, so it goes through one of these points
        points, kind = graph.near(other.qubits), graph.kind(p, logical)
        found = _apart(graph, points, kind, d)
        if found is None:
            return None
        out.append(tuple(group.add(r * p) or 0 for r in found))
    return Copies(d, tuple(out))


def _apart(graph: _Graph, points: Sequence[int], kind: int, d: int) -> list[Word] | None:
    """`d` operators of this kind, no two of them on the same qubit.

    Each one in turn takes the cheapest way. A qubit that others use is expensive, and more so in every round.
    """
    used, past = [0] * graph.n, [1] * graph.n
    rows = [Word()] * d
    for turn in range(ROUNDS):
        for i in range(d):
            for q in range(graph.n):
                used[q] -= rows[i].qubits >> q & 1
            cost = [h * (1 + u * (turn + 1)) for h, u in zip(past, used)]
            found = [ways[kind] for v in points if kind in (ways := graph.ways(v, cost))]
            rows[i] = min(found, key=lambda way: way[0])[1]
            for q in range(graph.n):
                used[q] += rows[i].qubits >> q & 1
        if turn == 0 and sum(map(weight, rows[:1])) * d > graph.n:
            return None  # there is no room for them
        if max(used) <= 1:
            return rows
        past = [h + (u > 1) for h, u in zip(past, used)]
    return None


def evidence(
    n: int, d: int, checks: Sequence[Word], xs: Sequence[Word], zs: Sequence[Word]
) -> Evidence | Word | None:
    """A certificate for the distance d, or an error that shows that it is smaller, or None."""
    return copies(n, d, checks, xs, zs) or tables(n, d, checks, [*xs, *zs])


def light(
    n: int,
    d: int,
    checks: Sequence[Word],
    xs: Sequence[Word],
    zs: Sequence[Word],
    most: int = MOST,
) -> Word | None:
    """An operator on at most d qubits that no check sees and that changes a logical qubit, if one is found.

    X̄ and Z̄ are the first ones to look at. The others are looked for in random order: each qubit is taken away
    from all operators but one, as long as this is possible, and what is left is on few qubits. This is done at
    most `most` times.
    """
    logical = [*xs, *zs]
    best = min(logical, key=weight, default=None)
    if best is None or weight(best) <= d:
        return best
    if sure := evidence(n, d + 1, checks, xs, zs):
        return sure if isinstance(sure, Word) else None
    rows = [[p.x | p.z << n for p in (*checks, *logical)]]
    if separate(
        checks
    ):  # the X part and the Z part of such an operator are operators of this kind, too
        rows = [[r & (1 << n) - 1 for r in rows[0]], [r >> n << n for r in rows[0]]]
    rng, order = Random(1), list(range(n))
    rows = [_free(r) for r in rows]
    for _ in range(min(most, max(10, WORK // sum(len(r) ** 2 for r in rows)))):
        rng.shuffle(order)
        for some in rows:
            _clear(some, [b for q in order for b in (q, q + n)])
            for row in some:
                p = plain(Word(0, row & (1 << n) - 1, row >> n))
                if weight(p) <= d and not all(p.commutes(q) for q in logical):
                    return p
    return None


def _free(rows: Sequence[int]) -> list[int]:
    """Independent rows with the same sums."""
    found: list[int] = []
    for row in rows:
        for other in found:
            row = min(row, row ^ other)
        if row:
            found.append(row)
    return found


def _clear(rows: list[int], bits: Sequence[int]) -> None:
    """Gauss and Jordan: each of these bits stays in only one row, as long as there are rows."""
    done = 0
    for b in bits:
        i = next((i for i in range(done, len(rows)) if rows[i] >> b & 1), None)
        if i is None:
            continue
        own = rows[i]
        rows[i], rows[done] = rows[done], own
        for j, row in enumerate(rows):
            if row >> b & 1 and j != done:
                rows[j] = row ^ own
        done += 1
        if done == len(rows):
            return
