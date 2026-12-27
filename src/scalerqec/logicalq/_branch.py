"""Proves the distance of larger codes by a search that ends early, or finds an error that shows that it is smaller.

`verified/prob/LogicalQ/Branch.lean` has the same search and the proof that it is right.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

from ._algebra import Group, Word, plain

MOST = 500_000
"""A search may visit so many places. Lean's kernel needs about one second for 1500 of them."""
PART = 12_000
"""Each part of a search has about so many places. It is a theorem of its own, so that Lean can free the memory."""
STEPS = 5
"""The plan of a search has at most so many steps."""


class TooLong(Exception):
    """The search has too many places."""


def _bits(row: int) -> list[int]:
    return [i for i in range(row.bit_length()) if row >> i & 1]


def _moved(row: int, to: Sequence[int]) -> int:
    """The same bits on other places."""
    return sum(1 << to[q] for q in _bits(row))


class _Rows:
    """Rows of bits: the checks first, then the logical operators."""

    def __init__(self, n: int, checks: Sequence[int], logical: Sequence[int]) -> None:
        self.checks, self.logical = list(checks), list(logical)
        self.groups = []
        for rows in (self.checks, [*self.checks, *self.logical]):
            group, places = Group(n), list[int]()
            for i, row in enumerate(rows):
                if group.add(Word(0, row, 0)) is None:
                    places.append(i)
            self.groups.append((group, places))

    def made_of(self, row: int, logical: bool) -> int | None:
        """Which rows give this row, if they are added in binary? Without `logical` only checks may be used."""
        group, places = self.groups[logical]
        rest, used = group._reduced(Word(0, row, 0))
        return None if rest else sum(1 << places[i] for i in _bits(used))

    @property
    def all(self) -> list[int]:
        return [*self.checks, *self.logical]


@dataclass(frozen=True)
class Move:
    """The qubits move to other places, and what an error does changes with them.

    Attributes:
        there, back: The new place of every qubit, and the old one.
        a, b: For each bit of what an error does: what it becomes after the move, and before it.
    """

    there: tuple[int, ...]
    back: tuple[int, ...]
    a: tuple[int, ...]
    b: tuple[int, ...]

    @classmethod
    def of(cls, there: Sequence[int], old: _Rows, new: _Rows) -> Move | None:
        """None if a check does not become a product of checks."""
        back = [0] * len(there)
        for q, p in enumerate(there):
            back[p] = q
        matrices = []
        for to, rows, others in ((back, new, old), (there, old, new)):
            columns = [0] * len(others.all)
            for j, row in enumerate(rows.all):
                used = others.made_of(_moved(row, to), logical=j >= len(rows.checks))
                if used is None:
                    return None
                for i in _bits(used):
                    columns[i] |= 1 << j
            matrices.append(tuple(columns))
        return cls(tuple(there), tuple(back), *matrices)

    def lean(self) -> str:
        return (
            "⟨" + ",\n    ".join(_numbers(r) for r in (self.there, self.back, self.a, self.b)) + "⟩"
        )


def _numbers(row: Sequence[int]) -> str:
    return "[" + ", ".join(hex(v) if v > 9 else str(v) for v in row) + "]"


def _shifts(n: int) -> Iterator[tuple[int, int, int]]:
    """The qubits as a few blocks, and each block as a rectangle: (blocks, rows, columns)."""
    for blocks in range(1, n // 2 + 1):
        if n % blocks == 0:
            size = n // blocks
            for rows in range(1, size + 1):
                if size % rows == 0 and (rows, size // rows) != (size, 1):
                    yield blocks, rows, size // rows


@dataclass(frozen=True)
class Kind:
    """The search for one kind of errors: only X, or only Z.

    Attributes:
        checks, logical: The rows that see these errors. A bit is a qubit.
        products: Each row of `checks` is this product of the checks of the code.
        moves: Symmetries of the code. Each qubit but the first one of an orbit has a move to a smaller number.
        orbit: For each qubit the number of its orbit.
        starts: For each orbit the first qubit, and which qubits are then forbidden.
        steps: How many steps of the search are in the plan.
        parts: How many ends of the plan are in each part.
        places: How many places the search has.
    """

    checks: tuple[int, ...]
    logical: tuple[int, ...]
    products: tuple[int, ...]
    moves: tuple[Move, ...]
    orbit: tuple[int, ...]
    starts: tuple[tuple[int, int], ...]
    steps: int
    parts: tuple[int, ...]
    places: int


class _Search:
    """The search of `Branch.lean`, step by step the same."""

    def __init__(self, n: int, rows: _Rows, most: int) -> None:
        self.end = most
        self.low = (1 << len(rows.checks)) - 1
        self.columns = [sum((r >> q & 1) << i for i, r in enumerate(rows.all)) for q in range(n)]
        self.near = [_bits(r) for r in rows.checks]
        self.most = max((c & self.low).bit_count() for c in self.columns)
        self.places = 0
        self.sizes: dict[tuple[int, int, int], int] = {}

    def go(self, k: int, v: int, f: int, steps: int) -> int:
        """An error that no check sees and that changes a logical qubit, as bits, or 0.

        `k` more qubits, the chosen ones do `v`, and those in `f` are forbidden. The sizes of the first `steps` steps
        are kept.
        """
        before, key = self.places, (k, v, f)
        self.places += 1
        if self.places > self.end:
            raise TooLong
        s = v & self.low
        if s and k and s.bit_count() <= self.most * k:
            for q in self.near[(s & -s).bit_length() - 1]:
                if not f >> q & 1:
                    f |= 1 << q
                    w = v ^ self.columns[q]
                    if not w & self.low and w:
                        return 1 << q
                    if found := self.go(k - 1, w, f, steps - 1):
                        return found | 1 << q
        if steps >= 0:
            self.sizes[key] = self.places - before
        return 0

    def plan(self, steps: int, k: int, v: int, f: int) -> Iterator[tuple[int, int, int]]:
        """What remains to be done after some steps."""
        s = v & self.low
        if not steps or not k or not s:
            yield k, v, f
            return
        for q in self.near[(s & -s).bit_length() - 1]:
            if not f >> q & 1:
                f |= 1 << q
                yield from self.plan(steps - 1, k - 1, v ^ self.columns[q], f)


def _symmetries(
    n: int, checks: Sequence[int], logical: Sequence[int], order: int = 1
) -> tuple[_Rows, list[Move], list[int]]:
    """Shifts of the qubits that keep the code, all checks that they make, and for each qubit the first one of its
    orbit.
    """
    group = Group(n, [Word(0, r, 0) for r in checks])
    for blocks, rows, columns in _shifts(n):
        shifts = []
        if rows > 1:
            shifts.append(
                [
                    b * rows * columns + (i - 1) % rows * columns + j
                    for b, i, j in _grid(blocks, rows, columns)
                ]
            )
        if columns > 1:
            shifts.append(
                [
                    b * rows * columns + i * columns + (j - 1) % columns
                    for b, i, j in _grid(blocks, rows, columns)
                ]
            )
        if all(not group._reduced(Word(0, _moved(r, to), 0))[0] for to in shifts for r in checks):
            every, new = list(checks), list(checks)
            while new:
                new = [
                    r
                    for r in dict.fromkeys(_moved(r, to) for to in shifts for r in new)
                    if r not in every
                ]
                every += new
            all_ = _Rows(n, every[::order], logical)
            moves = [g for to in shifts if (g := Move.of(to, all_, all_))]
            size = rows * columns
            # a shift that keeps the checks of one kind, but not the logical operators, is no symmetry of the code
            if len(moves) == len(shifts):
                return all_, moves, [q - q % size for q in range(n)]
    return _Rows(n, checks[::order], logical), [], list(range(n))


def _grid(blocks: int, rows: int, columns: int) -> Iterator[tuple[int, int, int]]:
    return ((b, i, j) for b in range(blocks) for i in range(rows) for j in range(columns))


def _mirrored(n: int, old: _Rows, new: _Rows) -> Move | None:
    """A move that makes the checks of one kind to those of the other."""
    for blocks, rows, columns in _shifts(n):
        size = rows * columns
        for order in {tuple(range(blocks)), tuple(reversed(range(blocks)))}:
            for sign in (-1, 1):
                to = [
                    order[b] * size + sign * i % rows * columns + sign * j % columns
                    for b, i, j in _grid(blocks, rows, columns)
                ]
                if (move := Move.of(to, old, new)) and Move.of(move.back, new, old):
                    return move
    return None


def _kind(
    n: int, d: int, checks: Sequence[int], logical: Sequence[int]
) -> tuple[Kind, _Rows] | int:
    """The search for one kind of errors, or an error. The checks are tried in both orders, and the shorter search
    is taken.
    """
    best, most = None, MOST
    for order in (-1, 1):
        try:
            found = _one_kind(n, d, checks, logical, order, most)
        except TooLong:
            continue
        if isinstance(found, int):
            return found
        best, most = found, found[0].places - 1
    if best is None:
        raise TooLong
    return best


def _one_kind(
    n: int, d: int, checks: Sequence[int], logical: Sequence[int], order: int, most: int
) -> tuple[Kind, _Rows] | int:
    """The search with the checks in this order."""
    some = [r for r in checks if r]
    rows, moves, first = _symmetries(n, some, [r for r in logical if r], order)
    search = _Search(n, rows, most)
    orbit = {q: i for i, q in enumerate(sorted(set(first)))}
    starts, begin, forbidden = [], [], 0
    for q in orbit:
        starts.append((q, forbidden | 1 << q))
        forbidden |= sum(1 << p for p in range(n) if first[p] == q)
    for q, f in starts:
        v = search.columns[q]
        if not v & search.low and v:
            return 1 << q
        if found := search.go(d - 2, v, f, STEPS):
            return found | 1 << q
        begin.append((d - 2, v, f))
    # as few steps as possible, but no part is too long
    for steps in range(STEPS + 1):
        sizes = [search.sizes.get(x, 1) for b in begin for x in search.plan(steps, *b)]
        if max(sizes) <= PART:
            break
    parts, count, size = list[int](), 0, 0
    for s in sizes:
        if count and size + s > PART:
            parts.append(count)
            count, size = 0, 0
        count, size = count + 1, size + s
    products = _Rows(n, checks, [])
    used = [products.made_of(r, logical=False) or 0 for r in rows.checks]
    label = tuple(orbit[q] for q in first)
    return Kind(
        tuple(rows.checks),
        tuple(rows.logical),
        tuple(used),
        tuple(moves),
        label,
        tuple(starts),
        steps,
        (*parts, count),
        search.places,
    ), rows


@dataclass(frozen=True)
class Branches:
    """A search for a smallest error that no check sees and that changes a logical qubit, and it finds none.

    Attributes:
        n, d: The number of qubits, and the distance.
        x: The search for X errors.
        z: The search for Z errors, or a move of the qubits that makes them X errors.
    """

    n: int
    d: int
    x: Kind
    z: Kind | tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], Move]
    rule: ClassVar[str] = "C-branch"
    module: ClassVar[str] = "LogicalQ.Branch"

    def lean(self) -> tuple[list[str], str]:
        """Definitions and theorems, and then the proof."""
        out = self._search(0, self.x)
        if isinstance(self.z, Kind):
            out += self._search(1, self.z)
        else:
            checks, logical, products, move = self.z
            out += self._rows(1, checks, logical, products) + [
                f"def mirror : Branch.Move := {move.lean()}",
                f"theorem tight1 : Branch.Tight (column (checks1 ++ logical1)) {self.n} checks1.length {self.d} :=",
                "  tight0.move (g := mirror) (by decide +kernel)",
            ]
        return out, (
            "Sheet.C_branch checks0 logical0 products0 checks1 logical1 products1 (by decide +kernel) (by decide +kernel) tight0 tight1"
        )

    @staticmethod
    def _rows(
        i: int, checks: Sequence[int], logical: Sequence[int], products: Sequence[int]
    ) -> list[str]:
        return [
            f"def {name}{i} : List ℕ := {_numbers(row)}"
            for name, row in (("checks", checks), ("logical", logical), ("products", products))
        ]

    def _search(self, i: int, kind: Kind) -> list[str]:
        """The theorem that the search ends well for this kind of errors."""
        m, r = len(kind.checks), max(c.bit_count() for c in kind.checks)
        w = m + len(kind.logical)
        columns = [
            sum((c >> q & 1) << j for j, c in enumerate((*kind.checks, *kind.logical)))
            for q in range(self.n)
        ]
        base = self.n.bit_length()
        near = []
        for c in kind.checks:
            row = _bits(c)
            near.append(_packed([*row, *row[-1:] * (r - len(row))], base))
        most = max((c & (1 << m) - 1).bit_count() for c in columns)
        size = -(-m // 8)
        numbers = {
            "P": 1 << m, "w": w, "W": 1 << w, "cols": _packed(columns, w), "r": r, "b": 1 << base, "u": r * base,
            "U": 1 << r * base, "adj": _packed(near, r * base), "c": most,
            **{name: _packed([v] * size, 8) for name, v in (("A", 85), ("B", 51), ("C", 15))},
        }  # fmt: skip
        out = self._rows(i, kind.checks, kind.logical, kind.products)
        out += [
            f"def data{i} : Branch.Data where",
            *(f"  {name} := nat_lit {value}" for name, value in numbers.items()),
            f"def moves{i} : List Branch.Move := [{', '.join(g.lean() for g in kind.moves)}]",
            f"def orbit{i} : List ℕ := {_numbers(kind.orbit)}",
            f"def starts{i} : List (ℕ × ℕ) := [{', '.join(f'({q}, {f:#x})' for q, f in kind.starts)}]",
            f"noncomputable def plan{i} : List (ℕ × ℕ × ℕ) :=",
            f"  starts{i}.flatMap fun p => data{i}.plan {kind.steps} ({self.d} - 2) (data{i}.does p.1) p.2",
        ]
        done, ends = 0, []
        for j, count in enumerate(kind.parts):
            out.append(
                f"theorem part{i}_{j} : ((plan{i}.drop {done}).take {count}).all data{i}.run = true := by decide +kernel"
            )
            ends.append(f"(Branch.cut {done} {count} {done + count} rfl part{i}_{j} ")
            done += count
        out += [
            f"theorem end{i} : (plan{i}.drop {done}).all data{i}.run = true := by decide +kernel",
            f"theorem tight{i} : Branch.Tight (column (checks{i} ++ logical{i})) {self.n} checks{i}.length {self.d} :=",
            f"  Branch.Tight.parts {kind.steps} (j := {size}) (gens := moves{i}) (lab := orbit{i}) (starts := starts{i})",
            "    (by decide +kernel) (by decide +kernel) (by decide +kernel)",
            f"    {''.join(ends)}end{i}{')' * len(ends)}",
        ]
        return out

    @cached_property
    def places(self) -> int:
        """How many places the searches have."""
        return self.x.places + (self.z.places if isinstance(self.z, Kind) else 0)

    def __str__(self) -> str:
        same = (
            ""
            if isinstance(self.z, Kind)
            else ". Z errors are the same as X errors on other places"
        )
        orbits = len(self.x.starts)
        moves = (
            f" The code has symmetries, so {orbits} of the qubits are enough for the first one."
            if self.x.moves
            else ""
        )
        return (
            f"a search for a smallest error, X errors and Z errors apart{same}. Some check is violated until the end, "
            f"so one of its qubits is needed, and {self.d - 1} qubits are not enough: the search ends at all of its "
            f"{self.places} places.{moves}"
        )


def _packed(row: Sequence[int], width: int) -> int:
    """One number after the other, each with so many bits."""
    return int("".join(f"{v:0{width}b}" for v in reversed(row)), 2)


def branches(
    n: int, d: int, checks: Sequence[Word], logical: Sequence[Word]
) -> Branches | Word | None:
    """The certificate, or an error on fewer than d qubits that no check sees and that changes a logical qubit, or
    None if the search has too many places. Every check has to have only X or only Z.
    """
    if d < 2 or any(s.x and s.z for s in checks):
        return None
    see_x, see_z = [s.z for s in checks], [s.x for s in checks]
    try:
        if not any(see_x) or not any(see_z):
            return None
        x = _kind(n, d, see_x, [p.z for p in logical])
        if isinstance(x, int):
            return Word(0, x, 0)
        kind, rows = x
        other, _, _ = _symmetries(n, [r for r in see_z if r], [p.x for p in logical if p.x])
        if move := _mirrored(n, other, rows):
            products = _Rows(n, see_z, [])
            used = tuple(products.made_of(r, logical=False) or 0 for r in other.checks)
            return Branches(n, d, kind, (tuple(other.checks), tuple(other.logical), used, move))
        z = _kind(n, d, see_z, [p.x for p in logical])
        return plain(Word(0, 0, z)) if isinstance(z, int) else Branches(n, d, kind, z[0])
    except TooLong:
        return None
