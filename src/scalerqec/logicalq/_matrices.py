"""Checks that are given by matrices of bits.

.. code-block:: text

    code Product ⊨ ⟦58, 16, 3⟧, weight ≤ 7, CSS ≔
      ⟨X: [h ⊗ 1[7] | 1[3] ⊗ hᵀ], Z: [1[7] ⊗ h | hᵀ ⊗ 1[3]]⟩
      where h = [1010101, 0110011, 0001111]

``X: A`` has one check for each row of A: the product of X on the qubits where the row has a 1. ``[1010101, 0110011]``
are two rows, ``[A | B]`` is B at the right side of A, ``1[n]`` has n rows with a 1 in the diagonal, ``Aᵀ`` is turned
around, ``A ⊗ B`` has B in the place of every 1 of A, and ``A + B`` is the sum modulo 2.

There is the tree, its values (`Table`), and the same for Lean (``LogicalQ/Tables.lean``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from typing import TypeAlias

from ..language.expressions import Expression, Name
from ..language.source import LanguageError, Node

# The tree


@dataclass(frozen=True)
class Bits(Node):
    """``[101, 011]``: the rows, one after the other."""

    rows: tuple[str, ...]

    def __str__(self) -> str:
        return f"[{', '.join(self.rows)}]"


@dataclass(frozen=True)
class One(Node):
    """``1[n]``."""

    size: Expression

    def __str__(self) -> str:
        return f"1[{self.size}]"


@dataclass(frozen=True)
class Turned(Node):
    """``Aᵀ``, which can also be written ``A^T``."""

    of: Matrix

    def __str__(self) -> str:
        return f"{_in(self.of, 2)}ᵀ"


@dataclass(frozen=True)
class Kron(Node):
    """``A ⊗ B``."""

    parts: tuple[Matrix, ...]

    def __str__(self) -> str:
        return " ⊗ ".join(_in(p, 2) for p in self.parts)


@dataclass(frozen=True)
class Plus(Node):
    """``A + B``."""

    parts: tuple[Matrix, ...]

    def __str__(self) -> str:
        return " + ".join(_in(p, 1) for p in self.parts)


@dataclass(frozen=True)
class Beside(Node):
    """``[A | B]``."""

    parts: tuple[Matrix, ...]

    def __str__(self) -> str:
        return f"[{' | '.join(map(str, self.parts))}]"


Matrix: TypeAlias = Name | Bits | One | Turned | Kron | Plus | Beside


def _in(part: Matrix, level: int) -> str:
    own = {Plus: 0, Kron: 1}.get(type(part), 2)
    return f"({part})" if own < level else str(part)


@dataclass(frozen=True)
class Rows(Node):
    """``X: A``: one check for each row."""

    letter: str
    of: Matrix

    def __str__(self) -> str:
        return f"{self.letter}: {self.of}"


@dataclass(frozen=True)
class Where(Node):
    """``h = A``: a name for a matrix."""

    name: str
    of: Matrix

    def __str__(self) -> str:
        return f"{self.name} = {self.of}"


# Values


@dataclass(frozen=True)
class Table:
    """A matrix of bits: the number of its columns, and its rows. The binary digit j of a row is the entry in column j."""

    cols: int
    rows: tuple[int, ...]

    @staticmethod
    def of(rows: Iterable[Iterable[int]], cols: int = 0) -> Table:
        """From rows of 0 and 1. If there is no row, `cols` is the number of columns."""
        table = [[int(v) for v in row] for row in rows]
        cols = len(table[0]) if table else cols
        if any(len(row) != cols or set(row) - {0, 1} for row in table):
            raise ValueError("a matrix of bits has rows of the same length, with 0 and 1")
        return Table(cols, tuple(sum(v << j for j, v in enumerate(row)) for row in table))

    @staticmethod
    def one(n: int) -> Table:
        """``1[n]``."""
        return Table(n, tuple(1 << i for i in range(n)))

    @property
    def turned(self) -> Table:
        """``Aᵀ``."""
        rows = (sum((r >> j & 1) << i for i, r in enumerate(self.rows)) for j in range(self.cols))
        return Table(len(self.rows), tuple(rows))

    def kron(self, other: Table) -> Table:
        """``A ⊗ B``."""
        wide = other.cols
        rows = (
            sum(b << j * wide for j in range(self.cols) if a >> j & 1)
            for a in self.rows
            for b in other.rows
        )
        return Table(self.cols * wide, tuple(rows))

    def plus(self, other: Table) -> Table:
        """``A + B``."""
        return Table(self.cols, tuple(a ^ b for a, b in zip(self.rows, other.rows)))

    def beside(self, other: Table) -> Table:
        """``[A | B]``."""
        return Table(
            self.cols + other.cols, tuple(a | b << self.cols for a, b in zip(self.rows, other.rows))
        )

    @property
    def shape(self) -> tuple[int, int]:
        """The numbers of rows and of columns."""
        return len(self.rows), self.cols

    def __str__(self) -> str:
        return str(Bits(tuple(f"{r:0{self.cols}b}"[::-1] for r in self.rows)))


def tables(
    checks: Iterable[Rows], where: Iterable[Where], number: Callable[[Expression], int]
) -> dict[str, Table]:
    """The values of all names, and those of ``X:`` and ``Z:``.

    Raises:
        LanguageError: If a name is not known, or if two matrices do not fit.
    """
    known: dict[str, Table] = {}
    for w in where:
        if w.name in known or w.name in "XYZS":
            raise LanguageError(f"{w.name} has a meaning already", w.place)
        known[w.name] = value(w.of, known, number)
    return known | {c.letter: value(c.of, known, number) for c in checks}


def value(e: Matrix, known: Mapping[str, Table], number: Callable[[Expression], int]) -> Table:
    """What a matrix is."""
    if isinstance(e, Name):
        if e.text not in known:
            raise LanguageError(f"no matrix {e} is known here: write where {e} = …", e.place)
        return known[e.text]
    if isinstance(e, Bits):
        if len({len(r) for r in e.rows}) > 1:
            raise LanguageError(f"the rows of {e} have different lengths", e.place)
        return Table.of([map(int, r) for r in e.rows])
    if isinstance(e, One):
        if (n := number(e.size)) < 0:
            raise LanguageError(f"1[{n}] is no matrix", e.place)
        return Table.one(n)
    if isinstance(e, Turned):
        return value(e.of, known, number).turned
    values = [value(p, known, number) for p in e.parts]
    if isinstance(e, Kron):
        return reduce(Table.kron, values)
    same = slice(0, 1) if isinstance(e, Beside) else slice(0, 2)
    for p, v in zip(e.parts, values):
        if v.shape[same] != values[0].shape[same]:
            sizes = " and ".join(
                f"{q} has {' rows and '.join(map(str, t.shape))} columns"
                for q, t in ((e.parts[0], values[0]), (p, v))
            )
            raise LanguageError(f"they do not fit: {sizes}", e.place)
    return reduce(Table.beside if isinstance(e, Beside) else Table.plus, values)


# The same for Lean. Nothing is computed here: Lean gets the text as it is.


def own(name: str) -> str:
    """The name of a matrix or of a number in the text for Lean."""
    return f"Given.{name}" if len(name) == 1 and name.isascii() else f"Given.«{name}»"


def in_lean(e: Matrix, number: Callable[[Expression], str]) -> str:
    """A matrix as a term of the type ``Table``."""
    if isinstance(e, Name):
        return own(e.text)
    if isinstance(e, Bits):
        return f"(⟨{len(e.rows[0])}, [{', '.join(hex(int(r[::-1] or '0', 2)) for r in e.rows)}]⟩ : Table)"
    if isinstance(e, One):
        return f"(Table.one {number(e.size)})"
    if isinstance(e, Turned):
        return f"{in_lean(e.of, number)}.turned"
    name = {Kron: "kron", Plus: "plus", Beside: "beside"}[type(e)]
    return reduce(
        lambda a, b: f"({a}.{name} {_argument(b)})", (in_lean(p, number) for p in e.parts)
    )


def _argument(term: str) -> str:
    return f"({term})" if term.endswith(".turned") else term


# Hypergraph products


def factors(checks: Sequence[Rows]) -> tuple[Matrix, Matrix] | None:
    """A and B, if the checks are ``⟨X: [A ⊗ 1 | 1 ⊗ Bᵀ], Z: [1 ⊗ B | Aᵀ ⊗ 1]⟩``. The sizes of the 1 are not looked at."""
    pairs = [
        [p.parts for p in c.of.parts if isinstance(p, Kron) and len(p.parts) == 2]
        for c in checks
        if isinstance(c.of, Beside) and len(c.of.parts) == 2
    ]
    if len(pairs) != 2 or any(len(p) != 2 for p in pairs):
        return None
    ((a, i), (j, b_)), ((k, b), (a_, m)) = pairs
    fits = all(isinstance(e, One) for e in (i, j, k, m))
    return (a, b) if fits and (a_, b_) == (Turned(a), Turned(b)) else None


__all__ = [
    "Beside",
    "Bits",
    "Kron",
    "Matrix",
    "One",
    "Plus",
    "Rows",
    "Table",
    "Turned",
    "Where",
    "factors",
    "in_lean",
    "own",
    "tables",
    "value",
]
