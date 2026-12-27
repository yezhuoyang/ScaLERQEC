"""Checks that are given by matrices of bits.

.. code-block:: text

    code Product ⊨ ⟦58, 16, 3⟧, weight ≤ 7, CSS ≔
      ⟨X: [h ⊗ 1[7] | 1[3] ⊗ hᵀ], Z: [1[7] ⊗ h | hᵀ ⊗ 1[3]]⟩
      where h = [1010101, 0110011, 0001111]

``X: A`` has one check for each row of A: the product of X on the qubits where the row has a 1. ``[1010101, 0110011]``
are two rows, ``[A | B]`` is B at the right side of A, ``1[n]`` has n rows with a 1 in the diagonal, ``Aᵀ`` is turned
around, ``A ⊗ B`` has B in the place of every 1 of A, ``A + B`` is the sum and ``A·B`` the product modulo 2.

``where x, y ∈ ℤ₁₂ × ℤ₆`` names the two generators of this group. Its elements stand for the qubits, and each of them
is a matrix with one 1 in every row, so polynomials in x and y are matrices, too:

.. code-block:: text

    code Gross ⊨ ⟦144, 12, 12⟧, weight ≤ 6, CSS ≔
      ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩
      where x, y ∈ ℤ₁₂ × ℤ₆,
            a = x³ + y + y²,
            b = y³ + x + x²

There is the tree, its values (`Table`), and the same for Lean (``LogicalQ/Tables.lean``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from math import prod
from operator import xor
from typing import TypeAlias

from ..language.expressions import Expression, Name, Number
from ..language.reader import LOWERED, RAISED
from ..language.shown import many
from ..language.source import LanguageError, Node

MOST = 10_000
"""The largest power of a matrix."""

# The tree


@dataclass(frozen=True)
class Bits(Node):
    """``[101, 011]``: the rows, one after the other."""

    rows: tuple[str, ...]

    def __str__(self) -> str:
        return f"[{', '.join(self.rows)}]"


@dataclass(frozen=True)
class One(Node):
    """``1[n]``. Without a size it is the 1 of the group in the text."""

    size: Expression | None

    def __str__(self) -> str:
        return f"1[{self.size}]" if self.size else "1"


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
class Power(Node):
    """``A³``, which can also be written ``A^3``."""

    of: Matrix
    times: Expression

    def __str__(self) -> str:
        n = self.times
        short = isinstance(n, Number) and str(n).isdigit()
        of = f"({self.of})" if isinstance(self.of, Power) else _in(self.of, 2)  # x²³ is not (x²)³
        return f"{of}{str(n).translate(RAISED) if short else f'^({n})'}"


@dataclass(frozen=True)
class Times(Node):
    """``A·B``."""

    parts: tuple[Matrix, ...]

    def __str__(self) -> str:
        return "·".join(_in(p, 2) for p in self.parts)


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


@dataclass(frozen=True)
class Above(Node):
    """``[A | B, C | D]``: matrices in rows and columns. This is ``[A | B]`` above ``[C | D]``."""

    parts: tuple[Matrix, ...]

    def __str__(self) -> str:
        rows = (str(p)[1:-1] if isinstance(p, Beside) else str(p) for p in self.parts)
        return f"[{', '.join(rows)}]"


Matrix: TypeAlias = Name | Bits | One | Turned | Power | Kron | Times | Plus | Beside | Above


def _in(part: Matrix, level: int) -> str:
    own = {Plus: 0, Kron: 1, Times: 1}.get(type(part), 2)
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


@dataclass(frozen=True)
class Generators(Node):
    """``x, y ∈ ℤ₁₂ × ℤ₆``: names for the generators of a product of cyclic groups."""

    names: tuple[str, ...]
    sizes: tuple[Expression, ...]

    def __str__(self) -> str:
        return f"{', '.join(self.names)} ∈ {' × '.join(f'ℤ{_low(n)}' for n in self.sizes)}"


def _low(n: Expression) -> str:
    return str(n).translate(LOWERED) if isinstance(n, Number) else f"[{n}]"


# Values

RULES = {Kron: "kron", Plus: "plus", Beside: "beside", Above: "above", Times: "times"}
"""The names of the operations here and in Lean."""


def ones(row: int) -> Iterator[int]:
    """The places of the binary digits 1, from the lowest on."""
    while row:
        yield (row & -row).bit_length() - 1
        row &= row - 1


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
        columns = [0] * self.cols
        for i, row in enumerate(self.rows):
            for j in ones(row):
                columns[j] |= 1 << i
        return Table(len(self.rows), tuple(columns))

    @staticmethod
    def shift(n: int) -> Table:
        """The generator of ``ℤₙ``: row i has its 1 in the column i + 1, and the last row in column 0."""
        return Table(n, tuple(1 << (i + 1) % n for i in range(n)))

    @staticmethod
    def generator(sizes: Sequence[int], i: int) -> Table:
        """The generator number i of ``ℤₗ × ℤₘ × …``: ``1 ⊗ … ⊗ shift ⊗ … ⊗ 1``."""
        parts = (Table.shift(n) if j == i else Table.one(n) for j, n in enumerate(sizes))
        return reduce(Table.kron, parts)

    def times(self, other: Table) -> Table:
        """``A·B``: each row is a sum of rows of B."""
        rows = (reduce(xor, (other.rows[j] for j in ones(a)), 0) for a in self.rows)
        return Table(other.cols, tuple(rows))

    def power(self, n: int) -> Table:
        """``Aⁿ``."""
        return reduce(Table.times, [self] * n, Table.one(self.cols))

    def kron(self, other: Table) -> Table:
        """``A ⊗ B``."""
        wide = other.cols
        rows = (sum(b << j * wide for j in ones(a)) for a in self.rows for b in other.rows)
        return Table(self.cols * wide, tuple(rows))

    def plus(self, other: Table) -> Table:
        """``A + B``."""
        return Table(self.cols, tuple(a ^ b for a, b in zip(self.rows, other.rows)))

    def beside(self, other: Table) -> Table:
        """``[A | B]``."""
        return Table(
            self.cols + other.cols, tuple(a | b << self.cols for a, b in zip(self.rows, other.rows))
        )

    def above(self, other: Table) -> Table:
        """``[A, B]``."""
        return Table(self.cols, self.rows + other.rows)

    @property
    def shape(self) -> tuple[int, int]:
        """The numbers of rows and of columns."""
        return len(self.rows), self.cols

    @property
    def rank(self) -> int:
        """How many rows are independent."""
        rows, rank = list(self.rows), 0
        while rows:
            if last := rows.pop():
                rank += 1
                rows = [r ^ last if r & last & -last else r for r in rows]
        return rank

    def __str__(self) -> str:
        return str(Bits(tuple(f"{r:0{self.cols}b}"[::-1] for r in self.rows)))


def tables(
    checks: Iterable[Rows],
    where: Iterable[Where | Generators],
    number: Callable[[Expression], int],
) -> dict[str, Table]:
    """The values of all names, and those of ``X:`` and ``Z:``. The name ``1`` is the 1 of the group.

    Raises:
        LanguageError: If a name is not known, or if two matrices do not fit.
    """
    known: dict[str, Table] = {}
    for w in where:
        names = w.names if isinstance(w, Generators) else (w.name,)
        for name in names:
            if name in known or name in "XYZS":
                raise LanguageError(f"{name} has a meaning already", w.place)
        if isinstance(w, Where):
            known[w.name] = value(w.of, known, number)
            continue
        if len({"1", *names}) != len(w.sizes) + 1 or "1" in known:
            raise LanguageError(f"{w}: one name for each cyclic group, and one group", w.place)
        sizes = [number(n) for n in w.sizes]
        if min(sizes) < 1:
            raise LanguageError(f"{w}: a group has at least one element", w.place)
        known |= {name: Table.generator(sizes, i) for i, name in enumerate(names)}
        known["1"] = Table.one(prod(sizes))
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
        if e.size is None:
            if "1" not in known:
                raise LanguageError("1 needs its number of rows here: 1[n]", e.place)
            return known["1"]
        if (n := number(e.size)) < 0:
            raise LanguageError(f"1[{n}] is no matrix", e.place)
        return Table.one(n)
    if isinstance(e, Turned):
        return value(e.of, known, number).turned
    if isinstance(e, Power):
        of, n = value(e.of, known, number), number(e.times)
        if len(of.rows) != of.cols:
            raise LanguageError(f"{e} needs as many rows as columns: {_size(e.of, of)}", e.place)
        if not 0 <= n <= MOST:
            raise LanguageError(f"{e}: a power is a number from 0 to {MOST}", e.place)
        return of.power(n)
    values = [value(p, known, number) for p in e.parts]
    if isinstance(e, Kron):
        return reduce(Table.kron, values)
    for i in range(1, len(values)):
        # the sizes that have to be the same
        fit = {
            Times: (values[i - 1].cols, len(values[i].rows)),
            Beside: (len(values[0].rows), len(values[i].rows)),
            Above: (values[0].cols, values[i].cols),
            Plus: (values[0].shape, values[i].shape),
        }[type(e)]
        if fit[0] != fit[1]:
            j = i - 1 if isinstance(e, Times) else 0
            both = " and ".join(_size(e.parts[k], values[k]) for k in (j, i))
            raise LanguageError(f"they do not fit: {both}", e.place)
    return reduce(getattr(Table, RULES[type(e)]), values)


def _size(e: Matrix, t: Table) -> str:
    return f"{e} has {many(len(t.rows), 'row')} and {many(t.cols, 'column')}"


# The same for Lean. Nothing is computed here: Lean gets the text as it is.


def own(name: str) -> str:
    """The name of a matrix or of a number in the text for Lean."""
    return f"Given.{name}" if len(name) == 1 and name.isascii() else f"Given.«{name}»"


GROUP, UNIT = "Given.«ℤ»", "Given.«1»"
"""The names of the group and of its 1 in the text for Lean. No matrix of a text can have such a name."""


def given(w: Where | Generators, number: Callable[[Expression], str]) -> Iterator[str]:
    """The definitions for one line after ``where``."""
    if isinstance(w, Where):
        yield f"/-- {w} -/\ndef {own(w.name)} : Table := {in_lean(w.of, number)}"
        return
    yield f"/-- {w} -/\ndef {GROUP} : List ℕ := [{', '.join(map(number, w.sizes))}]"
    yield f"def {UNIT} : Table := Table.one {GROUP}.prod"
    for i, name in enumerate(w.names):
        yield f"def {own(name)} : Table := Table.generator {GROUP} {i}"


def in_lean(e: Matrix, number: Callable[[Expression], str]) -> str:
    """A matrix as a term of the type ``Table``."""
    if isinstance(e, Name):
        return own(e.text)
    if isinstance(e, Bits):
        return _bits(e)
    if isinstance(e, One):
        return f"(Table.one {number(e.size)})" if e.size else UNIT
    if isinstance(e, Turned):
        return f"{in_lean(e.of, number)}.turned"
    if isinstance(e, Power):
        return f"({in_lean(e.of, number)}.power {number(e.times)})"
    name = RULES[type(e)]
    return reduce(
        lambda a, b: f"({a}.{name} {_argument(b)})", (in_lean(p, number) for p in e.parts)
    )


def _bits(e: Bits) -> str:
    rows = ", ".join(hex(int(r[::-1] or "0", 2)) for r in e.rows)
    return f"(⟨{len(e.rows[0])}, [{rows}]⟩ : Table)"


def _argument(term: str) -> str:
    return f"({term})" if term.endswith(".turned") else term


# The values, and why they are right. Lean compares them, step by step (``LogicalQ/TableProof.lean``).

KERNEL = "(by decide +kernel)"


@dataclass(frozen=True)
class Known:
    """The value of a matrix, and the proof in Lean that it is this one."""

    value: Table
    why: str

    @staticmethod
    def by(rule: str, value: Table, *parts: Known, **given: str) -> Known:
        """From the values of the parts, by one of the rules."""
        names = " ".join(f"({name} := {of})" for name, of in given.items())
        rows = f"(R := [{', '.join(map(hex, value.rows))}])"
        why = [f"(Table.{rule} {names}".rstrip(), rows, *(p.why for p in parts), f"{KERNEL})"]
        return Known(value, " ".join(why))


def is_(name: str) -> str:
    """The name of the theorem about the value of a matrix."""
    return f"Given.«{name} is»"


def _generator(sizes: Sequence[int], i: int) -> Known:
    """The steps are those of ``Table.generator``."""
    n, rest = sizes[0], sizes[1:]
    if i:
        first = Known.by("C_one", Table.one(n), n=str(n))
        second = _generator(rest, i - 1)
    else:
        first = Known.by("C_shift", Table.shift(n), n=str(n))
        second = Known.by("C_one", Table.one(prod(rest)), n=f"List.prod {list(rest)}")
    return Known.by("C_kron", first.value.kron(second.value), first, second)


def why(
    e: Matrix,
    known: Mapping[str, Table],
    number: Callable[[Expression], int],
    in_lean: Callable[[Expression], str],
) -> Known:
    """The value of a matrix with its proof. The matrices with names have their own theorems."""

    def of(e: Matrix) -> Known:
        if isinstance(e, Name):
            return Known(known[e.text], is_(e.text))
        if isinstance(e, One):
            if e.size is None:
                return Known(known["1"], is_("1"))
            return Known.by("C_one", Table.one(number(e.size)), n=in_lean(e.size))
        if isinstance(e, Bits):
            return Known(value(e, known, number), f"(Eq.refl {_bits(e)})")
        if isinstance(e, Turned):
            part = of(e.of)
            return Known.by("C_transposed", part.value.turned, part)
        if isinstance(e, Power):
            part = of(e.of)
            found = Known.by("C_none", Table.one(part.value.cols), part)
            for _ in range(number(e.times)):
                found = Known.by("C_power", found.value.times(part.value), found, part)
            return found
        rule = RULES[type(e)]
        return reduce(
            lambda a, b: Known.by(f"C_{rule}", getattr(a.value, rule)(b.value), a, b),
            map(of, e.parts),
        )

    return of(e)


def values(
    w: Where | Generators,
    known: Mapping[str, Table],
    number: Callable[[Expression], int],
    in_lean: Callable[[Expression], str],
) -> Iterator[str]:
    """The theorems about the values of the matrices of one line after ``where``."""
    if isinstance(w, Where):
        yield theorem(is_(w.name), own(w.name), why(w.of, known, number, in_lean))
        return
    sizes = [number(n) for n in w.sizes]
    one = Known.by("C_one", known["1"], n=f"List.prod {sizes}")
    yield theorem(is_("1"), UNIT, one)
    for i, name in enumerate(w.names):
        yield theorem(is_(name), own(name), _generator(sizes, i))


def theorem(name: str, of: str, known: Known) -> str:
    """The theorem that a matrix has this value."""
    rows = ", ".join(map(hex, known.value.rows))
    return f"theorem {name} : {of} = ⟨{known.value.cols}, [{rows}]⟩ := by\n  have h := {known.why}\n  exact h"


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
    "Above",
    "Beside",
    "Bits",
    "Generators",
    "Kron",
    "Matrix",
    "One",
    "Plus",
    "Power",
    "Rows",
    "Table",
    "Times",
    "Turned",
    "Where",
    "factors",
    "given",
    "in_lean",
    "is_",
    "own",
    "tables",
    "theorem",
    "value",
    "values",
    "why",
]
