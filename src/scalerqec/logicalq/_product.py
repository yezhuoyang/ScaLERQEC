"""Hypergraph products of two matrices: the certificate for their distance, and codes from matrices of a user.

``⟨X: [A ⊗ 1 | 1 ⊗ Bᵀ], Z: [1 ⊗ B | Aᵀ ⊗ 1]⟩`` has at least the distance of the four classical codes with the check matrices A,
B, Aᵀ and Bᵀ (Tillich and Zémor, arXiv:0903.0566; proved in ``LogicalQ/library/Product.lean`` for all matrices). A
classical code has few words, so all of them are counted.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..language.expressions import Binary, Name, Number, Promise
from ..language.shown import many
from ._algebra import Word
from ._matrices import Beside, Bits, Kron, One, Rows, Table, Turned, Where
from ._syntax import Claims, CodeDef, Size

MOST = 12
"""A classical code with more than 2^MOST words is not looked at."""


@dataclass(frozen=True)
class Words:
    """All words of a classical code: those that a check matrix sees as 0.

    Attributes:
        words: Some words, each with a bit that no other of them has. Every word is a sum of these.
        sums: For every bit the rows of the matrix that show this: their sum is this bit and the own bits of the words
            that have it.
        light: The lightest word that is not 0, or 0 if there is none.
    """

    words: tuple[tuple[int, int], ...]
    sums: tuple[int, ...]
    light: int

    @property
    def least(self) -> int:
        """On how many bits is every word that is not 0? 0 if there is no such word."""
        return self.light.bit_count()

    @property
    def lean(self) -> str:
        """The two lists, as the rule C-word reads them."""
        words = ", ".join(f"({hex(w)}, {p})" for w, p in self.words)
        return f"[{words}] [{', '.join(map(hex, self.sums))}]"


def words(h: Table) -> Words | None:
    """The words of the code with the check matrix `h`. None if there are too many."""
    rows: list[
        tuple[int, int, int]
    ] = []  # the bit that only this row has, the row, and the rows of h in it
    for i, r in enumerate(h.rows):
        own = 1 << i
        for q, row, of in rows:
            if r >> q & 1:
                r, own = r ^ row, own ^ of
        if r:
            q = r.bit_length() - 1
            rows = [(p, *((a ^ r, b ^ own) if a >> q & 1 else (a, b))) for p, a, b in rows]
            rows.append((q, r, own))
    fixed = {q: (row, of) for q, row, of in rows}
    free = [p for p in range(h.cols) if p not in fixed]
    if len(free) > MOST:
        return None
    found = [
        (1 << p | sum(1 << q for q, (row, _) in fixed.items() if row >> p & 1), p) for p in free
    ]
    sums = [0]
    for w, _ in found:
        sums += [s ^ w for s in sums]
    light = min(sums[1:], key=int.bit_count, default=0)
    from_rows = tuple(fixed[q][1] if q in fixed else 0 for q in range(h.cols))
    return Words(tuple(found), from_rows, light)


@dataclass(frozen=True)
class Product:
    """Why the distance of a hypergraph product is at least `d`.

    Attributes:
        names: A and B, as people read them.
        lean_names: The same for Lean.
        codes: The words for A, B, Aᵀ and Bᵀ.
    """

    names: tuple[str, str]
    lean_names: tuple[str, str]
    codes: tuple[Words, Words, Words, Words]

    rule = "C-product"
    module = "LogicalQ.library.Hypergraph"

    def term(self, kernel: str) -> str:
        """The proof for Lean, from the theorems rows, count and logical."""
        a, b = self.lean_names
        rules = ("C_word", "C_word", "C_turned", "C_turned")
        parts = [f"(Table.{rule} {w.lean} {kernel})" for rule, w in zip(rules, self.codes)]
        return f"Code.C_product (A := {a}) (B := {b}) rows count logical\n    " + "\n    ".join(
            parts
        )

    def __str__(self) -> str:
        a, b = self.names
        texts = dict.fromkeys(
            f"{name} has no word but 0"
            if not w.words
            else f"{name} has {many(2 ** len(w.words) - 1, 'word')} that {'is' if len(w.words) == 1 else 'are'} not 0, "
            f"on at least {many(w.least, 'bit')}"
            for name, w in zip((a, b, f"{a}ᵀ", f"{b}ᵀ"), self.codes)
        )
        return f"this is the hypergraph product of {a} and {b}. {'. '.join(texts)}"


def certificate(
    a: Table, b: Table, d: int, names: tuple[str, str], lean_names: tuple[str, str]
) -> Product | None:
    """The proof that the product of `a` and `b` has at least the distance `d`, if the classical codes have it."""
    found = [words(h) for h in (a, b, a.turned, b.turned)]
    if any(w is None or 0 < w.least < d for w in found):
        return None
    one, two, three, four = (w for w in found if w)
    return Product(names, lean_names, (one, two, three, four))


def operators(a: Table, b: Table) -> Iterator[Word]:
    """Logical operators, the lightest one first: the lightest word of one classical code, at one bit of the other code."""
    first, second, third, fourth = (words(h) for h in (a, b, a.turned, b.turned))
    (r1, n1), (r2, n2) = a.shape, b.shape
    made = list[Word]()
    for start, u, v, rows, cols in ((0, first, second, n1, n2), (n1 * n2, third, fourth, r1, r2)):
        if u and v and u.words and v.words:
            i, j = u.words[0][1], v.words[0][1]
            row = sum(1 << start + i * cols + q for q in range(cols) if v.light >> q & 1)
            column = sum(1 << start + q * cols + j for q in range(rows) if u.light >> q & 1)
            made += (
                [Word(0, 0, column), Word(0, row, 0)]
                if not start
                else [Word(0, column, 0), Word(0, 0, row)]
            )
    return iter(sorted(made, key=lambda w: w.qubits.bit_count()))


def product(h1: Any, h2: Any, name: str = "Product") -> CodeDef:
    """The text of the hypergraph product of two matrices, with all that can be promised about it.

    The distance is there if the classical codes have few words. Its two ends can be different.
    """
    a, b = (Table.of(np.atleast_2d(np.asarray(h)).tolist()) for h in (h1, h2))
    found = [words(h) for h in (a, b, a.turned, b.turned)]
    (r1, n1), (r2, n2) = a.shape, b.shape
    n, one, two = n1 * n2 + r1 * r2, _rank(a), _rank(b)
    k = (n1 - one) * (n2 - two) + (r1 - one) * (r2 - two)
    h, g = Name("h"), Name("h" if a == b else "g")

    def beside(
        p: Name | One | Turned, q: One | Name | Turned, r: One | Turned, s: One | Turned | Name
    ) -> Beside:
        return Beside((Kron((p, q)), Kron((r, s))))

    checks = (
        Rows("X", beside(h, _one(n2), _one(r1), Turned(g))),
        Rows("Z", beside(_one(n1), g, Turned(h), _one(r2))),
    )
    where = [Where(h.text, _bits(a)), *([] if a == b else [Where(g.text, _bits(b))])]
    d, promises = None, list[Promise]()
    if k and all(found):
        least = min(w.least for w in found if w and w.least)
        most = min(w.qubits.bit_count() for w in operators(a, b))
        d = Number(least) if least == most else None
        if d is None:
            promises += [_promise("distance", "≥", least), _promise("distance", "≤", most)]
    ones = [max(r.bit_count() for r in t.rows) for t in (a, b.turned, b, a.turned)]
    promises += [
        _promise("weight", "≤", max(ones[0] + ones[1], ones[2] + ones[3])),
        Promise(Name("CSS")),
    ]
    size = Size(Number(n), Number(k), d)
    return CodeDef(name, (), Claims(size, promises=tuple(promises)), checks, tuple(where))


def _one(n: int) -> One:
    return One(Number(n))


def _bits(h: Table) -> Bits:
    return Bits(tuple("".join(str(r >> j & 1) for j in range(h.cols)) for r in h.rows))


def _promise(what: str, sign: str, value: int) -> Promise:
    return Promise(Binary(sign, (Name(what), Number(value))))


def _rank(h: Table) -> int:
    rows, rank = list(h.rows), 0
    while rows:
        if last := rows.pop():
            rank += 1
            rows = [r ^ last if r & last & -last else r for r in rows]
    return rank
