"""A code inside a code: in ``Iceberg(m) ∘ Surface(d)``, a block of the second code is in the place of every qubit of the first one.

The checks are those of the inner code in every block, and then those of the outer one with X̄ and Z̄ of the blocks in the place of X and Z. X̄ and Z̄
are those of the outer code, in the same way. ``LogicalQ/library/Concatenated.lean`` has a proof for all codes: if the distances are at least c and d,
then this code has at least the distance c·d.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..language.expressions import Binary, Expression
from ..language.reader import SUPERSCRIPTS
from ..language.shown import listed, many
from ._algebra import Word

if TYPE_CHECKING:
    from ._code import Code, Sheet
    from ._code_proof import CodeProof

PARTS = ("Outer", "Inner")
"""The names of the two parts in the text for Lean."""


def up(p: Word, x: Word, z: Word, n: int) -> Word:
    """P with x and z in the place of X and Z, for blocks of n qubits."""
    turns, x_part, z_part, b = p.a, 0, 0, 0
    while p.qubits >> b:
        letter = (x if p.x >> b & 1 else Word()) * (z if p.z >> b & 1 else Word())
        turns += letter.a
        x_part |= letter.x << n * b
        z_part |= letter.z << n * b
        b += 1
    return Word(turns % 4, x_part, z_part)


def over(outer: Sheet, inner: Sheet) -> dict[str, list[Word]]:
    """The checks, X̄ and Z̄ of ``outer ∘ inner``. The inner code has one logical qubit."""
    n, (x,), (z,) = inner.n, inner.X, inner.Z

    def each(rows: Iterable[Word]) -> list[Word]:
        return [up(p, x, z, n) for p in rows]

    blocks = [Word(p.a, p.x << n * b, p.z << n * b) for b in range(outer.n) for p in inner.checks]
    return {"S": blocks + each(outer.checks), "X": each(outer.X), "Z": each(outer.Z)}


# The text for Lean

_START = re.compile(r"(?:import [^\n]*\n)*(?:set_option [^\n]*\n)*namespace LogicalQ[.]Checked\n")
_END = re.compile(r"\n(?:#print axioms [^\n]*\n)*end LogicalQ[.]Checked\n$")


def nested(text: str, name: str) -> str:
    """The text of a proof as a part of a longer one."""
    body = _END.sub("", _START.sub("", text, count=1))
    return f"namespace {name}\n{body}end {name}"


def imports(texts: Sequence[str]) -> list[str]:
    """What the texts import."""
    return list(
        dict.fromkeys(m for t in texts for m in re.findall("^import (.*)$", t, re.MULTILINE))
    )


def modules(of: Code) -> list[str]:
    """The files with the theorems for this code. Those of its parts come from their own texts."""
    families = [c.theorem.module for c in of.families if of.missing and c.theorem]
    return ["LogicalQ.library.Concatenated", *(families or ["LogicalQ.Certificate"])]


_OUTER, _INNER = (f"⟨{p}.commute, {p}.count, {p}.logical⟩" for p in PARTS)
SOUND = f"Concatenated.sound {_OUTER} {_INNER} _"
"""``⟦n, k⟧`` with X̄ and Z̄, from the same for the two parts."""


def member(outer: Sheet, inner: Sheet) -> list[str]:
    """The theorem that the operators are those of ``outer ∘ inner``, and what follows for ``⟦n, k⟧`` with X̄ and Z̄."""
    return [
        "theorem inside : sheet.code = Concatenated.code Outer.code Inner.code (by decide) :=",
        f"  (Sheet.C_inside (m := {outer.n}) (n := {inner.n}) (outer := Outer.sheet) (inner := Inner.sheet) (by decide +kernel) _).trans",
        "    (by rw [Outer.same, Inner.same])",
        "theorem sound : Concatenated.Sound code :=",
        f"  same ▸ inside ▸ {SOUND}",
    ]


@dataclass(frozen=True)
class Blocks:
    """The distance is at least the product of the two distances.

    Attributes:
        outer, inner: The lower ends of the two distances.
        names: Their theorems.
    """

    outer: int
    inner: int
    names: tuple[str, str]

    @staticmethod
    def of(outer: CodeProof, inner: CodeProof) -> Blocks:
        """What the proofs of the two codes say."""
        found = [
            max(
                (
                    (int(s.means.split()[1]), s.name)
                    for s in p.steps
                    if s.means.startswith("AtLeast ")
                ),
                default=(0, ""),
            )
            for p in (outer, inner)
        ]
        (c, first), (d, second) = found
        return Blocks(c, d, (f"{PARTS[0]}.{first}", f"{PARTS[1]}.{second}"))

    @property
    def distance(self) -> int:
        return self.outer * self.inner

    def lean(self, d: int) -> tuple[str, ...]:
        """The proof for the distance d. The theorem ``Inner.lower`` cannot be used in one with the name ``lower`` if this
        code is the inner part of another one: there Lean takes it for this theorem itself. So the name is ``far``.
        """
        return (
            "/-- The blocks one by one, and then the outer code -/",
            f"theorem far : code.AtLeast {d} :=",
            f"  same ▸ inside ▸ Code.AtLeast.inside {' '.join(self.names)} (by decide) _",
        )

    def __str__(self) -> str:
        d = self.inner
        block = f"an error on fewer than {many(d, 'qubit')} of a block that no check sees does nothing to this block"
        if self.outer < 2:
            return f"{block}. So an error on fewer than {many(d, 'qubit')} does nothing"
        return (
            f"{block}. So an error on fewer than {self.outer}·{d} qubits changes fewer than {self.outer} qubits "
            "of the outer code, and this does nothing, either"
        )


# Every size

_LARGE = "(by first | omega | positivity)"
_LESS = "(by first | exact le_rfl | omega | nlinarith)"


class Every:
    """The proof for a family ``Outer(m) ∘ Inner(d)`` for every m and d, from the theorems about the two families."""

    def __init__(self, of: Code) -> None:
        self.of, self.names = of, of.missing

    @property
    def reasons(self) -> list[str]:
        """The names of the reasons why the numbers are not 0."""
        return ["h" + "'" * i for i in range(len(self.names))]

    @property
    def given(self) -> str:
        return f" ({' '.join(self.names)} : ℕ)" + "".join(
            f" ({h} : 0 < {n})" for h, n in zip(self.reasons, self.names)
        )

    @property
    def about(self) -> str:
        """The code, for these numbers."""
        return f"(code {' '.join([*self.names, *self.reasons])})"

    @property
    def gap(self) -> str:
        """Why there is no such proof."""
        names, inside = listed(self.names), self.of.inside
        families = self.of.families
        if self.of.numbers:
            return f"it needs a value for {names}"
        for c in families:
            if not c.theorem:
                return f"{c.title} has no proof for every size, so {self.of.title} needs a value for {names}"
        for p in self.of.claimed.promises:
            if not p.assumed and self._promise(str(p.of)) is None:
                return f"from {inside} follows no proof of {p} for every {names}"
        size = self.of.claimed.size
        if size.d is not None and size.sign != "≥":
            for c in families:
                if c.theorem and not c.theorem.short:
                    return (
                        f"the library does not know how short X̄ of {c.title} is, for every {names}. If only the lower end "
                        f"is sure, write ≥ {size.d}"
                    )
        return ""

    def _applied(self, name: str, of: int, large: bool = False) -> str:
        """A theorem about one of the two families, for its numbers."""
        assert self.of.inside
        theorem = self.of.families[of].theorem
        numbers = (self.of.inside.outer, self.of.inside.inner)[of].arguments
        assert theorem
        known = dict(zip(self.names, self.reasons))
        why = [known.get(str(e), _LARGE) for e in numbers if large and theorem.first]
        given = [str(e) if str(e) in known else in_lean(e) for e in numbers]
        return f"({' '.join([name, *given, *why])})"

    def _promise(self, what: str) -> str | None:
        """The proof of ``weight ≤ w`` or of CSS."""
        outer, inner = (c.theorem for c in self.of.families)
        assert outer and inner
        if what not in inner.more:
            return None
        second = self._applied(inner.more[what], 1)
        if what == "CSS" and what in outer.more:
            return f"Concatenated.css {self._applied(outer.more[what], 0)} {second} rfl rfl _"
        if what.startswith("weight") and outer.empty:
            return f"Concatenated.weight {second} {self._applied(outer.empty, 0)} _"
        return None

    @property
    def _valid(self) -> tuple[str, str]:
        """The theorems for ⟦n, k, d⟧ of the two families."""
        outer, inner = (c.theorem for c in self.of.families)
        assert outer and inner
        return self._applied(outer.name, 0, True), self._applied(inner.name, 1, True)

    @property
    def definition(self) -> list[str]:
        """What the text says, for Lean."""
        outer, inner = (c.theorem for c in self.of.families)
        assert outer and inner
        codes = self._applied(outer.family, 0), self._applied(inner.family, 1)
        a, b = self._valid
        return [
            f"/-- {self.of.inside} -/",
            f"abbrev code{self.given} :=",
            f"  Concatenated.code {' '.join(codes)} (Concatenated.sizes {a}.count.1 {b}.count.1)",
        ]

    @property
    def steps(self) -> Iterator[tuple[str, str, str, str]]:
        """For every line what it says, its name, what this means for Lean, and the proof."""
        (a, b), size = self._valid, self.of.claimed.size
        parts = [f"{p}.sound" for p in (a, b)]
        sound = f"(Concatenated.sound {' '.join(parts)} _)"
        n, k = in_lean(size.n), in_lean(size.k)
        yield (
            f"{size.n} qubits with {size.k} logical qubits",
            "numbers",
            f"Size {n} {k}",
            "⟨by ring, by ring⟩",
        )
        yield "⟦n, k⟧: the checks commute", "commute", "Commute", f"{sound}.1"
        yield "⟦n, k⟧: n − k checks are independent", "count", "Count", f"{sound}.2.1"
        yield "X̄ and Z̄ are logical operators", "logical", "Logical", f"{sound}.2.2"
        if size.d is not None:
            d = in_lean(size.d)
            if size.sign != "≤":
                lower = f"Code.AtLeast.inside {a}.lower {b}.lower {_LESS} _"
                yield f"distance ≥ {size.d}", "lower", f"AtLeast {d}", lower
            if size.sign != "≥":
                outer, inner = (c.theorem for c in self.of.families)
                assert outer and inner
                short = f"{self._applied(outer.short, 0, True)} {self._applied(inner.short, 1)}"
                upper = f"Code.AtMost.inside {' '.join(parts)} {short} {_LESS} _"
                yield f"distance ≤ {size.d}", "upper", f"AtMost {d}", upper
        for p in self.of.claimed.promises:
            if not p.assumed and (proof := self._promise(str(p.of))):
                what = str(p.of)
                if what == "CSS":
                    yield what, "css", "CSS", proof
                else:
                    assert isinstance(p.of, Binary)
                    yield what, "weight", f"Weight {in_lean(p.of.parts[1])}", proof


def in_lean(e: Expression) -> str:
    """A number of the text, for Lean."""
    text = str(e).replace("·", " * ").replace("−", "-").replace(", ", " ")
    text = re.sub(r"\b(min|max)\(", r"(\1 ", text)
    return "(" + re.sub("[⁰¹²³⁴-⁹]+", lambda m: f"^{m[0].translate(SUPERSCRIPTS)}", text) + ")"


__all__ = [
    "PARTS",
    "SOUND",
    "Blocks",
    "Every",
    "imports",
    "in_lean",
    "member",
    "modules",
    "nested",
    "over",
    "up",
]
