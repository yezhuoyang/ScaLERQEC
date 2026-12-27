"""Stabilizer codes with the specification ``⟦n, k, d⟧``."""

from __future__ import annotations

import inspect
import textwrap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..language.checked import Numbered, Unproved
from ..language.expressions import Expression, Type, Typed
from ..language.shown import Text, listed, many
from ..language.source import LanguageError
from . import _algebra as algebra
from . import _distance as distance
from ._algebra import FALSE, Group, Word
from ._lean import Proved
from ._meaning import WIDTH, pauli, span, whole
from ._proof import word
from ._syntax import CodeDef, Each, operator

LETTERS = 64
"""Operators on more qubits are printed as X[3]·Z[7]."""


@dataclass(frozen=True)
class Sheet:
    """A code for given numbers: what is proved, and what programs use.

    Attributes:
        n, k: The numbers of qubits and of logical qubits.
        d: The distance that is claimed, or None.
        S: Independent checks.
        X, Z: The logical operators, one of each for every logical qubit.
        twice: Checks that are products of others. They are left out.
        chosen: Whether the logical operators were chosen here, because the text does not have them.
        wrong: Why this is not such a code, or "".
        line: The operator that is wrong, if it is one.
    """

    n: int
    k: int
    d: int | None
    S: tuple[Word, ...]
    X: tuple[Word, ...]
    Z: tuple[Word, ...]
    twice: tuple[Word, ...] = ()
    chosen: bool = False
    wrong: str = ""
    line: str = ""

    def text(self, p: Word) -> str:
        """An operator as people read it."""
        minus = "−" if (p.a - (p.x & p.z).bit_count()) % 4 else ""
        if self.n <= LETTERS:
            return minus + "".join(p.letter(q) for q in range(self.n))
        parts = [f"{p.letter(q)}[{q}]" for q in range(self.n) if p.qubits >> q & 1]
        return minus + ("·".join(parts) or "1")

    @property
    def names(self) -> list[tuple[str, Word]]:
        """The checks and the logical operators with their names."""
        found = [(f"S[{i}]", p) for i, p in enumerate(self.S)]
        for bar, row in (("X̄", self.X), ("Z̄", self.Z)):
            found += [(bar if self.k == 1 else f"{bar}[{j}]", p) for j, p in enumerate(row)]
        return found


@dataclass(frozen=True)
class Theorem:
    """A theorem of ``LogicalQ/library``: the parameters of a family of codes with one number.

    Attributes:
        family: The family in Lean.
        name: The theorem.
        first: It holds for this number and all larger ones.
    """

    family: str
    name: str
    first: int = 0

    @property
    def module(self) -> str:
        return f"LogicalQ.library.{self.family.split('.')[0]}"

    def of(self, number: int) -> str:
        """The proof for one number: the code of the text is this member of the family."""
        first = " (by decide)" * self.first
        return f"(by decide +kernel : sheet.code = {self.family} {number}) ▸ {self.name} {number}{first}"

    def __str__(self) -> str:
        return (
            f"{self.name} in the library is the proof for every number. Lean compares the operators above "
            f"with those of {self.family}"
        )


class Code(Numbered):
    """A stabilizer code. Print it, or one of its parts: ``.spec``, ``.program``, ``.proof``.

    Args:
        definition: Its tree, or a Python function that returns the operators.
        size: The specification, if the definition is a function.
        numbers: Values of its parameters. ``code(3)`` gives them later.
        theorem: The proof for all numbers, if the library has one.
    """

    def __init__(
        self,
        definition: CodeDef | Callable[..., Any],
        size: tuple[Expression, ...] = (),
        numbers: Mapping[str, int] | None = None,
        theorem: Theorem | None = None,
    ) -> None:
        self.definition, self.numbers, self.theorem = definition, dict(numbers or {}), theorem
        if isinstance(definition, CodeDef):
            self.title, self.size, self.parameters = (
                definition.name,
                definition.size,
                definition.parameters,
            )
            for t in definition.parameters:
                if t.type != Type("ℕ"):
                    raise LanguageError(f"the parameters of a code are numbers, not {t}", t.place)
        else:
            self.title, self.size = definition.__name__, size
            names = tuple(inspect.signature(definition).parameters)
            self.parameters = (Typed(names, Type("ℕ")),) if names else ()

    def _with(self, numbers: dict[str, int]) -> Code:
        return Code(self.definition, self.size, numbers, self.theorem)

    @cached_property
    def sheet(self) -> Sheet:
        """The operators, for the given numbers.

        Raises:
            LanguageError: If an operator cannot be read.
        """
        if self.missing:
            raise ValueError(f"{self.title} needs a value for {listed(self.missing)}")
        n, k, *d = (whole(e, self.numbers) for e in self.size)
        if n < 1 or k < 0 or (d and d[0] < 1):
            raise LanguageError(f"{self.name} has the size {self._size()}", self.size[0].place)
        names = {**self.numbers, WIDTH: n}
        if isinstance(self.definition, CodeDef):
            c = self.definition
            given = {
                bar: None if row is None else list(_operators(row, names))
                for bar, row in (("S", c.checks), ("X", c.x), ("Z", c.z))
            }
        else:
            given = _built(self.definition(**self.numbers), names, self.name)
        return _sheet(n, k, d[0] if d else None, given)

    def _size(self) -> str:
        return ", ".join(str(whole(e, self.numbers)) for e in self.size)

    @property
    def spec(self) -> Text:
        """The specification. This is what people review, with `program`: a code is its operators."""
        numbers = self._size() if not self.missing else ", ".join(map(str, self.size))
        open_ = f" ({', '.join(self.missing)} : ℕ)" if self.missing else ""
        return Text(f"{self.name}{open_} : ⟦{numbers}⟧")

    @property
    def program(self) -> Text:
        """The checks and the logical operators."""
        if self.missing:
            if isinstance(self.definition, CodeDef):
                return Text(self.definition.body)
            return Text(textwrap.dedent(inspect.getsource(self.definition)))
        c = self.sheet

        def family(row: Sequence[Word], open_: str = "⟨", close: str = "⟩") -> str:
            texts = [c.text(p) for p in row]
            if len(texts) == 1 and open_ == "⟨" and row is not c.S:
                return texts[0]
            return f"{open_}{f',{chr(10)} '.join(texts)}{close}"

        parts = [family(c.S)]
        if c.X:
            parts += [f"X̄ ≔ {family(c.X)}", f"Z̄ ≔ {family(c.Z)}"]
        return Text(",\n".join(parts))

    @cached_property
    def proof(self) -> CodeProof:
        """The proof of ⟦n, k, d⟧, which Lean checks when it is printed or used."""
        return CodeProof(self)

    @property
    def review(self) -> Text:
        """What ⟦n, k, d⟧ says about this code, whether it is proved, and what was chosen here."""
        if self.missing:
            return Text(
                f"{self.text}\n\nThis is a family. {self.title}(3) is one code, and its review says more.",
                prose=True,
            )
        c = self.sheet
        out = [self.text, "", f"⟦{self._size()}⟧ says", *(f"• {t}" for t in _says(c)), ""]
        if c.twice and not c.wrong:
            verb = "is a product" if len(c.twice) == 1 else "are products"
            out.append(
                f"{len(c.twice)} more {verb} of these checks, and left out: "
                f"{_some(map(c.text, c.twice))}."
            )
        if c.chosen and not c.wrong:
            out.append("The logical operators are not in the text, so they were chosen here:")
            out += [f"    {n} = {c.text(p)}" for n, p in c.names[len(c.S) :]]
        if c.d is None:
            out.append("OPEN: nothing is said about the distance.")
        elif not self.proof.gap and (found := self.proof.lightest) is not None:
            out.append(
                f"The distance is not larger than {c.d}: {c.text(found)} is on {many(c.d, 'qubit')}, no "
                "check sees it, and it changes a logical qubit."
            )
        elif not self.proof.gap:
            out.append(f"Nobody looked whether the distance is larger than {c.d}.")
        return Text("\n".join(out).rstrip(), prose=True)

    @property
    def text(self) -> str:
        """The specification, and whether it is proved."""
        if self.missing and not self.theorem:
            return self.spec.text
        return f"{self.spec}\n{self.proof.status}"


def _operators(row: Iterable[Each], names: Mapping[str, Any]) -> Iterator[Word]:
    def every(e: Each, over: Sequence[Any], names: Mapping[str, Any]) -> Iterator[Word]:
        if not over:
            yield _one(e.of, names)
            return
        for i in span(over[0], names):
            yield from every(e, over[1:], {**names, over[0].name: i})

    for e in row:
        yield from every(e, e.over, names)


def _one(e: Expression, names: Mapping[str, Any]) -> Word:
    found, sign = pauli(e, names)
    if sign != FALSE:
        raise LanguageError(f"the sign of {e} is not a number", e.place)
    if not found.observable:
        raise LanguageError(f"{e} is not an observable: its square is −1", e.place)
    return found


def _built(given: Any, names: Mapping[str, Any], name: str) -> dict[str, list[Word] | None]:
    """What a Python function returns: a dictionary with S, X and Z, or a code with hx and hz."""
    if hasattr(given, "hx") and hasattr(given, "hz"):
        return {"S": _rows(given.hx, "X") + _rows(given.hz, "Z"), "X": None, "Z": None}
    if not isinstance(given, Mapping) or "S" not in given or given.keys() - set("SXZ"):
        raise TypeError(
            f"{name} has to return a dictionary with S, X and Z, or a code from scalerqec.codes"
        )
    if ("X" in given) != ("Z" in given):
        raise TypeError(f"{name} has to return X and Z, or neither of them")
    return {
        key: [_one(operator(p) if isinstance(p, str) else p, names) for p in given[key]]
        if key in given
        else None
        for key in "SXZ"
    }


def _rows(matrix: Any, letter: str) -> list[Word]:
    numbers = [int("0" + "".join(map(str, row[::-1])), 2) for row in np.asarray(matrix, int) % 2]
    return [Word(0, v, 0) if letter == "X" else Word(0, 0, v) for v in numbers]


def _sheet(n: int, k: int, d: int | None, given: Mapping[str, list[Word] | None]) -> Sheet:
    """Sorts the operators, and finds what is wrong with them. Lean has the last word about what is right."""
    checks = given["S"] or []
    free, twice = Group(n), list[Word]()
    wrong, line = "", ""
    for p in checks:
        used = free.add(p)
        if used is None:
            continue
        twice.append(p)
        if free.product(used) != p and not wrong:
            others = [own for j, own in enumerate(free.words) if used >> j & 1]
            parts = listed([_plain(n, q) for q in [*others, p]])
            wrong = f"the product of {parts} is −1, so there is no state that passes all checks"
    S = tuple(free.words)
    for i, p in enumerate(S):
        for q in S[:i]:
            if not p.commutes(q):
                wrong, line = f"it does not commute with {_plain(n, q)}", _plain(n, p)
                break
    if not wrong and len(S) != n - k:
        wrong = f"n − k is {n - k}, and there are {len(S)} independent checks"
    xs, zs = given["X"], given["Z"]
    chosen = xs is None or zs is None
    if xs is None or zs is None:
        xs, zs = ([], []) if wrong else algebra.logicals(S, n)
    if not wrong:
        wrong, line = _pairs(n, k, S, xs, zs)
    return Sheet(n, k, d, S, tuple(xs), tuple(zs), tuple(twice), chosen and k > 0, wrong, line)


def _plain(n: int, p: Word) -> str:
    return Sheet(n, 0, None, (), (), ()).text(p)


def _pairs(
    n: int, k: int, checks: Sequence[Word], xs: Sequence[Word], zs: Sequence[Word]
) -> tuple[str, str]:
    """What is wrong with the logical operators, and which one."""
    for bar, row in (("X̄", xs), ("Z̄", zs)):
        if len(row) != k:
            return f"k is {k}, and there are {len(row)} operators {bar}", ""
        for i, p in enumerate(row):
            name = f"{bar} ≔ {_plain(n, p)}" if k == 1 else f"{bar}[{i}] ≔ {_plain(n, p)}"
            for s in checks:
                if not p.commutes(s):
                    return f"it does not commute with the check {_plain(n, s)}", name
            for j, q in enumerate(row[:i]):
                if not p.commutes(q):
                    return f"it does not commute with {bar}[{j}]", name
            for j, q in enumerate(xs if row is zs else ()):
                if p.commutes(q) != (i != j):
                    verb = "commutes" if i == j else "does not commute"
                    return f"it {verb} with X̄[{j}]", name
    return "", ""


def _some(texts: Iterable[str], most: int = 3) -> str:
    all_ = list(texts)
    return ", ".join(all_[:most]) + (f" and {len(all_) - most} more" if len(all_) > most else "")


def _says(c: Sheet) -> list[str]:
    """What the specification says, in words."""
    m = c.n - c.k
    out = []
    if m:
        out.append(
            f"there are {m} checks. They commute, and none is a product of the others"
            if m > 1
            else "there is 1 check"
        )
    if c.k:
        out.append(
            "X̄ and Z̄ commute with all checks, and they anticommute with each other"
            if c.k == 1
            else f"there are {c.k} pairs X̄[i], Z̄[i], which commute with all checks. The two of a pair "
            "anticommute, and all others commute"
        )
    if c.d is not None:
        out.append(
            f"an error on fewer than {many(c.d, 'qubit')} that no check sees changes no logical qubit"
        )
    return out


class CodeProof(Proved):
    """The proof that a code is a ⟦n, k, d⟧ code."""

    theorems = 1

    def __init__(self, of: Code) -> None:
        self.of = of

    @cached_property
    def evidence(self) -> distance.Evidence | Theorem | Word | None:
        """Why the distance is large enough, or an error that shows that it is not. None if nothing was found."""
        if self.of.theorem:
            return self.of.theorem
        c = self.of.sheet
        assert c.d is not None
        return distance.evidence(c.n, c.d, c.S, c.X, c.Z)

    @cached_property
    def lightest(self) -> Word | None:
        """An error on d qubits that no check sees and that changes a logical qubit, if one was found."""
        c = self.of.sheet
        if c.d is None or c.wrong:
            return None
        found = distance.evidence(c.n, c.d + 1, c.S, c.X, c.Z)
        if isinstance(found, Word) and algebra.weight(found) == c.d:
            return found
        light = [p for p in (*c.X, *c.Z) if algebra.weight(p) == c.d]
        return light[0] if light else None

    @property
    def gap(self) -> str:
        if self.of.missing:
            value = f"it needs a value for {listed(self.of.missing)}"
            return "" if self.of.theorem else value
        c = self.of.sheet
        if c.wrong or c.d is None:
            return f"{c.line}: {c.wrong}" if c.line else c.wrong
        if isinstance(self.evidence, Word):
            size = algebra.weight(self.evidence)
            return (
                f"the error {c.text(self.evidence)} is on {many(size, 'qubit')}, no check sees "
                f"it, and it changes a logical qubit. So the distance is not {c.d}"
            )
        if self.evidence is None:
            return (
                f"no proof was found that the distance is {c.d}, and there are too many errors to look at "
                "all of them"
            )
        return ""

    def complete(self) -> None:
        """Raises `Unproved` if there is no proof."""
        if self.gap and self.of.missing:
            raise Unproved(self.of.name, self.gap)
        if self.gap:
            c = self.of.sheet
            raise Unproved(self.of.name, c.wrong or self.gap, c.line)

    @property
    def _numbers(self) -> str:
        if self.of.missing and self.of.theorem:
            return f" for every {self.of.missing[0]} ≥ {self.of.theorem.first}"
        return ""

    def _family(self, theorem: Theorem) -> Text:
        """What Lean checks for all numbers."""
        (name,), d = self.of.missing, self.of.size[2]
        given, first = f"({name} : ℕ)", ""
        if theorem.first:
            given, first = f"{given} (h : 0 < {name})", " h"
        out = [
            f"import {theorem.module}",
            "namespace LogicalQ.Checked",
            f"/-- {self.of.spec} -/",
            f"theorem valid {given} : ({theorem.family} {name}).Is {_in_lean(d)} :=",
            f"  {theorem.name} {name}{first}",
            "",
            "#print axioms valid",
            "end LogicalQ.Checked",
            "",
        ]
        return Text("\n".join(out))

    @cached_property
    def lean(self) -> Text:
        self.complete()
        theorem = self.of.theorem
        if self.of.missing and theorem:
            return self._family(theorem)
        c = self.of.sheet
        rows = {key: _list(row, c.n) for key, row in (("S", c.S), ("X", c.X), ("Z", c.Z))}
        given, why = list[str](), "Sheet.Far.any"
        if theorem:
            why = theorem.of(*self.of.numbers.values())
        else:
            if c.d is not None and isinstance(self.evidence, distance.Evidence):
                given, why = self.evidence.lean()
            given = [
                "/-- For every check an error that only this check sees. -/",
                f"def errors : List (Word {c.n}) := {_list(algebra.witnesses(c.S, c.n), c.n)}",
                *given,
            ]
            why = f"sheet.valid errors {c.d or 0} (by decide +kernel) ({why})"
        out = [
            f"import {theorem.module if theorem else 'LogicalQ.Certificate'}",
            "set_option maxRecDepth 100000",
            "set_option maxHeartbeats 0",
            "namespace LogicalQ.Checked",
            f"/-! {self.of.spec} -/",
            "",
            f"def sheet : Sheet {c.n} {c.k} where",
            *(f"  {key} := {row}" for key, row in rows.items()),
            *given,
            f"/-- {self.of.spec} -/",
            f"theorem valid : sheet.code.Is {c.d or 0} :=",
            f"  {why}",
            "",
            "#print axioms valid",
            "end LogicalQ.Checked",
            "",
        ]
        return Text("\n".join(out))

    @property
    def text(self) -> str:
        """What is proved, and how."""
        out = [f"{self.of.name}   {self.status}", ""]
        if self.of.missing:
            theorem = self.of.theorem
            return "\n".join(
                [*out, *([f"  {theorem}, for each number that is used"] if theorem else [])]
            )
        c = self.of.sheet
        out += [f"  {self.of.spec} means", *(f"    {t}" for t in _says(c))]
        if self.of.theorem:
            out += ["", "  proof", f"    {self.of.theorem}"]
        elif not self.gap:
            out += ["", "  proof"]
            out += [
                f"    only {name} sees the error {c.text(e)}"
                for (name, _), e in list(zip(c.names, algebra.witnesses(c.S, c.n)))[:4]
            ]
            if len(c.S) > 4:
                out.append(f"    and so on for {len(c.S) - 4} more checks")
            if isinstance(self.evidence if c.d else None, distance.Evidence):
                out.append(f"    {self.evidence}")
        return "\n".join(out)


def _in_lean(e: Expression) -> str:
    return f"({e})".replace("·", " * ").replace("−", "-")


def _list(row: Sequence[Word], n: int) -> str:
    return "[" + ",\n    ".join(word(p, n) for p in row) + "]"
