"""Stabilizer codes with a specification, such as ``⟦n, k, d⟧, weight ≤ 4``."""

from __future__ import annotations

import inspect
import textwrap
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, TypeAlias

import numpy as np

from ..language.checked import Numbered, Unproved
from ..language.expressions import Binary, Expression, Number, Type, Typed
from ..language.shown import Text, listed, many, with_comment
from ..language.source import LanguageError
from ..QEC.ldpc import CheckMatrices
from . import _algebra as algebra
from ._algebra import FALSE, Group, Word
from ._built import OfCode, code_of
from ._code_proof import CodeProof, Theorem
from ._css import check_matrices
from ._inside import over
from ._matrices import Rows, Table, tables
from ._meaning import WIDTH, choices, pauli, whole
from ._python.noise_text import in_python
from ._statement import written
from ._syntax import WIDE, Claims, CodeDef, Each, Inside, behind, operator

LETTERS = 16
"""Operators on more qubits are printed as X[3]·Z[7]."""


@dataclass(frozen=True)
class Claim:
    """A promise about a code with given numbers: ``distance ≥ 3``, ``weight ≤ 4`` or ``CSS``."""

    what: str
    sign: str = ""
    value: int = 0
    assumed: bool = False

    def __str__(self) -> str:
        return f"{self.what} {self.sign} {self.value}" if self.sign else self.what


@dataclass(frozen=True)
class Sheet:
    """A code for given numbers: what programs use.

    Attributes:
        n, k: The numbers of qubits and of logical qubits.
        checks: The checks, in the order of the text.
        X, Z: The logical operators, one of each for every logical qubit.
        free: The numbers of the checks that are independent.
        products: For every other check, of which of these it is the product: they are the bits of a number.
        chosen: Whether the logical operators were chosen here, because the text does not have them.
        wrong: Why this is not such a code, or "".
        line: The operator that is wrong, if it is one.
        written: The checks, X̄ and Z̄ as they stand in the text, with numbers in the place of names. What has no text
            is there as it is printed.
        name: Such as ``Surface(3)``.
    """

    n: int
    k: int
    checks: tuple[Word, ...]
    X: tuple[Word, ...]
    Z: tuple[Word, ...]
    free: tuple[int, ...] = ()
    products: tuple[int, ...] = ()
    chosen: bool = False
    wrong: str = ""
    line: str = ""
    written: tuple[tuple[Expression, ...], ...] = field(default=(), compare=False)
    name: str = field(default="", compare=False)

    @property
    def S(self) -> tuple[Word, ...]:
        """The independent checks."""
        return tuple(self.checks[i] for i in self.free)

    @property
    def others(self) -> tuple[int, ...]:
        """The numbers of the checks that are products of these."""
        return tuple(i for i in range(len(self.checks)) if i not in self.free)

    def text(self, p: Word, letters: bool = False) -> str:
        """An operator as people read it: ``XZZXI`` for a small code, and ``X[0]·Z[7]`` for a larger one.

        `letters` asks for one letter for each qubit, whatever the size.
        """
        minus = "−" if (p.a - (p.x & p.z).bit_count()) % 4 else ""
        if letters or self.n <= LETTERS:
            return minus + "".join(p.letter(q) for q in range(self.n))
        parts = [f"{p.letter(q)}[{q}]" for q in range(self.n) if p.qubits >> q & 1]
        return minus + ("·".join(parts) or "1")

    def row(self, bar: str) -> str:
        """``X̄ = P``, or ``X̄ = ⟨P, Q⟩`` if there are several."""
        texts = [self.text(p) for p in (self.X if bar == "X̄" else self.Z)]
        return f"{bar} = {texts[0] if len(texts) == 1 else family(texts)}"


def family(texts: Sequence[str]) -> str:
    """``⟨P, Q⟩``, in several lines if one is too long."""
    line = f"⟨{', '.join(texts)}⟩"
    return line if len(line) <= WIDE else f"⟨{f',{chr(10)} '.join(texts)}⟩"


@dataclass(frozen=True)
class Signed:
    """Blocks of a code whose checks are not all 1, see `Code.__getitem__`."""

    code: Code
    signs: str


class Code(Numbered):
    """A stabilizer code. Print it, or one of its parts: ``.spec``, ``.program``, ``.proof``.

    `code` reads one from a text. It can also be made here:

    .. code-block:: python

        Code("Five", n=5, k=1, d=3, x="XXXXX", z="ZZZZZ", checks=["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], weight=4)

    Args:
        definition: The name, if the operators are given here. Or a tree, or a Python function that returns the operators.
        claims: The specification, if the definition is a function.
        numbers: Values of its parameters. ``code(3)`` gives them later.
        theorem: The proof for all numbers, if the library has one.
        n: The number of qubits.
        k: The number of logical qubits.
        d: The distance. ``"≥ 3"`` or ``"≤ 3"`` for only one end of it.
        checks: The checks, such as ``"XZZXI"``, ``"X[0]·Z[3]"`` or ``X[0] * Z[3]``.
        x: X̄, or a list for several logical qubits. Without x and z, they are chosen for you.
        z: Z̄, or a list.
        weight: Every check is on at most so many qubits.
        degree: Every qubit is in at most so many checks.
        css: Every check has only X or only Z.
        assume: Promises that are not proved, such as ``["distance ≥ 12"]``.
        library: Other codes, by name, for ``Outer ∘ Inner``.
    """

    def __init__(
        self,
        definition: CodeDef | Callable[..., Any] | str,
        claims: Claims | None = None,
        numbers: Mapping[str, int] | None = None,
        theorem: Theorem | None = None,
        *,
        n: int = 0,
        k: int = 0,
        d: int | str | None = None,
        checks: Sequence[Any] = (),
        x: Any = None,
        z: Any = None,
        weight: int | None = None,
        degree: int | None = None,
        css: bool = False,
        assume: Sequence[str] = (),
        library: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(definition, str):
            promises = [
                f"{w} ≤ {v}" for w, v in (("weight", weight), ("degree", degree)) if v is not None
            ]
            promises += ["CSS"] * css + [f"assume {p}" for p in assume]
            definition = code_of(definition, n, k, d, checks, x, z, promises)
        self.definition, self.numbers, self.theorem = definition, dict(numbers or {}), theorem
        self.library: Mapping[str, Any] = {} if library is None else library
        if isinstance(definition, CodeDef):
            self.title, self.claimed = definition.name, definition.claims
            self.parameters = definition.parameters
            for t in definition.parameters:
                if t.type != Type("ℕ"):
                    raise LanguageError(f"the parameters of a code are numbers, not {t}", t.place)
        else:
            assert claims
            self.title, self.claimed = definition.__name__, claims
            names = tuple(inspect.signature(definition).parameters)
            self.parameters = (Typed(names, Type("ℕ")),) if names else ()

    def _with(self, numbers: dict[str, int]) -> Code:
        return Code(self.definition, self.claimed, numbers, self.theorem, library=self.library)

    def __eq__(self, other: object) -> bool:
        """Whether both have the same tree and the same numbers. A Python function is the same only as itself."""
        if not isinstance(other, Code):
            return NotImplemented
        mine, its = (
            (c.definition, c.title, c.claimed, c.numbers, *map(c.library.get, c._names))
            for c in (self, other)
        )
        return mine == its

    __hash__ = None  # type: ignore[assignment]

    @property
    def type(self) -> Type:
        """The type of a block, such as ``Surface(3)``."""
        values = [Number(self.numbers[n]) for t in self.parameters for n in t.names]
        return Type(self.title, None, tuple(values))

    # A code inside a code

    @property
    def inside(self) -> Inside | None:
        """``Outer ∘ Inner``, if the text says this."""
        checks = self.definition.checks if isinstance(self.definition, CodeDef) else None
        return checks if isinstance(checks, Inside) else None

    @property
    def _names(self) -> tuple[str, ...]:
        return (self.inside.outer.name, self.inside.inner.name) if self.inside else ()

    @cached_property
    def families(self) -> tuple[Code, ...]:
        """The outer code and the inner code, without their numbers. Nothing if the text gives the checks.

        Raises:
            LanguageError: If one of them is not known.
        """
        if not (inside := self.inside):
            return ()
        found = list[Code]()
        for t in (inside.outer, inside.inner):
            code = self.library.get(t.name)
            if not isinstance(code, Code):
                raise LanguageError(f"{t.name} is no code that is known here", t.place)
            if t.size or len(t.arguments) != len(code.missing):
                numbers = f" needs {many(len(code.missing), 'number')}, for {listed(code.missing)}"
                raise LanguageError(
                    code.title + (numbers if code.missing else " has no numbers"), t.place
                )
            found.append(code)
        if self.claimed.x or self.claimed.z:
            outer, inner = (c.title for c in found)
            raise LanguageError(
                f"X̄ and Z̄ of {inside} are those of {outer}, with X̄ and Z̄ of {inner} in the place of X and Z. "
                "So they are not in the text",
                self.claimed.place,
            )
        return tuple(found)

    @cached_property
    def parts(self) -> tuple[Code, ...]:
        """The outer code and the inner code, for the given numbers."""
        if not (inside := self.inside):
            return ()
        found = [
            code(*map(self.number, t.arguments)) if t.arguments else code
            for code, t in zip(self.families, (inside.outer, inside.inner))
        ]
        if (k := found[1].sheet.k) != 1:
            raise LanguageError(
                f"{found[1].type} has {many(k, 'logical qubit')}. A code that stands behind ∘ has one",
                inside.inner.place,
            )
        return tuple(found)

    def _over(self, n: int) -> dict[str, list[Operator] | None]:
        """The operators of ``Outer ∘ Inner``."""
        outer, inner = self.parts
        if n != outer.sheet.n * inner.sheet.n:
            raise LanguageError(
                f"n is {n}, and {outer.type} ∘ {inner.type} has {many(outer.sheet.n, 'block')} of "
                f"{many(inner.sheet.n, 'qubit')}",
                self.claimed.size.place,
            )
        return {b: [(p, None) for p in row] for b, row in over(outer.sheet, inner.sheet).items()}

    def __getitem__(self, signs: Any) -> Signed:
        """The type of a block whose check i has the value ``(−1)^s[i]``: ``Surface(3)[s]`` for a program that is built.
        If the checks can have every value, it is ``Surface(3)["?"]``.
        """
        if isinstance(signs, (int, slice)):
            raise TypeError(f"{self.name}[…] takes the bits of the checks, or '?'")
        return Signed(self, str(signs))

    @property
    def S(self) -> OfCode:
        """In a program that is built, ``Surface(3).S[0](m)`` is the value of the check 0, if m[i] is the result of the
        qubit i: the sum of the results of the qubits in this check.
        """
        return OfCode(self, "S")

    @property
    def Xbar(self) -> OfCode:
        """The same for the operator X̄, such as ``Surface(3).Xbar(m)``."""
        return OfCode(self, "X̄")

    @property
    def Zbar(self) -> OfCode:
        """The same for the operator Z̄, such as ``Surface(3).Zbar(m)``."""
        return OfCode(self, "Z̄")

    @cached_property
    def sheet(self) -> Sheet:
        """The operators, for the given numbers.

        Raises:
            LanguageError: If an operator cannot be read.
        """
        if self.missing:
            raise ValueError(f"{self.title} needs a value for {listed(self.missing)}")
        size = self.claimed.size
        n, k = whole(size.n, self.numbers), whole(size.k, self.numbers)
        if n < 1 or not 0 <= k <= n:
            raise LanguageError(f"{self.name} has the size ⟦{n}, {k}⟧", size.place)
        names = {**self.numbers, WIDTH: n}
        rows = {"S": self._operators, "X": self.claimed.x, "Z": self.claimed.z}
        given = {b: None if r is None else list(_operators(r, names)) for b, r in rows.items()}
        if self.inside:
            given = self._over(n)
            if wrong := next(
                (f"{c.name}: {c.sheet.wrong}" for c in self.parts if c.sheet.wrong), ""
            ):
                return Sheet(n, k, (), (), (), wrong=wrong, name=str(self.type))
        for letter, matrix in self.matrices.items():
            if matrix.cols != n:
                raise LanguageError(
                    f"n is {n}, and the matrix for {letter} has {many(matrix.cols, 'column')}",
                    size.place,
                )
            made = [Word(0, r, 0) if letter == "X" else Word(0, 0, r) for r in matrix.rows]
            given["S"] = (given["S"] or []) + [(p, None) for p in made]
        if not isinstance(self.definition, CodeDef):
            built = _built(self.definition(**self.numbers), names, self.name)
            if given["X"] is not None and built["X"] is not None:
                raise TypeError(f"{self.name} has X̄ and Z̄ twice: in the text, and in the function")
            given = {b: row if row is not None else built[b] for b, row in given.items()}
        return replace(_sheet(n, k, given), name=str(self.type))

    @cached_property
    def tables(self) -> dict[str, Table]:
        """The matrices of the text, by name, for the given numbers."""
        where = self.definition.where if isinstance(self.definition, CodeDef) else ()
        return tables(self.rows, where, self.number)

    @property
    def rows(self) -> tuple[Rows, ...]:
        """``X: A`` and ``Z: B``, if the text has matrices."""
        return self.definition.matrices if isinstance(self.definition, CodeDef) else ()

    @property
    def _operators(self) -> tuple[Each, ...] | None:
        """The checks, if the text has operators."""
        checks = self.definition.checks if isinstance(self.definition, CodeDef) else None
        if checks is None or self.rows or isinstance(checks, Inside):
            return None
        return tuple(c for c in checks if isinstance(c, Each))

    def number(self, e: Expression) -> int:
        """The value of an expression, for the given numbers."""
        return whole(e, self.numbers)

    @property
    def matrices(self) -> dict[str, Table]:
        """The matrix whose rows are the X checks, and the one for Z, if the text has matrices."""
        return {letter: self.tables[letter] for letter in "XZ" if letter in self.tables}

    def check_matrices(self, round: Any = None, *, unproved: bool = False) -> CheckMatrices:
        """The same code for the rest of ScaLERQEC: its X checks and its Z checks as arrays, for memory circuits and decoders.

        .. code-block:: python

            circuit = Surface(5).check_matrices(SurfaceRound).memory(rounds=5)

        Args:
            round: A program that measures all checks once, in their order, such as ``SurfaceRound``. Its time steps are the
                `schedule`. If it needs numbers, it gets those of the code. Without it, there is no schedule.
            unproved: Also if the specification of the code or of the round is not proved. Then there is a warning.

        Raises:
            Unproved: If one of them is not proved.
            ValueError: If a check has X and Z, or if the program does not measure these checks with one ancilla for each.
        """
        if round is not None and round.missing:
            round = round(**{n: self.numbers[n] for n in round.missing if n in self.numbers})
        made = check_matrices(self.name, self.sheet.n, self.sheet.checks, round)
        for one in (self,) if round is None else (self, round):
            if why := one.proof.missing:
                if not unproved:
                    raise Unproved(one.name, why)
                warnings.warn(f"THE SPECIFICATION OF {one.name} IS NOT PROVED: {why}", stacklevel=2)
        return made

    @cached_property
    def claims(self) -> tuple[Claim, ...]:
        """The promises beside n, k, X̄ and Z̄, for the given numbers. ⟦n, k, d⟧ has two: distance ≥ d and ≤ d."""
        size, found = self.claimed.size, list[Claim]()
        if size.d is not None:
            d = whole(size.d, self.numbers)
            found += [Claim("distance", sign, d) for sign in size.sign or "≥≤"]
        for p in self.claimed.promises:
            if isinstance(p.of, Binary):
                value = whole(p.of.parts[1], self.numbers)
                signs = "≥≤" if p.of.sign == "=" else p.of.sign
                found += [Claim(str(p.of.parts[0]), s, value, p.assumed) for s in signs]
            else:
                found.append(Claim(str(p.of), assumed=p.assumed))
        if any(c.what == "distance" for c in found) and self.sheet.k == 0:
            raise LanguageError(
                f"{self.name} has no logical qubit, so it has no distance: write ⟦n, 0⟧", size.place
            )
        if any(c.what == "distance" and c.value < 1 for c in found):
            raise LanguageError(f"the distance of {self.name} is at least 1", size.place)
        return tuple(dict.fromkeys(found))

    @property
    def spec(self) -> Text:
        """The specification. This is what people review, with `program`: a code is its operators."""
        if self.missing:
            head = f"{self.name} ({' '.join(self.missing)} : ℕ)"
            return Text(behind(self.name, head, self.claimed.parts))
        c, size = self.sheet, self.claimed.size
        last = f", {size.sign} {whole(size.d, self.numbers)}".replace(",  ", ", ") if size.d else ""
        from_ = self._from
        rows = [c.row(bar) for bar in ("X̄", "Z̄") if c.k and not from_]
        parts = [f"⟦{c.n}, {c.k}{last}⟧", *rows]
        for p in self.claimed.promises:
            value = (
                f" {p.of.sign} {whole(p.of.parts[1], self.numbers)}"
                if isinstance(p.of, Binary)
                else ""
            )
            what = p.of.parts[0] if isinstance(p.of, Binary) else p.of
            parts.append(f"{'assume ' * p.assumed}{what}{value}")
        text = behind(self.name, self.name, parts)
        if from_ and c.k and not c.wrong:
            line = f"{c.row('X̄')}, {c.row('Z̄')}"
            if "\n" in line or len(line) > WIDE - 40:
                line = f"{many(2 * c.k, 'operator')}, which .review shows"
            gap = "\n  -- " if self.inside else " "
            text += f"\n  -- X̄ and Z̄ are not in the text. {from_}:{gap}{line}"
        return Text(text)

    @property
    def _from(self) -> str:
        """Where X̄ and Z̄ come from, if they are not in the text."""
        if self.inside:
            return f"They follow from {' and '.join(str(p.type) for p in self.parts)}"
        return "Chosen here" if self.sheet.chosen else ""

    @property
    def program(self) -> Text:
        """The checks."""
        if self.missing:
            if isinstance(self.definition, CodeDef):
                return Text(self.definition.body)
            return Text(textwrap.dedent(inspect.getsource(self.definition)))
        if isinstance(self.definition, CodeDef) and (self.rows or self.inside):
            return Text(self.definition.body)
        return Text(family([self.sheet.text(p) for p in self.sheet.checks]))

    @property
    def letters(self) -> Text:
        """The checks, X̄ and Z̄ with one letter for each qubit, also for a large code."""
        if self.missing:
            return self.program
        c = self.sheet
        rows = [(f"S[{i}]", p) for i, p in enumerate(c.checks)]
        for bar, row in (("X̄", c.X), ("Z̄", c.Z)):
            rows += [(f"{bar}{f'[{j}]' * (c.k > 1)}", p) for j, p in enumerate(row)]
        wide = max(len(name.replace("\u0304", "")) for name, _ in rows)
        gaps = [" " * (wide - len(name.replace("\u0304", ""))) for name, _ in rows]
        return Text(
            "\n".join(f"{n}{g} = {c.text(p, letters=True)}" for (n, p), g in zip(rows, gaps))
        )

    @property
    def proof(self) -> CodeProof:
        """The proof of the specification, which Lean checks when it is printed or used, if there is no record."""
        return self.given or self.found  # type: ignore[return-value]  # `Given` has less

    @cached_property
    def found(self) -> CodeProof:
        """The proof that was found here."""
        return CodeProof(self)

    @property
    def means(self) -> str:
        """What the statement in Lean says, for people who read it for the first time."""
        own = [c for c in self.claims if not c.assumed]
        return "\n".join(["This says", *(f"• {t}" for t in _says(self.sheet, own))])

    @property
    def review(self) -> Text:
        """What the specification says in words, whether it is proved, and what was chosen here."""
        head = self.spec.text
        if self._every or not self.missing:
            head += f"\n{self.proof.status.text}"
        if self.missing:
            why = f"{self.theorem.why}\n" if self.theorem else ""
            if self.inside:
                two = str(self.inside.outer), str(self.inside.inner)
                why = "\n".join(["This says", *self._blocks(*two), "", ""])
                if self._every:
                    why += f"One proof is for every size. It uses the proofs of {' and '.join(two)}, which are for every size, too.\n"
            return Text(
                f"{head}\n\n{why}This is a family. {self.title}({', '.join('3' * len(self.missing))}) is one code, and its review says more.",
                prose=True,
            )
        c = self.sheet
        out = [head, "", "This says", *(f"• {t}" for t in _says(c, self.claims)), ""]
        if self.rows:
            rows = listed([f"every row of {r.of} is a product of {r.letter}" for r in self.rows])
            out[3:3] = [f"• the checks are given by matrices: {rows}"]
        if self.inside:
            out[3:3] = self._blocks(*(str(p.type) for p in self.parts))
        if self._from and c.k and not c.wrong:
            out.append(f"X̄ and Z̄ are not in the text. {self._from}:")
            for bar, row in (("X̄", c.X), ("Z̄", c.Z)):
                out += [f"    {bar}{f'[{j}]' * (c.k > 1)} = {c.text(p)}" for j, p in enumerate(row)]
            out.append("")
        if self.theorem and self.theorem.why:
            out.append(f"One proof is for every size. {self.theorem.why}")
        if not c.wrong:
            out += self._open()
        return Text("\n".join(out).rstrip(), prose=True)

    @property
    def _every(self) -> bool:
        """Whether one proof is for every number."""
        return bool(self.theorem or self.inside and self.missing and not self.proof.gap)

    def _blocks(self, outer: str, inner: str) -> list[str]:
        """What ``outer ∘ inner`` is, in words."""
        return [
            f"• in the place of every qubit of {outer} is a block of {inner}. Every block has the checks of {inner}",
            f"• the checks, X̄ and Z̄ of {outer} are there, too, with X̄ and Z̄ of a block in the place of X and Z",
        ]

    def _open(self) -> list[str]:
        """What the specification does not say, and what nobody proves."""
        own = [f"ASSUMED, and not proved: {c}." for c in self.claims if c.assumed]
        ends = {c.sign for c in self.claims if c.what == "distance"}
        if not ends and self.sheet.k:
            own.append("OPEN: nothing is said about the distance.")
        elif ends == {"≥"}:
            own.append("OPEN: the distance can be larger.")
        elif ends == {"≤"}:
            own.append("OPEN: the distance can be smaller. No error is excluded.")
        return own

    @property
    def python(self) -> Text:
        """The same code as a Python function with ``@code``. If a Python function gives the checks, it is this one.

        Raises:
            ValueError: If a name in the text cannot be a name in Python.
        """
        if isinstance(self.definition, CodeDef):
            return Text(in_python(self.definition, self.library))
        return Text(textwrap.dedent(inspect.getsource(self.definition)))

    @property
    def text(self) -> str:
        """The whole code, which `code` reads again, and in a comment whether it is proved."""
        tree = self.definition
        if not isinstance(tree, CodeDef):
            if self.missing:
                return with_comment(self.spec.text, "a Python function gives the checks")
            try:
                tree = self._written()
            except LanguageError:
                claims = behind(self.name, self.name, self.claimed.parts)
                return with_comment(claims, self._status)
        if self.missing and not self._every:
            return with_comment(
                str(tree), f"to be proved, it needs a value for {listed(self.missing)}"
            )
        numbers = "".join(f"{k} = {v}\n" for k, v in self.numbers.items() if tree.parameters)
        return with_comment(str(tree), numbers + self._status)

    def _written(self) -> CodeDef:
        """The tree, if a Python function gives the operators: with the values of the parameters."""

        def value(e: Expression) -> Number:
            return Number(whole(e, self.numbers))

        size, row = self.claimed.size, []
        for p in self.claimed.promises:
            of = p.of
            if isinstance(of, Binary):
                of = replace(of, parts=(of.parts[0], value(of.parts[1])))
            row.append(replace(p, of=of))
        checks, x, z = (tuple(map(Each, ops)) for ops in self.sheet.written)
        given = Claims(
            replace(size, n=value(size.n), k=value(size.k), d=size.d and value(size.d)),
            None if self.sheet.chosen else x,
            None if self.sheet.chosen else z,
            tuple(row),
        )
        return CodeDef(self.title, (), given, checks)


Operator: TypeAlias = tuple[Word, Expression | None]
"""An operator, and how it is written, if there is a text."""


def _operators(row: Iterable[Each], names: Mapping[str, Any]) -> Iterator[Operator]:
    for e in row:
        for own in choices(e.over, names):
            yield _one(e.of, own)


def _one(e: Expression, names: Mapping[str, Any]) -> Operator:
    found, sign = pauli(e, names)
    if sign != FALSE:
        raise LanguageError(f"the sign of {e} is not a number", e.place)
    if not found.observable:
        raise LanguageError(f"{e} is not an observable: its square is −1", e.place)
    return found, written(e, names)


def _built(given: Any, names: Mapping[str, Any], name: str) -> dict[str, list[Operator] | None]:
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


def _rows(matrix: Any, letter: str) -> list[Operator]:
    numbers = [int("0" + "".join(map(str, row[::-1])), 2) for row in np.asarray(matrix, int) % 2]
    return [(Word(0, v, 0) if letter == "X" else Word(0, 0, v), None) for v in numbers]


def _sheet(n: int, k: int, given: Mapping[str, list[Operator] | None]) -> Sheet:
    """Sorts the operators, and finds what is wrong with them. Lean has the last word about what is right."""
    checks = [p for p, _ in given["S"] or []]
    group, free, products = Group(n), list[int](), list[int]()
    wrong, line = "", ""
    for i, p in enumerate(checks):
        used = group.add(p)
        if used is None:
            free.append(i)
            continue
        products.append(used)
        if group.product(used) != p and not wrong:
            others = [own for j, own in enumerate(group.words) if used >> j & 1]
            parts = listed([_plain(n, q) for q in [*others, p]])
            wrong = f"the product of {parts} is −1, so there is no state that passes all checks"
    S = tuple(group.words)
    crossings = algebra.Crossings(S)
    for i, p in enumerate(S):
        if earlier := crossings.of(p) & (1 << i) - 1:
            q = S[next(algebra.bits(earlier))]
            wrong, line = f"it does not commute with {_plain(n, q)}", _plain(n, p)
    if not wrong and len(S) != n - k:
        wrong = f"n − k is {n - k}, and there are {len(S)} independent checks"
    chosen = given["X"] is None or given["Z"] is None
    xs, zs = ([p for p, _ in given[bar] or []] for bar in "XZ")
    if chosen and not wrong:
        xs, zs = algebra.logicals(S, n)
    if not wrong:
        wrong, line = _pairs(n, k, S, xs, zs)
    return Sheet(
        n,
        k,
        tuple(checks),
        tuple(xs),
        tuple(zs),
        tuple(free),
        tuple(products),
        chosen and k > 0,
        wrong,
        line,
        tuple(
            tuple(e or operator(_plain(n, p)) for p, e in given[bar] or [(p, None) for p in row])
            for bar, row in (("S", checks), ("X", xs), ("Z", zs))
        ),
    )


def _plain(n: int, p: Word) -> str:
    return Sheet(n, 0, (), (), ()).text(p)


def _pairs(
    n: int, k: int, checks: Sequence[Word], xs: Sequence[Word], zs: Sequence[Word]
) -> tuple[str, str]:
    """What is wrong with the logical operators, and which one."""
    crossings = algebra.Crossings(checks)
    for bar, row in (("X̄", xs), ("Z̄", zs)):
        if len(row) != k:
            return f"k is {k}, and there are {len(row)} operators {bar}", ""
        for i, p in enumerate(row):
            name = f"{bar} = {_plain(n, p)}" if k == 1 else f"{bar}[{i}] = {_plain(n, p)}"
            if changed := crossings.of(p):
                s = checks[next(algebra.bits(changed))]
                return f"it does not commute with the check {_plain(n, s)}", name
            for j, q in enumerate(row[:i]):
                if not p.commutes(q):
                    return f"it does not commute with {bar}[{j}]", name
            for j, q in enumerate(xs if row is zs else ()):
                if p.commutes(q) != (i != j):
                    verb = "commutes" if i == j else "does not commute"
                    return f"it {verb} with X̄[{j}]", name
    return "", ""


def _says(c: Sheet, claims: Iterable[Claim]) -> list[str]:
    """What the specification says, in words."""
    m, out = c.n - c.k, list[str]()
    if m:
        out.append(
            f"{m} checks are independent. All checks commute"
            if m > 1
            else "there is 1 independent check"
        )
    if c.others and not c.wrong:
        more = len(c.others)
        out[-1] += f". {more} more {'is a product' if more == 1 else 'are products'} of these"
    if c.k:
        out.append(
            "X̄ and Z̄ commute with all checks, and they anticommute with each other"
            if c.k == 1
            else f"there are {c.k} pairs X̄[i], Z̄[i], which commute with all checks. The two of a pair "
            "anticommute, and all others commute"
        )
    words = {
        "distance≥": "{}: an error on fewer than {} that no check sees changes no logical qubit",
        "distance≤": "{}: there is an error on at most {} that no check sees and that changes a logical qubit",
        "weight≤": "{}: every check is on at most {}",
        "degree≤": "{}: every qubit is in at most {}",
        "CSS": "{}: every check has only X or only Z",
    }
    for claim in claims:
        unit = "check" if claim.what == "degree" else "qubit"
        text = words[claim.what + claim.sign].format(claim, many(claim.value, unit))
        out.append(f"{'(assumed) ' * claim.assumed}{text}")
    return out


__all__ = ["Claim", "Code", "CodeProof", "Sheet", "Theorem"]
