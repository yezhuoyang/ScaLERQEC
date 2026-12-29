"""What stands inside of a program, in every language: numbers, names, applications, sums and products.

The tree is made of `Number`, `Name`, `Index`, `Apply`, `Within`, `Unary`, `Binary`, `Product` and `Quantified`, and of `Range` for
``i ∈ {0..n − 1}``. Parameters are `Typed`, and have a `Type`. ``str`` prints every part, and the printed text gives
the same tree again. `Expressions` reads them; a language adds its own steps and promises to it.

What an expression is, a number, a bit or a Pauli operator, does not follow from the text alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import count
from typing import TypeAlias

from .reader import RAISED, SUBSCRIPTS, Reader
from .source import LanguageError, Node


@dataclass(frozen=True)
class Number(Node):
    """``3`` or ``0.001``."""

    value: int | Fraction  # a fraction is one with a point, such as 0.001

    def __str__(self) -> str:
        text = str(abs(self.value))
        if isinstance(self.value, Fraction):
            digits = next(k for k in count(1) if self.value * 10**k % 1 == 0)
            # before Python 3.12, a fraction cannot be formatted
            whole, rest = divmod(int(abs(self.value) * 10**digits), 10**digits)
            text = f"{whole}.{rest:0{digits}d}"
        return text if self.value >= 0 else f"(−{text})"


@dataclass(frozen=True)
class Name(Node):
    """A word, or ``X̄``."""

    text: str

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Index(Node):
    """``q[i]``, which can also be written ``q₀``. `of` can be ``X̄``. In ``q[r, c]`` the second number is `then`."""

    of: Name
    at: Expression
    then: Expression | None = None

    def __str__(self) -> str:
        return f"{self.of}[{self.at}{f', {self.then}' if self.then else ''}]"


@dataclass(frozen=True)
class Apply(Node):
    """``H(a)``, ``XX(a, b)``, ``X̄[1](a)``, ``M(...)``: a gate, a Pauli operator, or another program."""

    head: Name | Index
    arguments: tuple[Expression, ...]

    def __str__(self) -> str:
        given = f"({', '.join(map(str, self.arguments))})" if self.arguments else ""
        return f"{self.head}{given}"


@dataclass(frozen=True)
class Within(Node):
    """``Surface(3).S[0](m)``: the operator ``S[0]`` of a code, applied to what is no block of this code."""

    code: Type
    of: Apply

    def __str__(self) -> str:
        return f"{self.code}.{self.of}"


@dataclass(frozen=True)
class Unary(Node):
    """``¬b`` or ``−p``."""

    sign: str
    of: Expression

    def __str__(self) -> str:
        return f"{self.sign}{_in(self.of, 7)}"


@dataclass(frozen=True)
class Binary(Node):
    """Two or more parts with the same sign between them."""

    sign: str
    parts: tuple[Expression, ...]

    def __str__(self) -> str:
        level, space = LEVEL[self.sign], "" if self.sign in "·/^" else " "
        first, last = self.parts[0], self.parts[-1]
        inner = first.sign if isinstance(first, Binary) else ""
        if self.sign == "^" and isinstance(last, Number) and isinstance(last.value, int):
            return _in(first, level + (inner == "^")) + str(last.value).translate(RAISED)  # d²
        apart = inner == self.sign or level in APART and LEVEL.get(inner) == level
        return f"{space}{self.sign}{space}".join(
            [_in(first, level + apart), *(_in(p, level + 1) for p in self.parts[1:])]
        )


@dataclass(frozen=True)
class Range(Node):
    """``i ∈ {0..n − 1}``, or only some of these numbers: ``i ∈ {0..n − 1} with i % 2 = 0``."""

    name: str
    first: Expression
    last: Expression
    where: Expression | None = None

    def __str__(self) -> str:
        some = f" with {self.where}" if self.where else ""
        return f"{self.name} ∈ {{{self.first}..{self.last}}}{some}"


@dataclass(frozen=True)
class Product(Node):
    """``∏ i ∈ {0..n − 1}, P``. P can be a product again."""

    over: Range
    of: Expression

    def __str__(self) -> str:
        return f"∏ {self.over}, {_in(self.of, 1 if isinstance(self.of, Product) else 6)}"


@dataclass(frozen=True)
class Quantified(Node):
    """``∀ i ∈ {0..11}, Z̄[i](q) = 1``, or ``∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i]``."""

    sign: str
    over: Range
    of: Expression

    def __str__(self) -> str:
        return f"{self.sign} {self.over}, {self.of}"


Expression: TypeAlias = (
    Number | Name | Index | Apply | Within | Unary | Binary | Product | Quantified
)
LEVEL = {
    "∨": 2,
    "∧": 2,
    "⊕": 2,
    "=": 4,
    "≠": 4,
    "≤": 4,
    "≥": 4,
    "∈": 4,
    "∉": 4,
    "+": 5,
    "−": 5,
    "·": 6,
    "/": 6,
    "%": 6,
    "^": 8,
}
APART = (2, 4)
"""Different signs of these levels do not stand next to each other without parentheses."""
SETS = ("∈", "∉")


def _in(part: Expression, level: int) -> str:
    """A part of an expression, in parentheses if it would be read in another way without them."""
    own = {Product: 1, Quantified: 1, Unary: 7}.get(type(part), 9)
    if isinstance(part, Binary):
        own = LEVEL[part.sign]
    return f"({part})" if own < level else str(part)


@dataclass(frozen=True)
class Type(Node):
    """``𝒬``, ``𝔹``, ``ℕ``, ``ℝ`` or a code, such as ``Surface(3)``; `size` is n in ``𝒬^n``.

    `signs` says what the values of the checks of a block are: s in ``Surface(3)[s]``, ``?`` if they are not known, or ""
    if all of them are 1. A table ``𝔹^(n × m)`` has m `columns`.
    """

    name: str
    size: Expression | None = None
    arguments: tuple[Expression, ...] = ()
    signs: str = ""
    columns: Expression | None = None

    def __str__(self) -> str:
        given = f"({', '.join(map(str, self.arguments))})" if self.arguments else ""
        given += f"[{self.signs}]" * bool(self.signs)
        if self.columns:
            rows, columns = (_in(e, LEVEL["·"]) for e in (self.size, self.columns) if e)
            return f"{self.name}{given}^({rows} × {columns})"
        return self.name + given + (f"^{_in(self.size, 9)}" if self.size else "")


@dataclass(frozen=True)
class Typed(Node):
    """``a b : 𝒬``. A result without a name has the name that stands after ``return``."""

    names: tuple[str, ...]
    type: Type

    def __str__(self) -> str:
        return f"{' '.join(self.names)} : {self.type}" if self.names else str(self.type)


@dataclass(frozen=True)
class Promise(Node):
    """A part of a specification, such as ``p ≤ 1/5``, ``total`` or ``weight ≤ 4``. If it is only assumed, nobody proves
    it, and this is printed wherever it is used.
    """

    of: Expression
    assumed: bool = False

    def __str__(self) -> str:
        return f"assume {self.of}" if self.assumed else str(self.of)


class Expressions(Reader):
    """Reads expressions, ranges, parameters and promises."""

    points = False
    """Whether numbers can have a point, as in 0.001."""
    sets = False
    """Whether ``q ∈ S`` can be an expression."""
    behind: tuple[str, ...] = ()
    """Words that can stand behind a number and are no factor, as in ``again = 1 max 3``."""
    codes = False
    """Whether ``Five.S[0](m)`` can be an expression."""

    def parameters(self) -> tuple[Typed, ...]:
        """``(d : ℕ, p : ℝ) (a b : 𝒬)``, or nothing."""
        found: tuple[Typed, ...] = ()
        while self.take("("):
            found += self.many(self.typed)
            self.need(")", "after the parameters")
        return found

    def promise(self) -> Promise:
        """An expression, perhaps with ``assume`` before it."""
        place, assumed = self.now.place, self.take("assume")
        return Promise(self.expression(), assumed, place=place)

    def typed(self) -> Typed:
        """``a b : 𝒬``."""
        place, names = self.now.place, [self.kind("word", "a name")]
        while self.now.kind == "word":
            names.append(self.kind("word", "a name"))
        self.need(":", "and a type")
        return Typed(tuple(names), self.type(), place=place)

    def type(self) -> Type:
        """``𝒬^n``, ``𝔹^(n × m)``, ``Surface(3)`` or ``Surface(3)[s]``."""
        place = self.now.place
        kind = "type" if self.now.kind == "type" else "word"
        name = self.kind(kind, "a type: 𝒬, 𝔹, ℕ or the name of a code")
        arguments: tuple[Expression, ...] = ()
        if self.take("("):
            arguments = self.many(self.expression)
            self.need(")", "after the numbers of the code")
        signs = ""
        if kind == "word" and self.take("["):
            signs = "?" if self.take("?") else self.kind("word", "the bits of the checks, or ?")
            self.need("]", "after the bits of the checks")
        size = columns = None
        if self.take("^"):
            table = self.take("(")
            size = self.expression(0 if table else 9)
            if table:
                columns = self.expression() if self.take("×") else None
                self.need(")", "that closes the parenthesis")
        return Type(name, size, arguments, signs, columns, place=place)

    def range(self) -> Range:
        """``i ∈ {0..n − 1} with i % 2 = 0``."""
        place = self.now.place
        name = self.kind("word", "the name of the variable")
        self.need("∈", "after the name")
        self.need("{", "and the values, such as {0..4}")
        first = self.expression()
        self.need("..", "and the last value")
        last = self.expression()
        self.need("}", "after the last value")
        where = self.expression() if self.take("with") else None
        return Range(name, first, last, where, place=place)

    def ranges(self) -> tuple[Range, ...]:
        """``i ∈ {0..3}, j ∈ {0..i}``. After a comma can also stand something else."""
        over = [self.range()]
        while self.now.text == "," and self.all[self.at + 2].text == "∈":
            self.at += 1
            over.append(self.range())
            if over[-1].name in (r.name for r in over[:-1]):
                raise LanguageError(f"{over[-1].name} is there already", over[-1].place)
        return tuple(over)

    def expression(self, level: int = 0) -> Expression:
        """What binds at least as strongly as `level`."""
        return self.nested(lambda: self._expression(level))

    def _expression(self, level: int) -> Expression:
        place = self.now.place
        if level <= 7 and self.now.text in ("−", "¬"):
            sign = self.now.text
            self.at += 1
            left: Expression = Unary(sign, self.expression(7), place=place)
        elif level <= 6 and self.take("∏"):
            over = self.range()
            self.need(",", "and the operator for one value")
            left = Product(over, self.expression(6), place=place)
        else:
            left = self.part()
        before = ""  # the sign of `left`, if it was read here and not in parentheses
        if (
            level <= 7
            and isinstance(left, Number)
            and self.now.kind == "word"
            and self.now.text not in self.behind
            and self.all[self.at - 1].kind == "number"
        ):
            left = Binary("·", (left, self.expression(8)), place=place)  # 2m is 2·m
        while (sign := self.now.text) in LEVEL and LEVEL[sign] >= level:
            if sign in SETS and not self.sets:
                break
            there, own = self.now.place, LEVEL[sign]
            self.at += 1
            below = sign == "^" and self.take("−")
            right = self._below() if below else self.expression(own + 1)
            both = Binary(sign, (left, right), place=place)
            if before == sign != "^" and isinstance(left, Binary):
                both = Binary(sign, (*left.parts, right), place=place)
            elif before and own == LEVEL[before] in APART and isinstance(left, Binary):
                last = Binary(sign, (left.parts[-1], right))
                if own == LEVEL["="]:
                    raise LanguageError(f"{before} and {sign} need ∧: {left} ∧ {last}", there)
                late = Binary(before, (*left.parts[:-1], last))
                raise LanguageError(
                    f"{before} and {sign} need parentheses: {late} or {both}", there
                )
            left, before = both, sign
        return left

    def lowered(self) -> Number:
        """The number of a subscript."""
        place = self.now.place
        return Number(int(self.kind("subscript", "").translate(SUBSCRIPTS)), place=place)

    def _below(self) -> Expression:
        """The exponent after a sign: ``10^-5`` is 10⁻⁵."""
        of = self.part()
        if isinstance(of, Number) and isinstance(of.value, int):
            return Number(-of.value, place=of.place)
        return Unary("−", of, place=of.place)

    def part(self) -> Expression:
        """A number, a name, an application, or something in parentheses."""
        place = self.now.place
        if self.take("("):
            inside = self.expression()
            self.need(")", "that closes the parenthesis")
            return inside
        if self.now.kind == "number":
            digits = self.kind("number", "")
            if (
                len(digits.split(".")[0]) > 18 or len(digits) > 40
            ):  # Python writes up to 24 characters
                raise LanguageError("this number is too large", place)
            if "." in digits and not self.points:
                raise LanguageError("only whole numbers can stand here", place)
            return Number(Fraction(digits) if "." in digits else int(digits), place=place)
        if self.now.kind not in ("word", "bar"):
            raise self.expected("a name, a number, a gate or a Pauli operator")
        self.at += 1
        name = Name(self.all[self.at - 1].text, place=place)
        found: Name | Index = name
        if self.codes and self.take("."):
            return self.within(Type(name.text, place=place))
        if self.now.kind == "subscript":
            found = Index(name, self.lowered(), place=place)
        elif self.take("["):
            first = self.expression()
            found = Index(name, first, self.expression() if self.take(",") else None, place=place)
            self.need("]", "after the index")
        if self.take("("):
            arguments = self.many(self.expression)
            self.need(")", "after the arguments")
            if self.codes and found is name and self.take("."):
                return self.within(Type(name.text, None, arguments, place=place))
            return Apply(found, arguments, place=place)
        return found

    def within(self, code: Type) -> Within:
        """What stands after the point in ``Surface(3).S[0](m)``."""
        place, of = self.now.place, self.part()
        if not isinstance(of, Apply):
            raise LanguageError(f"after '{code}.' stands an operator, such as S[0](m)", place)
        return Within(code, of, place=code.place)
