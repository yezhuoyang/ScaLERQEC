"""The text of a test: its tree, how it is read, and how it is printed.

::

    test Memory (d : ℕ) (p : ℝ) ⊨
      ℙ[fail] ≤ 1/100 for d = 3, p = 1/1000 by measure,
      ℙ[fail] = 3.1·10⁻³ ± 4 % for d = 5, p = 1/500 by paper [2312.04522, Fig. 3] ≔
      memory(surface_code(d), d)  |  SI1000(p)  |  pymatching

    test     ::= "test" name params ["⊨" claim, …] "≔" program "|" noise ["|" decoder] ["|" "discard if" condition]
    params   ::= "(" name … ":" ("ℕ" | "ℝ") ")" …
    program  ::= expression | "{" a circuit, or a program with IF and WHILE "}"
    noise    ::= expression | "own noise"
    decoder  ::= expression | "no decoder"
    claim    ::= what ["for" range, …] ["by measure" | "by paper [" source "]" ["within" error]]
    what     ::= quantity ("≤" | "≥") number | number "≤" quantity "≤" number | quantity "=" number ["±" error]
               | quantity "=" number "at" name "=" number ["±" error]
    number   ::= also, for a paper, a number with its interval: number "(" number "to" number ")"
    quantity ::= "ℙ[fail]" | "ℙ[accept]" | "ℙ[given up]" | "ℙ[" result "≠" input "]" | "𝔼[" counter "]"
    error    ::= number ["%"]
    range    ::= name "=" number | name "∈" "{" number, … "}" | name "∈" "{" number ".." number "}" | inequality

A theorem has the same form, and every claim in it needs a proof::

    theorem Memory (p : ℝ) ⊨ p ≤ 1/2, ℙ[L ≠ x] = 3·p² − 2·p³ ≔ Repetition ∥ Flip(p) ∥ Majority

    theorem  ::= "theorem" name params "⊨" [inequality, …] claim, … "≔" program "∥" noise "∥" decoder

``∥`` and ``|`` are the same sign. A number is an expression, in which the parameters can stand. ``print`` gives a text, and
the text gives the same tree.
"""

from __future__ import annotations

import itertools
import operator
import re
import textwrap
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from functools import reduce
from typing import Any, TypeAlias, TypeVar

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Expressions,
    Index,
    Name,
    Number,
    Range,
    Typed,
    Unary,
)
from ..language.reader import _COLORS, _TOKEN, COMMON, WORDS
from ..language.shown import listed
from ..language.source import LanguageError, Node, Place
from ..rare.estimate import Share

WIDTH = 116
FAIL, ACCEPT, GIVEN_UP = "ℙ[fail]", "ℙ[accept]", "ℙ[given up]"
RULES: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "−": operator.sub,
    "·": operator.mul,
    "/": operator.truediv,
    "^": operator.pow,
}
NONE = "none"  # the name of the decoder that does nothing
STATISTICS = 3.2905 / 1.9600  # from the errors of 95 % that papers give to those of 99.9 %
SIGNS = COMMON._replace(
    pattern=re.compile(
        r"(?P<source>by\s+paper\s*\[[^\]\n]*\])"
        r"|(?P<float>[0-9]+(?:\.[0-9]+)?[eE][+-]?[0-9]+(?!\w))"  # 4e-05, as Python prints it
        f"|{_TOKEN.pattern}"
    ),
    words=(*WORDS, "by", "at", "within", "to"),
)

Numbers: TypeAlias = Mapping[str, Expression]
"""What parameters are."""
N = TypeVar("N", bound=Node)


def filled(of: N, numbers: Numbers) -> N:
    """The same with numbers instead of these names."""

    def inside(part: Any) -> Any:
        if isinstance(part, tuple):
            return tuple(map(inside, part))
        if isinstance(part, Name):
            return numbers.get(part.text, part)
        if not isinstance(part, Node):
            return part
        own = {f.name: getattr(part, f.name) for f in fields(part) if f.name != "place"}
        return replace(
            part,
            **{key: x if key == "head" else inside(x) for key, x in own.items()},
        )

    return inside(of)


def fraction(of: Expression) -> Fraction:
    """The value of a number, or of a sum, a product, a quotient or a power of numbers."""
    if isinstance(of, Number):
        return Fraction(of.value)
    if isinstance(of, Unary) and of.sign == "−":
        return -fraction(of.of)
    if isinstance(of, Binary) and of.sign in RULES:
        parts = [fraction(p) for p in of.parts]
        whole = of.sign != "^" or all(p.denominator == 1 and abs(p) < 1000 for p in parts[1:])
        try:
            if whole:
                return Fraction(reduce(RULES[of.sign], parts))
        except ZeroDivisionError:
            pass
    raise LanguageError(f"{of} is no number. Write one, such as 1/100 or 4·10⁻⁵", of.place)


@dataclass(frozen=True)
class Quantity(Node):
    """``ℙ[fail]``, ``ℙ[L ≠ x]``, or ``𝔼[attempts]``."""

    sign: str
    of: str

    def __str__(self) -> str:
        return f"{self.sign}[{self.of}]"

    @property
    def compared(self) -> tuple[str, str] | None:
        """``L`` and ``x`` for ``ℙ[L ≠ x]``: a result of a program with a specification, and the bit that goes in."""
        result, sign, given = self.of.partition(" ≠ ")
        return (result, given) if sign else None


@dataclass(frozen=True)
class Error(Node):
    """``5 %`` of a value, or an absolute one."""

    size: Expression
    percent: bool = False

    def __str__(self) -> str:
        return f"{self.size}{' %' * self.percent}"

    def of(self, value: Fraction) -> Fraction:
        """How much it is for this value."""
        return fraction(self.size) * (abs(value) / 100 if self.percent else 1)


@dataclass(frozen=True)
class Interval(Node):
    """``(3.0·10⁻⁵ to 4.1·10⁻⁵)``: the interval of 95 % that a paper gives."""

    low: Expression
    high: Expression

    def __str__(self) -> str:
        return f"({self.low} to {self.high})"


@dataclass(frozen=True)
class Values(Node):
    """``d = 3``, or ``p ∈ {1/1000, 1/2000}``."""

    name: str
    values: tuple[Expression, ...]

    def __str__(self) -> str:
        if len(self.values) == 1:
            return f"{self.name} = {self.values[0]}"
        return f"{self.name} ∈ {{{', '.join(map(str, self.values))}}}"


@dataclass(frozen=True)
class Claim(Node):
    """What is claimed about a number.

    Attributes:
        of: The number.
        low, high: It is between these.
        value, error: It is this value, and not farther from it than the error. A published number can have an
            `Interval` instead.
        at, crosses: With ``at p = value ± error``, the value is that of p, and there `of` is equal to `crosses`.
        over: For which parameters: `Values`, a `Range`, or an inequality.
        by: "measure" if a measurement is enough, "paper" if it is a published number that shall be measured
            again, "" if only a proof is enough.
        source: Where the paper says it.
        within: So far the truth may be from a published number, beside its error.
    """

    of: Quantity
    low: Expression | None = None
    high: Expression | None = None
    value: Expression | None = None
    error: Error | Interval | None = None
    at: str = ""
    crosses: Expression | None = None
    over: tuple[Values | Range | Expression, ...] = ()
    by: str = ""
    source: str = ""
    within: Error | None = None

    def __str__(self) -> str:
        of, error = str(self.of), f" {self.error}" if self.error else ""
        error = error.replace(" ", " ± ", 1) if isinstance(self.error, Error) else error
        if self.at:
            text = f"{of} = {self.crosses} at {self.at} = {self.value}{error}"
        elif self.value:
            text = f"{of} = {self.value}{error}"
        elif self.low and self.high:
            text = f"{self.low} ≤ {of} ≤ {self.high}"
        else:
            text = f"{of} {'≥' if self.low else '≤'} {self.low or self.high}"
        text += f" for {', '.join(map(str, self.over))}" if self.over else ""
        text += f" by {self.by}" if self.by else ""
        text += f" [{self.source}]" if self.source else ""
        return text + (f" within {self.within}" if self.within else "")

    @property
    def about(self) -> str:
        """The number that it is about: "ℙ[fail]", or "p where ℙ[fail] = 2/3·p"."""
        return f"{self.at} where {self.of} = {self.crosses}" if self.at else str(self.of)

    @property
    def published(self) -> bool:
        """Whether it says what a paper has measured, so that this has an error, too."""
        return self.by == "paper" and self.value is not None

    @property
    def share(self) -> bool:
        """Whether its error is that of a share or of a rate, and not that of a mean."""
        return self.of.sign == "ℙ" or bool(self.at)

    @property
    def theirs(self) -> Share:
        """A published number with its interval of 95 %."""
        value = fraction(self.value) if self.value else Fraction(0)
        if isinstance(self.error, Interval):
            return Share(*map(float, (value, fraction(self.error.low), fraction(self.error.high))))
        error = self.error.of(value) if self.error else 0
        return Share(*map(float, (value, value - error, value + error)))

    @property
    def limits(self) -> tuple[float, float]:
        """Between these numbers the truth is, if the claim is true.

        The error in a paper is that of 95 %. Then the truth is in the one of 99.9 % with nearly the same certainty as the
        words of all other claims have.
        """
        if self.value:
            value = fraction(self.value)
            if isinstance(self.error, Interval):
                from .words import SURE, surely

                far = float(self.within.of(value)) if self.within else 0.0
                low, high = surely(self.theirs, SURE / 2, share=self.share)
                return low - far, high + far
            error = self.error.of(value) if self.error else Fraction(0)
            error *= Fraction(STATISTICS) if self.published else 1
            error += self.within.of(value) if self.within else 0
            return float(value - error), float(value + error)
        return (
            float(fraction(self.low)) if self.low else -float("inf"),
            float(fraction(self.high)) if self.high else float("inf"),
        )

    @property
    def cases(self) -> list[dict[str, Expression]] | None:
        """The parameters for which it is claimed, one by one. None if there may be infinitely many."""
        every: list[list[tuple[str, Expression]]] = []
        for one in self.over:
            if isinstance(one, Values):
                every.append([(one.name, x) for x in one.values])
            elif isinstance(one, Range):
                first, last = fraction(one.first), fraction(one.last)
                if (
                    first.denominator > 1
                    or last.denominator > 1
                    or not first <= last < first + 1000
                ):
                    raise LanguageError(f"{one} are not 1 to 1000 whole numbers", one.place)
                numbers = range(int(first), int(last) + 1)
                every.append([(one.name, Number(x)) for x in numbers])
            else:
                return None
        return [dict(some) for some in itertools.product(*every)]


@dataclass(frozen=True)
class Block(Node):
    """``{ … }``: a circuit in Stim's language, or a program with ``IF`` and ``WHILE``."""

    text: str

    def __str__(self) -> str:
        return f"{{\n{textwrap.indent(self.text, '  ')}\n}}"


@dataclass(frozen=True)
class Written(Node):
    """The text of a test as a tree. Without `noise`, the program has its own. Without `decoder`, ScaLERQEC chooses one."""

    name: str
    parameters: tuple[Typed, ...]
    claims: tuple[Claim, ...]
    program: Block | Expression
    noise: Expression | None = None
    decoder: Expression | None = None
    discard: tuple[Expression, ...] = ()
    kind: str = "test"
    given: tuple[Expression, ...] = ()
    """For which parameters a theorem is: ``p ≤ 1/2``."""

    def __str__(self) -> str:
        head = self.head(end=" ≔")
        short = f"{head} {self.body.strip()}"
        if self.kind == "theorem" and "\n" not in short and len(short) <= WIDTH:
            return short
        return f"{head}\n{self.body}"

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the parameters."""
        return tuple(name for typed in self.parameters for name in typed.names)

    def head(self, notes: Sequence[str] = (), end: str = "") -> str:
        """The name and the claims, and behind each claim a comment."""
        text = " ".join([f"{self.kind} {self.name}", *(f"({typed})" for typed in self.parameters)])
        every = [*map(str, (*self.given, *self.claims))]
        if not every:
            return text + end
        behind = [f"   -- {note}" for note in notes] or [""] * len(every)
        claims = [f"{claim}," for claim in every[:-1]] + [f"{every[-1]}{end}"]
        line = f"{text} ⊨ {' '.join(claims)}{behind[0]}"
        if (len(claims) == 1 or self.kind == "theorem") and len(line) <= WIDTH:
            return line
        widest = max(map(len, claims))
        if widest + max(map(len, behind)) + 2 <= WIDTH:
            lines = [f"  {claim:<{widest}}{note}".rstrip() for claim, note in zip(claims, behind)]
        else:
            wrap = textwrap.TextWrapper(
                WIDTH,
                initial_indent="      -- ",
                subsequent_indent="      --   ",
                break_on_hyphens=False,
            )
            notes = [f"\n{wrap.fill(note)}" for note in notes] or [""] * len(claims)
            lines = [f"  {claim}{note}" for claim, note in zip(claims, notes)]
        return "\n".join([f"{text} ⊨", *lines])

    @property
    def body(self) -> str:
        """The program, the noise, the decoder, and what discards a shot."""
        parts = [str(self.noise or "own noise")]
        if self.decoder:
            parts.append("no decoder" if self.decoder == Name(NONE) else str(self.decoder))
        if self.discard:
            parts.append(f"discard if {' ∨ '.join(map(str, self.discard))}")
        if self.kind == "theorem":
            return textwrap.indent(" ∥ ".join([f"{self.program}", *parts]), "  ")
        rest = "".join(f"  |  {part}" for part in parts)
        apart = "\n" if isinstance(self.program, Block) else ""
        if not apart and len(f"{self.program}{rest}") + 2 > WIDTH:
            apart, rest = "\n", "".join(f"\n  |  {part}" for part in parts)[1:]
        return textwrap.indent(f"{self.program}", "  ") + apart + rest

    def filled(self, numbers: Numbers, claims: Sequence[Claim]) -> Written:
        """The same with numbers for some parameters, and with these claims."""
        left = [
            replace(typed, names=names)
            for typed in self.parameters
            if (names := tuple(name for name in typed.names if name not in numbers))
        ]
        rest = filled(replace(self, parameters=(), claims=()), numbers)
        return replace(rest, parameters=tuple(left), claims=tuple(claims))


def _block(text: str) -> tuple[str, str | None]:
    """The text without what stands in the braces after ``≔``, and this. All other signs keep their places."""
    opened = next((m for m in re.finditer(r"--[^\n]*|(?:≔|:=)\s*\{", text) if m[0][0] != "-"), None)
    if not opened:
        return text, None
    depth, first = 1, opened.end()
    for m in re.compile(r"#[^\n]*|\[[^\]\n]*\]|[{}]").finditer(text, first):
        depth += {"{": 1, "}": -1}.get(m[0], 0)
        if not depth:
            inside = text[first : m.start()]
            hidden = re.sub(r"[^\n]", " ", inside)
            return f"{text[:first]}{hidden}{text[m.start() :]}", block(inside)
    line = text.count("\n", 0, first) + 1
    raise LanguageError(
        "the { of the program has no }", Place(line, first - text.rfind("\n", 0, first) - 1)
    )


def block(text: str) -> str:
    """The text of a circuit as it stands in a `Block`: without empty lines around it and spaces before it."""
    lines = "\n".join(line.rstrip() for line in text.split("\n"))
    return textwrap.dedent(lines).strip("\n").strip(" ")


class Reader(Expressions):
    """Reads tests and claims."""

    signs, points = SIGNS, True

    def __init__(self, text: str) -> None:
        text, self.inside = _block(unicodedata.normalize("NFC", _COLORS.sub("", text)))
        super().__init__(text.replace("∥", "|").replace("||", "| "))
        self.kind_of = "test"

    def theorem(self) -> Written:
        """The whole text of a theorem."""
        if self.now.text == "test":
            raise LanguageError("this is a test: read it with test(...)", self.now.place)
        self.need("theorem", "and a name")
        self.kind_of = "theorem"
        return self._whole()

    def test(self) -> Written:
        """The whole text of a test."""
        if self.now.text == "theorem":
            raise LanguageError("this is a theorem: read it with theorem(...)", self.now.place)
        self.need("test", "and a name")
        return self._whole()

    def _whole(self) -> Written:
        place = self.now.place
        name, parameters = self.head()
        given: list[Expression] = []
        claims: tuple[Claim, ...] = ()
        if self.take("⊨"):
            while self.kind_of == "theorem" and not self._claims(0):
                given.append(self._condition())
                self.need(",", "and what is claimed, such as ℙ[L ≠ x] ≤ 1/1000")
            claims = self.many(self.claim)
        check(claims, parameters)
        self.need("≔", "and the program")
        program: Block | Expression
        if self.inside is None:
            program = self.expression(5)
        else:
            program = Block(self.inside, place=self.now.place)
            self.at += 2
        self.need("|", "and the noise, such as SI1000(1/1000), or own noise")
        noise = None if self.both("own", "noise") else self.expression(5)
        decoder: Expression | None = None
        discard: tuple[Expression, ...] = ()
        while not discard and self.take("|"):
            if self.both("discard", "if"):
                discard = self.many(lambda: self.expression(5), "∨")
            elif decoder:
                raise self.expected("'discard if' and a condition")
            else:
                decoder = Name(NONE) if self.both("no", "decoder") else self.expression(5)
        self.end(f"the {self.kind_of}")
        rest = (program, noise, decoder, discard, self.kind_of, tuple(given))
        return Written(name, parameters, claims, *rest, place=place)

    def _condition(self) -> Expression:
        """``p ≤ 1/2``: for which parameters a theorem is."""
        found = self.some()
        if isinstance(found, (Values, Range)):
            raise LanguageError(f"{found} is no inequality, such as p ≤ 1/2", found.place)
        return found

    def both(self, first: str, second: str) -> bool:
        """Goes on if these two words are there."""
        found = [t.text for t in self.all[self.at : self.at + 2]] == [first, second]
        self.at += 2 * found
        return found

    def head(self) -> tuple[str, tuple[Typed, ...]]:
        """``Memory (d : ℕ) (p : ℝ)``: a name of one or more words, and parameters."""
        words = []
        while self.now.text.isidentifier():
            words.append(self.now.text)
            self.at += 1
        if not words:
            raise self.expected("the name of the test, one or more words")
        return " ".join(words), self.parameters()

    def claim(self) -> Claim:
        """``ℙ[fail] ≤ 1/100 for d = 3 by measure``."""
        place, what = self.now.place, {}
        if self._quantity(self.at):
            of = self.quantity()
            if self.take("="):
                what = self._equal()
            elif self.take("≤"):
                what["high"] = self.expression(5)
            elif self.take("≥"):
                what["low"] = self.expression(5)
            else:
                raise self.expected("≤, ≥ or =")
        else:
            what["low"] = self.expression(5)
            self.need("≤", "and what is claimed, such as ℙ[fail]")
            of = self.quantity()
            self.need("≤", "and the upper limit")
            what["high"] = self.expression(5)
        if self.take("for"):
            what["over"] = self.over()
        if self.kind_of == "theorem":
            if self.now.text in ("by", "for") or self.now.kind == "source":
                why = "'by' belongs to a test, a theorem has a proof"
                if self.now.text == "for":
                    why = "write p ≤ 1/2 before what is claimed, to say for which p a theorem is"
                raise LanguageError(why, self.now.place)
        elif self.now.kind == "source":
            source = self.kind("source", "").partition("[")[2][:-1].strip()
            within = self.error() if self.take("within") else None
            what |= dict(by="paper", source=source, within=within)
        elif self.take("by"):
            if self.now.text == "paper":
                raise LanguageError(
                    "say where the paper has this number, as in 'by paper [2208.05601, Table I]'",
                    place,
                )
            if self.kind("word", "'measure'") != "measure":
                raise LanguageError("only 'by measure' or 'by paper [...]' can stand here", place)
            what["by"] = "measure"
        found = Claim(of, **what, place=place)
        if isinstance(found.error, Interval) and found.by != "paper":
            raise LanguageError("only a published number has an interval: write ± instead", place)
        if found.value and not (found.error or found.within or self.kind_of == "theorem"):
            how = " or, if the paper gives no error, 'within 1 %'" if found.by == "paper" else ""
            raise self.expected(f"'±' and how far from it the truth may be, such as ± 5 %{how}")
        if found.within and not found.value:
            raise LanguageError("'within' belongs to one number, as in ℙ[fail] = 1/100", place)
        return found

    def _equal(self) -> dict[str, Any]:
        """``4·10⁻⁵ ± 5 %``, or ``2/3·p at p = 4·10⁻⁴ ± 5 %``."""
        what: dict[str, Any] = {"value": self.expression(5)}
        if self.kind_of == "theorem":
            return what
        if self.take("at"):
            what = {"crosses": what["value"], "at": self.kind("word", "the name of a parameter")}
            self.need("=", "and its value")
            what["value"] = self.expression(5)
        if self.take("("):
            low = self.expression(5)
            self.need("to", "and the end of the interval")
            what["error"] = Interval(low, self.expression(5), place=low.place)
            self.need(")", "after the interval")
        elif self.take("±"):
            what["error"] = self.error()
        return what

    def error(self) -> Error:
        """``5 %``, or a number."""
        place = self.now.place
        if self.now.kind == "number" and self.all[self.at + 1].text == "%":
            size: Expression = self.part()
            self.at += 1
            return Error(size, True, place=place)
        return Error(self.expression(5), place=place)

    def over(self) -> tuple[Values | Range | Expression, ...]:
        """``d = 3, p ∈ {1/1000, 1/2000}``. After a comma, another claim can begin."""
        found = [self.some()]
        while self.now.text == "," and not self._claims():
            self.at += 1
            found.append(self.some())
        return tuple(found)

    def _claims(self, more: int = 1) -> bool:
        """Whether a claim stands between this comma and the next one. With 0, whether one begins here."""
        first = self.at + more
        ends = (i for i, t in enumerate(self.all) if i >= first and t.text in (",", "≔", ""))
        return any(map(self._quantity, range(first, next(ends))))

    def some(self) -> Values | Range | Expression:
        """``d = 3``, ``p ∈ {1/1000, 1/2000}``, ``d ∈ {3..9}`` or ``3 ≤ d ≤ 9``."""
        place = self.now.place
        if self.now.kind != "word" or self.all[self.at + 1].text not in ("=", "∈"):
            found = self.expression(4)
            if isinstance(found, Binary) and found.sign in ("≤", "≥"):
                return found
            raise LanguageError(f"{found} says nothing about a parameter, as d = 3 does", place)
        name = self.kind("word", "")
        if self.take("="):
            return Values(name, (self.expression(5),), place=place)
        self.at += 1
        self.need("{", "and the values, such as {3, 5, 7}")
        first, *more = self.many(lambda: self.expression(5))
        last = self.expression(5) if not more and self.take("..") else None
        self.need("}", "after the last value")
        if last:
            return Range(name, first, last, place=place)
        return Values(name, (first, *more), place=place)

    def _quantity(self, at: int) -> bool:
        return self.all[at].text in ("ℙ", "P", "𝔼", "E") and self.all[at + 1].text == "["

    def quantity(self) -> Quantity:
        """``ℙ[given up]``, or ``𝔼[attempts]``. The name of a counter is one or more words."""
        place = self.now.place
        if not self._quantity(self.at):
            raise self.expected("ℙ[fail], ℙ[accept], ℙ[given up], ℙ[L ≠ x] or 𝔼[a counter]")
        sign = {"P": "ℙ", "E": "𝔼"}.get(self.now.text, self.now.text)
        self.at += 2
        words = []
        if sign == "ℙ" and self.all[self.at + 1].text == "≠":
            words = [self.kind("word", "the name of a result"), "≠"]
            self.at += 1
            words.append(self.kind("word", "the name of the bit that goes in"))
        while self.now.text.isidentifier() or self.now.kind == "number":
            words.append(self.now.text)
            self.at += 1
        if not words:
            raise self.expected("what it is about")
        self.need("]", f"after {sign}[ and a name")
        found = Quantity(sign, " ".join(words), place=place)
        if sign == "ℙ" and not found.compared and str(found) not in (FAIL, ACCEPT, GIVEN_UP):
            raise LanguageError(
                f"{found} is not known: there are {FAIL}, {ACCEPT}, {GIVEN_UP}, and ℙ[L ≠ x] for a result L and an input x",
                place,
            )
        return found

    def part(self) -> Expression:
        """Also ``4e-05``."""
        if self.now.kind != "float":
            return super().part()
        place = self.now.place
        digits, power = re.split("[eE]", self.kind("float", ""))
        ten = Binary("^", (Number(10, place=place), Number(int(power), place=place)), place=place)
        if digits == "1":
            return ten
        value = Fraction(digits) if "." in digits else int(digits)
        return Binary("·", (Number(value, place=place), ten), place=place)


def check(claims: Sequence[Claim], parameters: Sequence[Typed] = ()) -> None:
    """Looks for mistakes in claims that the grammar does not see.

    Raises:
        LanguageError: If there is one.
    """
    types = {name: typed.type for typed in parameters for name in typed.names}
    for typed in parameters:
        if str(typed.type) not in ("ℕ", "ℝ"):
            raise LanguageError(
                f"a parameter of a test is a number, ℕ or ℝ, not {typed.type}", typed.place
            )
    if len(types) < sum(len(typed.names) for typed in parameters):
        raise LanguageError("two parameters have the same name", parameters[0].place)
    for claim in claims:
        used = [name.text for name in names(claim)] + [claim.at] * bool(claim.at)
        if unknown := next((name for name in used if name not in types), None):
            known = f"there are {listed(types)}" if types else "this test has none"
            raise LanguageError(f"{unknown} is no parameter: {known}", claim.place)
        _arithmetic(claim)
        given = [x.name for x in claim.over if isinstance(x, (Values, Range))]
        if len({*given}) < len(given) or claim.at in given:
            raise LanguageError("a parameter has two values", claim.place)
        cases, missing = claim.cases, [x for x in types if x not in (*given, claim.at)]
        if cases is None or missing:
            if claim.by:
                raise LanguageError(
                    f"'by {claim.by}' needs numbers for {listed(missing)}, such as 'for d = 3, "
                    "p ∈ {1/1000, 1/2000}': only a proof can speak about all of them",
                    claim.place,
                )
            continue
        for case in cases:
            for name, x in case.items():
                if types[name].name == "ℕ" and (fraction(x).denominator > 1 or fraction(x) < 0):
                    raise LanguageError(f"{name} is a whole number, not {x}", claim.place)
            one = resolved(claim, case)  # a mistake in the numbers is found here
            theirs, inside = one.theirs, isinstance(one.error, Interval)
            if inside and not theirs.low <= theirs <= theirs.high:
                raise LanguageError(f"{claim.value} is not in {claim.error}", claim.place)
            least, most = one.limits
            if least > most:
                raise LanguageError(f"no number is between the limits of '{claim}'", claim.place)


def _arithmetic(of: Any) -> None:
    """An error if there is something else than numbers and names in a claim."""
    if isinstance(of, tuple):
        for part in of:
            _arithmetic(part)
    elif isinstance(of, (Apply, Index)) or isinstance(of, Unary) and of.sign != "−":
        raise LanguageError(f"{of} is no number. Write one, such as 1/100 or 4·10⁻⁵", of.place)
    elif isinstance(of, Node):
        _arithmetic(tuple(vars(of).values()))


def resolved(claim: Claim, case: Numbers) -> Claim:
    """The claim for one of its cases."""
    return filled(replace(claim, over=()), case)


def names(of: Any) -> Iterator[Name]:
    """All names in a tree that are not those of functions."""
    if isinstance(of, tuple):
        for part in of:
            yield from names(part)
    elif isinstance(of, Name):
        yield of
    elif isinstance(of, Node):
        if isinstance(of, (Values, Range)):
            yield Name(of.name)
        yield from names(tuple(x for key, x in vars(of).items() if key != "head"))


def number(text: str) -> Expression:
    """The number in a text, such as ``1/1000``."""
    reader = Reader(text)
    found = reader.expression(5)
    reader.end("the number")
    fraction(found)
    return found


def read_claims(text: str) -> tuple[Claim, ...]:
    """The claims in a text, with commas between them. `check` is still to come."""
    reader = Reader(text)
    found = reader.many(reader.claim)
    reader.end("the claim")
    return found


def read_head(text: str) -> tuple[str, tuple[Typed, ...]]:
    """The name and the parameters in ``Memory (d : ℕ) (p : ℝ)``."""
    reader = Reader(text)
    found = reader.head()
    reader.end("the name and the parameters")
    return found
