"""The text of a LogicalQ program: tree, parser, printer.

.. code-block:: text

    def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
      b ← |0⟩ ;
      x ← M(X(a)·X(b)) ;
      z ← M(Z(a)) ;
      Z(b)^x ; X(b)^z ;
      return b

    code Repetition (n : ℕ) : ⟦n, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..n − 2}⟩, X̄ ≔ ∏ i ∈ {0..n − 1}, X[i], Z̄ ≔ Z[0]

Every sign can also be typed with a normal keyboard: ``|->`` is ↦, ``:=`` is ≔, and so on (`ASCII`).

A `Def` has parameters, results, flows (the specification) and a body, which is a tuple of steps: `Bind`,
`Do`, `If`, `For`, `Match`, `Return` and `Stop`. Expressions are `Number`, `Name`, `Index`, `Apply`,
`Unary`, `Binary` and `Product`. What an expression is, a number, a bit or a Pauli operator, does not
follow from the text alone; `scalerqec.logicalq._meaning` knows it. ``str`` prints every part, and the
printed text gives the same tree again.

A `CodeDef` has parameters, the numbers n, k and d, and lists of Pauli operators: the checks, and the logical
operators X̄ and Z̄. In a code, ``X[3]`` is X on the qubit 3, and ``XZZXI`` has one letter for each qubit.
"""

from __future__ import annotations

import html
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple, TypeAlias, TypeVar

from ..language.source import LanguageError, Node, Place

ASCII = {
    "|->": "↦",
    ":=": "≔",
    "|=": "⊨",
    "<-": "←",
    "=>": "⇒",
    "(*)": "⊗",
    "*": "·",
    "-": "−",
    "xor": "⊕",
    "and": "∧",
    "or": "∨",
    "not": "¬",
    "in": "∈",
    "prod": "∏",
    "Qubit": "𝒬",
    "Bit": "𝔹",
    "Nat": "ℕ",
    "Xbar": "X̄",
    "Ybar": "Ȳ",
    "Zbar": "Z̄",
    "<=": "≤",
    "!=": "≠",
    "<": "⟨",
    ">": "⟩",
    "|0>": "|0⟩",
    "|1>": "|1⟩",
    "|+>": "|+⟩",
    "|minus>": "|−⟩",
    "|-⟩": "|−⟩",
}
"""The second spelling of every sign. ``|->`` is ↦, so the state |−⟩ is ``|minus>``."""

KETS = ("|0⟩", "|1⟩", "|+⟩", "|−⟩")
BARS = ("X̄", "Ȳ", "Z̄")
TYPES = ("𝒬", "𝔹", "ℕ")
WORDS = ("def", "return", "if", "else", "for", "match", "abort", "skip", "code", "with")
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
DEEPEST = 100  # parentheses or blocks inside of each other

T = TypeVar("T")


_COLORS = re.compile(
    r"^ *(?P<state>\{ .*\})$|(?P<bad>✗.*)|(?P<good>[✓○].*)|(?P<note>^ *─+$|(?<=\S)    +\S.*$)",
    re.MULTILINE,
)
_STYLES = {
    "state": "color:#2f7ed8",
    "bad": "color:#d64545",
    "good": "color:#2e9e5b",
    "note": "opacity:.65",
}


class Shown:
    """Something with a text. A notebook shows the same text, with colors."""

    def _repr_html_(self) -> str:
        def colored(found: re.Match[str]) -> str:
            return f'<span style="{_STYLES[str(found.lastgroup)]}">{found[0]}</span>'

        text = _COLORS.sub(colored, html.escape(str(self), quote=False))
        return f'<pre style="line-height:1.4">{text}</pre>'


class Text(Shown, str):
    """A text that is shown as it is."""

    __repr__ = str.__str__


# The tree


@dataclass(frozen=True)
class Number(Node):
    value: int

    def __str__(self) -> str:
        return str(self.value) if self.value >= 0 else f"(−{-self.value})"


@dataclass(frozen=True)
class Name(Node):
    text: str

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Index(Node):
    """``q[i]``, which can also be written ``q₀``. `of` can be ``X̄``."""

    of: Name
    at: Expression

    def __str__(self) -> str:
        return f"{self.of}[{self.at}]"


@dataclass(frozen=True)
class Apply(Node):
    """``H(a)``, ``XX(a, b)``, ``X̄[1](a)``, ``M(...)``: a gate, a Pauli operator, or another program."""

    head: Name | Index
    arguments: tuple[Expression, ...]

    def __str__(self) -> str:
        return f"{self.head}({', '.join(map(str, self.arguments))})"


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
        level, space = LEVEL[self.sign], "" if self.sign in "·^" else " "
        first = self.parts[0]
        inner = first.sign if isinstance(first, Binary) else ""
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


Expression: TypeAlias = Number | Name | Index | Apply | Unary | Binary | Product
LEVEL = {
    "∨": 2,
    "∧": 2,
    "⊕": 2,
    "=": 4,
    "≠": 4,
    "≤": 4,
    "+": 5,
    "−": 5,
    "·": 6,
    "/": 6,
    "%": 6,
    "^": 8,
}
APART = (2, 4)
"""Different signs of these levels do not stand next to each other without parentheses."""


def _in(part: Expression, level: int) -> str:
    """A part of an expression, in parentheses if it would be read in another way without them."""
    own = {Product: 1, Unary: 7}.get(type(part), 9)
    if isinstance(part, Binary):
        own = LEVEL[part.sign]
    return f"({part})" if own < level else str(part)


@dataclass(frozen=True)
class Bind(Node):
    """``b ← |0⟩``, ``m ← M(P)``, ``x, y ← Other(a)``."""

    names: tuple[Name | Index, ...]
    value: Expression | str  # a state is one of KETS

    def __str__(self) -> str:
        return f"{', '.join(map(str, self.names))} ← {self.value}"


@dataclass(frozen=True)
class Do(Node):
    """``H(a)``, ``X(b)^z``, or another program that gives nothing back."""

    what: Expression

    def __str__(self) -> str:
        return str(self.what)


@dataclass(frozen=True)
class If(Node):
    condition: Expression
    yes: tuple[Step, ...]
    no: tuple[Step, ...] = ()

    def __str__(self) -> str:
        text = f"if {self.condition} {_block(self.yes)}"
        return text + (f" else {_block(self.no)}" if self.no else "")


@dataclass(frozen=True)
class For(Node):
    """The same steps for every number in a range."""

    over: Range
    body: tuple[Step, ...]

    def __str__(self) -> str:
        return f"for {self.over} {_block(self.body)}"


@dataclass(frozen=True)
class Match(Node):
    """``match n { 0 ⇒ ... | n+1 ⇒ ... }``: recursion over a number."""

    of: str
    zero: tuple[Step, ...]
    more: tuple[Step, ...]

    def __str__(self) -> str:
        cases = f"0 ⇒ {_steps(self.zero)}\n| {self.of} + 1 ⇒\n{_indented(_steps(self.more))}"
        return f"match {self.of} {{\n{_indented(cases)}\n}}"


@dataclass(frozen=True)
class Return(Node):
    names: tuple[Name, ...]

    def __str__(self) -> str:
        return f"return {', '.join(map(str, self.names))}"


@dataclass(frozen=True)
class Stop(Node):
    """``abort`` discards the shot, ``skip`` does nothing."""

    word: str

    def __str__(self) -> str:
        return self.word


Step: TypeAlias = Bind | Do | If | For | Match | Return | Stop


def many(n: int, what: str) -> str:
    """``1 qubit``, ``2 qubits``."""
    return f"{n} {what}{'s' * (n != 1)}"


def things(n: int) -> str:
    return many(n, "thing")


def _steps(steps: Iterable[Step]) -> str:
    return " ;\n".join(map(str, steps))


def _indented(text: str) -> str:
    return "\n".join("  " + line for line in text.split("\n"))


def _block(steps: tuple[Step, ...]) -> str:
    text = _steps(steps)
    if not steps:
        return "{ }"
    return f"{{ {text} }}" if len(steps) == 1 and "\n" not in text else f"{{\n{_indented(text)}\n}}"


@dataclass(frozen=True)
class Type(Node):
    """``𝒬``, ``𝔹``, ``ℕ`` or a code, such as ``Surface(3)``; `size` is n in ``𝒬^n``."""

    name: str
    size: Expression | None = None
    arguments: tuple[Expression, ...] = ()

    def __str__(self) -> str:
        given = f"({', '.join(map(str, self.arguments))})" if self.arguments else ""
        return self.name + given + (f"^{_in(self.size, 9)}" if self.size else "")


@dataclass(frozen=True)
class Typed(Node):
    """``a b : 𝒬``. A result without a name has the name that stands after ``return``."""

    names: tuple[str, ...]
    type: Type

    def __str__(self) -> str:
        return f"{' '.join(self.names)} : {self.type}" if self.names else str(self.type)


@dataclass(frozen=True)
class Flow(Node):
    """``P ↦ Q``: to measure Q afterwards is the same as to measure P before."""

    before: Expression
    after: Expression

    def __str__(self) -> str:
        return f"{self.before} ↦ {self.after}"


@dataclass(frozen=True)
class Def(Node):
    name: str
    parameters: tuple[Typed, ...]
    results: tuple[Typed, ...]
    flows: tuple[Flow, ...]
    body: tuple[Step, ...]

    @property
    def signature(self) -> str:
        results = ", ".join(map(str, self.results))
        if len(self.results) != 1 or self.results[0].names:
            results = f"({results})"
        return f"{_headed(self)} : {results}"

    @property
    def outputs(self) -> tuple[Typed, ...]:
        """The types of the results, one by one. The names are those of the type or of ``return``."""
        last = self.body[-1] if self.body else None
        given = [n.text for n in last.names] if isinstance(last, Return) else None
        have = [(name, t.type) for t in self.results for name in t.names or ("",)]
        if given is None:
            given = [name for name, _ in have]
            if "" in given:
                raise LanguageError("the program has to say what it returns", self.place)
        if len(given) != len(have):
            raise LanguageError(
                f"{self.name} returns {things(len(given))}, and its type has {len(have)}",
                last.place if last else self.place,
            )
        names = [own or name for (own, _), name in zip(have, given)]
        if len(set(names)) != len(names):
            raise LanguageError("two results have the same name", self.place)
        return tuple(Typed((name,), t) for name, (_, t) in zip(names, have))

    def named(self) -> Def:
        """The same program. In its signature, every result has its name."""
        groups: list[Typed] = []
        for t in self.outputs:
            if groups and groups[-1].type == t.type:
                groups[-1] = Typed(groups[-1].names + t.names, t.type)
            else:
                groups.append(t)
        return replace(self, results=tuple(groups))

    @property
    def steps(self) -> tuple[Step, ...]:
        """The body without ``return``."""
        body = self.body
        return body[:-1] if body and isinstance(body[-1], Return) else body

    @property
    def specification(self) -> str:
        space = " " * (len(self.name) + 1)
        return self.signature + "".join(
            f"\n{space}{',' if i else '⊨'} {flow}" for i, flow in enumerate(self.flows)
        )

    def __str__(self) -> str:
        return f"def {self.specification} ≔\n{_indented(_steps(self.body))}"


def _headed(of: Def | CodeDef) -> str:
    """The name with the parameters."""
    inside = ", ".join(map(str, of.parameters))
    return f"{of.name} ({inside})" if inside else of.name


@dataclass(frozen=True)
class Each(Node):
    """``P | i ∈ {0..n − 1}``: an operator for every value of i. There can be several variables, or none."""

    of: Expression
    over: tuple[Range, ...] = ()

    def __str__(self) -> str:
        return f"{self.of} | {', '.join(map(str, self.over))}" if self.over else str(self.of)


@dataclass(frozen=True)
class CodeDef(Node):
    """A stabilizer code. If X̄ and Z̄ are not given, they are chosen later."""

    name: str
    parameters: tuple[Typed, ...]
    size: tuple[Expression, ...]  # n, k, and perhaps d
    checks: tuple[Each, ...]
    x: tuple[Each, ...] | None = None
    z: tuple[Each, ...] | None = None

    @property
    def specification(self) -> str:
        return f"{_headed(self)} : ⟦{', '.join(map(str, self.size))}⟧"

    @property
    def body(self) -> str:
        between = ",\n " if any(e.over for e in self.checks) else ", "
        parts = [f"⟨{between.join(map(str, self.checks))}⟩"]
        for bar, given in zip(("X̄", "Z̄"), (self.x, self.z)):
            if given is not None:
                one = len(given) == 1 and not given[0].over
                parts.append(
                    f"{bar} ≔ {given[0] if one else '⟨' + ', '.join(map(str, given)) + '⟩'}"
                )
        return ",\n".join(parts)

    def __str__(self) -> str:
        return f"code {self.specification} ≔\n{_indented(self.body)}"


# The parser

_TOKEN = re.compile(
    r"(?P<space>\s+|--[^\n]*)"
    r"|(?P<ket>\|(?:[01+−-]⟩|[01+]>|minus>))"
    r"|(?P<bar>[XZ]\u0304|Ȳ)"
    r"|(?P<sign>\|->|:=|\|=|<-|<=|=>|!=|\(\*\)|\.\.|[↦≔⊨←⇒⊗⊕∧∨¬∈∏𝒬𝔹ℕ⟦⟧⟨⟩<>(){}\[\],;:|^·*/%+−=≠≤-])"
    r"|(?P<number>[0-9]+)"
    r"|(?P<subscript>[₀-₉]+)"
    r"|(?P<superscript>[⁰¹²³⁴-⁹]+)"
    r"|(?P<word>[^\W\d₀-₉⁰¹²³⁴-⁹](?:(?![₀-₉⁰¹²³⁴-⁹])\w)*'*)"
)


class Token(NamedTuple):
    kind: str
    text: str
    place: Place


def tokens(text: str) -> list[Token]:
    text = unicodedata.normalize("NFC", text)
    starts, found = [0, *(m.end() for m in re.finditer("\n", text))], []

    def place(at: int) -> Place:
        line = bisect_right(starts, at)
        return Place(line, at - starts[line - 1] + 1)

    at = end = 0
    while at < len(text):
        start = at
        m = _TOKEN.match(text, at)
        if not m:
            raise LanguageError(f"'{text[at]}' is not a sign of LogicalQ", place(at))
        at, kind = m.end(), str(m.lastgroup)
        word = ASCII.get(m[0], m[0])
        if kind == "word" and word != m[0]:
            kind = "bar" if word in BARS else "sign"
        if kind == "word" and word in WORDS:
            kind = "sign"
        if kind == "sign" and word in TYPES:
            kind = "type"
        if kind == "superscript":
            found.append(Token("sign", "^", place(start)))
            kind, word = "number", word.translate(SUPERSCRIPTS)
        if kind != "space":
            found.append(Token(kind, word, place(start)))
            end = at
    return [*found, Token("end", "", place(end))]


def parse(text: str) -> tuple[Def | CodeDef, ...]:
    """Reads the programs and the codes in a text.

    Raises:
        LanguageError: With the line, the column, and what should stand there.
    """
    reader = _Reader(text)
    found: list[Def | CodeDef] = []
    while reader.now.kind != "end":
        place = reader.now.place
        found.append(reader.code(place) if reader.take("code") else reader.definition())
    if not found:
        raise LanguageError(
            "there is nothing: a program begins with def, a code with code", Place(1, 1)
        )
    return tuple(found)


def operator(text: str) -> Expression:
    """Reads one operator, such as ``X[0]·X[3]``."""
    reader = _Reader(text)
    found = reader.expression()
    if reader.now.kind != "end":
        raise reader.expected("the end of the operator")
    return found


def numbers(text: str) -> tuple[Expression, ...]:
    """Reads ``⟦n, k, d⟧``."""
    reader = _Reader(text)
    found = reader.numbers()
    if reader.now.kind != "end":
        raise reader.expected("the end of ⟦n, k, d⟧")
    return found


class _Reader:
    """Reads the parts of a program, each by its own method."""

    def __init__(self, text: str) -> None:
        self.all, self.at, self.depth = tokens(text), 0, 0

    @property
    def now(self) -> Token:
        return self.all[self.at]

    def expected(self, what: str) -> LanguageError:
        seen = f"'{self.now.text}'" if self.now.text else "the end of the text"
        return LanguageError(f"expected {what}, but there is {seen}", self.now.place)

    def take(self, sign: str) -> bool:
        if self.now.kind != "end" and self.now.text == sign:
            self.at += 1
            return True
        return False

    def need(self, sign: str, why: str) -> None:
        if not self.take(sign):
            raise self.expected(f"'{sign}' {why}")

    def kind(self, kind: str, what: str) -> str:
        if self.now.kind != kind:
            raise self.expected(what)
        self.at += 1
        return self.all[self.at - 1].text

    def many(self, one: Callable[[], T], sign: str = ",") -> tuple[T, ...]:
        found = [one()]
        while self.take(sign):
            found.append(one())
        return tuple(found)

    def nested(self, inside: Callable[[], T]) -> T:
        self.depth += 1
        if self.depth > DEEPEST:
            raise LanguageError(
                f"more than {DEEPEST} blocks or parentheses are inside of each other",
                self.now.place,
            )
        found = inside()
        self.depth -= 1
        return found

    # Definitions

    def definition(self) -> Def:
        place = self.now.place
        self.need("def", "that begins a program")
        name = self.kind("word", "the name of the program")
        parameters: list[Typed] = []
        while self.take("("):
            parameters += self.many(self.typed)
            self.need(")", "after the parameters")
        self.need(":", "and the type of the result")
        if self.take("("):
            results: tuple[Typed, ...] = () if self.now.text == ")" else self.many(self.typed)
            self.need(")", "after the results")
        else:
            results = tuple(Typed((), t, place=t.place) for t in self.many(self.type, "⊗"))
        flows = self.many(self.flow) if self.take("⊨") else ()
        self.need("≔", "and the steps of the program")
        body = self.steps()
        if self.now.text not in ("def", "code", ""):
            raise self.expected("';' and the next step")
        return Def(name, tuple(parameters), results, flows, body, place=place)

    def code(self, place: Place) -> CodeDef:
        name = self.kind("word", "the name of the code")
        parameters: list[Typed] = []
        while self.take("("):
            parameters += self.many(self.typed)
            self.need(")", "after the parameters")
        self.need(":", "and ⟦n, k, d⟧")
        size = self.numbers()
        self.need("≔", "and the checks")
        checks = self.family()
        given: dict[str, tuple[Each, ...]] = {}
        while self.take(","):
            bar = self.kind("bar", "X̄ or Z̄")
            if bar == "Ȳ" or bar in given:
                raise LanguageError("X̄ and Z̄ are given, each one once", self.all[self.at - 1].place)
            self.need("≔", "and the logical operators")
            given[bar] = self.family()
        if len(given) == 1:
            raise self.expected(f"',' and {'Z̄' if 'X̄' in given else 'X̄'}, too")
        if self.now.text not in ("def", "code", ""):
            raise self.expected("the end of the code")
        return CodeDef(
            name, tuple(parameters), size, checks, given.get("X̄"), given.get("Z̄"), place=place
        )

    def numbers(self) -> tuple[Expression, ...]:
        """``⟦n, k, d⟧`` or ``⟦n, k⟧``."""
        if not self.take("⟦") and not (self.take("[") and self.take("[")):
            raise self.expected("⟦n, k, d⟧")
        found = self.many(self.expression)
        if not self.take("⟧") and not (self.take("]") and self.take("]")):
            raise self.expected("'⟧' after the numbers")
        if len(found) not in (2, 3):
            raise LanguageError(
                "a code has two or three numbers: ⟦n, k⟧ or ⟦n, k, d⟧", self.now.place
            )
        return found

    def family(self) -> tuple[Each, ...]:
        """One operator, or ``⟨ ... ⟩``."""
        if not self.take("⟨"):
            place = self.now.place
            return (Each(self.expression(), place=place),)
        found = () if self.now.text == "⟩" else self.many(self.each)
        self.need("⟩", "after the operators")
        return found

    def each(self) -> Each:
        place, of = self.now.place, self.expression()
        if not self.take("|"):
            return Each(of, place=place)
        over = [self.range()]
        while self.now.text == "," and self.all[self.at + 2].text == "∈":
            self.at += 1
            over.append(self.range())
        return Each(of, tuple(over), place=place)

    def typed(self) -> Typed:
        place, names = self.now.place, [self.kind("word", "a name")]
        while self.now.kind == "word":
            names.append(self.kind("word", "a name"))
        self.need(":", "and a type")
        return Typed(tuple(names), self.type(), place=place)

    def type(self) -> Type:
        place = self.now.place
        kind = "type" if self.now.kind == "type" else "word"
        name = self.kind(kind, "a type: 𝒬, 𝔹, ℕ or the name of a code")
        arguments: tuple[Expression, ...] = ()
        if self.take("("):
            arguments = self.many(self.expression)
            self.need(")", "after the numbers of the code")
        size = self.expression(9) if self.take("^") else None
        return Type(name, size, arguments, place=place)

    def flow(self) -> Flow:
        place, before = self.now.place, self.expression()
        self.need("↦", "and what it becomes")
        return Flow(before, self.expression(), place=place)

    # Steps

    def steps(self) -> tuple[Step, ...]:
        found: list[Step] = []
        while self.now.text not in ("}", "|", "def", "code", ""):
            if found and isinstance(found[-1], Return):
                raise LanguageError("nothing can stand after return", self.now.place)
            found.append(self.step())
            if not self.take(";"):
                break
        return tuple(found)

    def block(self) -> tuple[Step, ...]:
        self.need("{", "that begins the block")
        found = self.nested(self.steps)
        self.need("}", "or ';' after this step")
        return found

    def step(self) -> Step:
        place = self.now.place
        if self.take("return"):
            return Return(self.many(self.name), place=place)
        if self.now.text in ("abort", "skip"):
            self.at += 1
            return Stop(self.all[self.at - 1].text, place=place)
        if self.take("if"):
            condition, yes = self.expression(), self.block()
            if not self.take("else"):
                return If(condition, yes, place=place)
            inner = self.now.text == "if"
            return If(condition, yes, (self.step(),) if inner else self.block(), place=place)
        if self.take("for"):
            return For(self.range(), self.block(), place=place)
        if self.take("match"):
            return self.match(place)
        start, first = self.at, self.expression()
        if self.now.text not in ("←", ","):
            return Do(first, place=place)
        self.at = start
        targets = self.many(self.target)
        self.need("←", "after the names")
        if self.now.kind == "ket":
            return Bind(targets, self.kind("ket", ""), place=place)
        return Bind(targets, self.expression(), place=place)

    def target(self) -> Name | Index:
        place, kind, found = self.now.place, self.now.kind, self.part()
        if kind != "word" or not isinstance(found, (Name, Index)):
            raise LanguageError("before ← stand names, such as m or s[0]", place)
        return found

    def name(self) -> Name:
        place = self.now.place
        return Name(self.kind("word", "the name of a result"), place=place)

    def range(self) -> Range:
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

    def match(self, place: Place) -> Match:
        name = self.kind("word", "the name of a number")
        self.need("{", "that begins the cases")
        self.take("|")
        self.need("0", "for the first case")
        self.need("⇒", "after the case")
        zero = self.nested(self.steps)
        self.need("|", f"and the case {name} + 1")
        for sign in (name, "+", "1", "⇒"):
            self.need(sign, f"because the second case is {name} + 1")
        more = self.nested(self.steps)
        self.need("}", "or ';' after this step")
        return Match(name, zero, more, place=place)

    # Expressions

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
            and self.all[self.at - 1].kind == "number"
        ):
            left = Binary("·", (left, self.expression(8)), place=place)  # 2m is 2·m
        while (sign := self.now.text) in LEVEL and LEVEL[sign] >= level:
            there, own = self.now.place, LEVEL[sign]
            self.at += 1
            right = self.expression(own + 1)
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

    def part(self) -> Expression:
        place = self.now.place
        if self.take("("):
            inside = self.expression()
            self.need(")", "that closes the parenthesis")
            return inside
        if self.now.kind == "number":
            digits = self.kind("number", "")
            if len(digits) > 18:
                raise LanguageError("this number is too large", place)
            return Number(int(digits), place=place)
        if self.now.kind not in ("word", "bar"):
            raise self.expected("a name, a number, a gate or a Pauli operator")
        self.at += 1
        name = Name(self.all[self.at - 1].text, place=place)
        found: Name | Index = name
        if self.now.kind == "subscript":
            digits = self.kind("subscript", "").translate(SUBSCRIPTS)
            found = Index(name, Number(int(digits), place=place), place=place)
        elif self.take("["):
            found = Index(name, self.expression(), place=place)
            self.need("]", "after the index")
        if self.take("("):
            arguments = self.many(self.expression)
            self.need(")", "after the arguments")
            return Apply(found, arguments, place=place)
        return found
