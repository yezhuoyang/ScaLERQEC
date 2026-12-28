"""The tree of a decoder that is written in the language of :mod:`scalerqec.decoder_language`.

:func:`tree` reads a text. ``str`` gives the text of every part, and this text gives the same part again.
Those who generate programs can also put a tree together::

    from scalerqec import decoder_tree as t

    each = t.Below("d", t.Number(0), t.Field("g", "detectors"))
    t.Count(each, (t.Require(t.Not(t.Item("s", t.Name("d")))),))     # for d < g.detectors { require ¬ s[d] }

What binds first, from the outside to the inside:

==========================  ======================================================================
``∀ v < n, …``, ``∃``       go on as far as they can
``→``                       ``a → b → c`` is ``a → (b → c)``
``∨``
``∧``
``¬``                       before a name, an entry of an array, or parentheses
``< ≤ > ≥ = ≠``             never two of them without ``∧``
``+ − · & | ⊕ << >>``       two different ones need parentheses
``Σ i < n, …``, ``⊕ i …``   in parentheses, or alone on the last side of a comparison
``x²``
==========================  ======================================================================

``→``, the quantifiers, ``Σ``, ``⊕ i < n, …`` and ``old(x)`` are only for formulas about a program, which stand
after ``invariant``. There ``rest`` is what is left of the list of a loop. ``|T|``, ``weight(T)``, ``{a, b}`` and ``∅`` are
only for the condition of ``corrects T | …``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeAlias

from .language.reader import RAISED
from .language.source import LanguageError, Node, Place
from .promises import PROMISES, Heading, Promise

COMPARISONS = ("<", "≤", ">", "≥", "=", "≠", "<±", "≤±", ">±", "≥±")
ARITHMETIC = ("+", "−", "·", "&", "|", "⊕", "<<", ">>", ">>±")
CHAINS = ("+", "·", "&", "|", "⊕")
"""Between equal ones of these there are no parentheses."""
LISTS = {"ends": "edges", "near": "detectors"}
"""The lists of a graph, and how many there are."""
TABLES = {"weight": "edges", "flips": "edges"}
"""What a graph has for each edge."""
SIZES = ("edges", "detectors", "observables")

_LEVEL = {"→": 1, "∨": 2, "∧": 3, "¬": 4}
_LEVEL |= dict.fromkeys(COMPARISONS, 5) | dict.fromkeys(ARITHMETIC, 6)
_ATOM = 9
_FORM = "a loop is 'for i < n', 'for a ≤ i < b' or 'for d ∈ g.ends[e]'"


# ---------------------------------------------------------------- values and formulas


@dataclass(frozen=True)
class Number(Node):
    """A number."""

    value: int

    def __str__(self) -> str:
        return str(self.value) if self.value < 1 << 24 else hex(self.value)


@dataclass(frozen=True)
class Name(Node):
    """A variable, or an array that is given to a definition."""

    text: str

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Item(Node):
    """``a[i]``: an entry of an array."""

    of: str
    at: Value

    def __str__(self) -> str:
        return f"{self.of}[{self.at}]"


@dataclass(frozen=True)
class Field(Node):
    """``g.edges``, or with a number ``g.weight[e]``."""

    graph: str
    what: str
    at: Value | None = None

    def __str__(self) -> str:
        return f"{self.graph}.{self.what}" + ("" if self.at is None else f"[{self.at}]")


@dataclass(frozen=True)
class Power(Node):
    """``x²``, for numbers and sizes of the graph."""

    of: Value
    to: int

    def __str__(self) -> str:
        of = f"({self.of})" if isinstance(self.of, Power) else _text(self.of, _ATOM, False)
        return of + str(self.to).translate(RAISED)


@dataclass(frozen=True)
class Not(Node):
    """``¬ x``: 1 if x is 0, and otherwise 0."""

    of: Value

    def __str__(self) -> str:
        return f"¬ {_text(self.of, _ATOM, False)}"


@dataclass(frozen=True)
class Binary(Node):
    """Two values with a sign between them."""

    sign: str
    left: Value
    right: Value

    def __str__(self) -> str:
        return _text(self, 0, True)


@dataclass(frozen=True)
class Old(Node):
    """``old(x)``: the value at the start of the program."""

    of: Value

    def __str__(self) -> str:
        return f"old({self.of})"


@dataclass(frozen=True)
class Below(Node):
    """``i < n`` or ``a ≤ i < b``: the numbers that i can be."""

    name: str
    first: Value
    end: Value

    def __str__(self) -> str:
        start = "" if self.first == Number(0) else f"{_text(self.first, 6, False)} ≤ "
        return f"{start}{self.name} < {_text(self.end, 6, False)}"


@dataclass(frozen=True)
class Among(Node):
    """``d ∈ g.ends[e]`` or ``e ∈ g.near[d]``. In the invariant of a loop over a list, ``d ∈ rest`` is for what
    is still to come.
    """

    name: str
    of: Field | Name

    def __str__(self) -> str:
        return f"{self.name} ∈ {self.of}"


@dataclass(frozen=True)
class Big(Node):
    """``∀``, ``∃``, ``Σ`` or ``⊕`` over a range."""

    sign: str
    over: Range
    of: Value

    def __str__(self) -> str:
        return f"{self.sign} {self.over}, {_text(self.of, 6 if self.sign in 'Σ⊕' else 0, True)}"


@dataclass(frozen=True)
class Length(Node):
    """``|T|`` or ``|g.ends[e]|``: how many edges are in a set, or numbers in a list."""

    of: Value

    def __str__(self) -> str:
        return f"|{self.of}|"


@dataclass(frozen=True)
class Weight(Node):
    """``weight(T)``: the sum of the weights of the edges in a set."""

    of: Value

    def __str__(self) -> str:
        return f"weight({self.of})"


@dataclass(frozen=True)
class Braces(Node):
    """``{a, b}``, or ``∅``: the numbers of a list, in the condition of ``corrects T | …``."""

    of: tuple[Value, ...] = ()

    def __str__(self) -> str:
        return f"{{{', '.join(map(str, self.of))}}}" if self.of else "∅"


Range: TypeAlias = "Below | Among"
Value: TypeAlias = (
    "Number | Name | Item | Field | Power | Not | Binary | Old | Big | Length | Weight | Braces"
)


def _text(e: Value, level: int, last: bool) -> str:
    """The text of a part that has to bind so strongly, with parentheses if it needs them. If something
    follows it, a big operator needs them, too.
    """
    if isinstance(e, Big):
        return str(e) if last and level <= (4 if e.sign in "∀∃" else 6) else f"({e})"
    if isinstance(e, Not):
        own, text = _LEVEL["¬"], str(e)
    elif isinstance(e, Binary):
        own, inside = _LEVEL[e.sign], last or _LEVEL[e.sign] < level
        again = isinstance(e.left, Binary) and e.left.sign == e.sign in (*CHAINS, "∧", "∨")
        space = "" if e.sign == "·" else " "
        left = _text(e.left, own + (not again), False)
        right = _text(e.right, own + (e.sign != "→"), inside)
        text = f"{left}{space}{e.sign}{space}{right}"
    else:
        return str(e)
    return text if own >= level else f"({text})"


# ---------------------------------------------------------------- statements


@dataclass(frozen=True)
class Call(Node):
    """``f(x, y)``: a definition with what is given to it. It is a statement, or the right side of ``←``."""

    name: str
    given: tuple[Value, ...] = ()

    def __str__(self) -> str:
        return f"{self.name}({', '.join(map(str, self.given))})"


@dataclass(frozen=True)
class Array(Node):
    """``array a[n]``, or ``bits`` with one bit for each entry. A ``ghost`` is only for the proof."""

    kind: str
    name: str
    size: Value
    ghost: bool = False

    def __str__(self) -> str:
        return f"{'ghost ' * self.ghost}{self.kind} {self.name}[{self.size}]"


@dataclass(frozen=True)
class Assign(Node):
    """``place ← value``. With ``ghost`` it is only for the proof, and nothing of it is in the code."""

    to: Name | Item | Field
    value: Value | Call
    ghost: bool = False

    def __str__(self) -> str:
        return f"{'ghost ' * self.ghost}{self.to} ← {self.value}"


@dataclass(frozen=True)
class Require(Node):
    """``require c``: no answer if c is 0."""

    condition: Value

    def __str__(self) -> str:
        return f"require {self.condition}"


@dataclass(frozen=True)
class Choice(Node):
    """``if``."""

    condition: Value
    then: Steps
    other: Steps = ()

    def __str__(self) -> str:
        text = f"if {self.condition} {_braces(self.then)}"
        if not self.other:
            return text
        again = len(self.other) == 1 and isinstance(self.other[0], Choice)
        return f"{text} else {self.other[0] if again else _braces(self.other)}"


@dataclass(frozen=True)
class Repeat(Node):
    """``while c max n``. Each of the ``invariants`` holds before every turn, and at the end."""

    condition: Value
    most: Value
    body: Steps
    invariants: tuple[Value, ...] = ()

    def __str__(self) -> str:
        return _loop(f"while {self.condition} max {self.most}", self)


@dataclass(frozen=True)
class Count(Node):
    """``for``. It needs ``max n`` if the range does not follow from the graph."""

    over: Range
    body: Steps
    most: Value | None = None
    invariants: tuple[Value, ...] = ()

    def __str__(self) -> str:
        return _loop(f"for {self.over}" + ("" if self.most is None else f" max {self.most}"), self)


Step: TypeAlias = "Array | Assign | Require | Choice | Repeat | Count | Call"
Steps: TypeAlias = "tuple[Step, ...]"


def _loop(head: str, loop: Repeat | Count) -> str:
    """A loop with its invariants, in one line if it is short."""
    body, facts = _braces(loop.body), [f"invariant {f}" for f in loop.invariants]
    line = " ".join([head, *facts, body])
    if not facts or ("\n" not in line and len(line) <= 90):
        return line
    return "\n    ".join([head, *facts]) + f" {body}"


def _braces(steps: Steps, answer: Value | None = None) -> str:
    """A block, see :func:`braces`."""
    return braces([str(s) for s in steps] + ([] if answer is None else [f"return {answer}"]))


def braces(texts: list[str]) -> str:
    """A block with these statements. One short statement stands in the same line."""
    if not texts:
        return "{ }"
    if len(texts) == 1 and "\n" not in texts[0] and len(texts[0]) <= 60:
        return f"{{ {texts[0]} }}"
    return "{\n" + "\n".join(f"  {line}" for line in " ;\n".join(texts).split("\n")) + "\n}"


@dataclass(frozen=True)
class Part(Node):
    """``def f(x, y) ≔ { … return z }``. It gets a copy at each place where it is called."""

    name: str
    parameters: tuple[str, ...]
    body: Steps
    answer: Value

    def __str__(self) -> str:
        return f"def {self.name}({', '.join(self.parameters)}) ≔ {_braces(self.body, self.answer)}"


@dataclass(frozen=True)
class Program(Node):
    """A decoder: the definitions, and then the first line with the promises, the statements and the answer."""

    name: str
    graph: str
    syndrome: str
    promises: tuple[Promise, ...]
    parts: tuple[Part, ...]
    body: Steps
    answer: Value
    pairs: bool = False

    @property
    def inputs(self) -> str:
        """What it gets. ``pairs`` is true for ``Graph₂``: there each edge has at most two detectors."""
        return f"({self.graph} : Graph{'₂' * self.pairs}, {self.syndrome} : Syndrome)"

    @property
    def spec(self) -> str:
        """The first line."""
        head = f"decoder {self.name} {self.inputs}"
        promises = ", ".join(map(str, self.promises))
        if not promises:
            return head
        return f"{head} ⊨ {promises}" if len(head + promises) < 95 else f"{head}\n    ⊨ {promises}"

    def __str__(self) -> str:
        program = f"{self.spec} ≔ {_braces((*self.body,), self.answer)}"
        return "\n\n".join([*map(str, self.parts), program])


# ---------------------------------------------------------------- from the text to the tree


class Trees(Heading):
    """Reads a decoder. What the names mean is not looked at."""

    def __init__(self, text: str):
        super().__init__(text)
        self._names: list[str] = []  # of the graph and of the syndrome

    allowed = tuple(p for p in PROMISES if p != "two_passes")
    formula = False
    """Whether a formula is read, which can have more than the values of a program."""
    errors = ""
    """In the condition of ``corrects T | …`` the name ``T``."""

    def program(self) -> Program:
        """The whole text."""
        parts = []
        while self.now.text == "def":
            parts.append(self.part())
        place = self.now.place
        self.need("decoder", "after the definitions")
        name = self.kind("word", "the name of the decoder")
        self.inputs()
        promises = self.read_promises()
        self.need("≔", "before the program")
        body, answer = self.whole()
        self.end("the text")
        graph, syndrome = self._names
        inside = (tuple(parts), body, answer, self.pairs)
        return Program(name, graph, syndrome, promises, *inside, place=place)

    def input(self, kind: str) -> str:
        """``g : Graph``."""
        self.new_name(look=True)
        name = super().input(kind)
        self._names.append(name)
        return name

    def amount(self) -> Value:
        """The number in a promise, which can depend on the graph."""
        return self.sum()

    def condition(self, errors: str) -> Value:
        """What stands after ``corrects T |``."""
        if errors in self._names:
            self.fail(f"{errors!r} has a meaning here already", self.all[self.at - 2])
        self.formula, self.errors = True, errors
        found = self.value()
        self.formula, self.errors = type(self).formula, ""
        return found

    def new_name(self, look: bool = False) -> str:
        """A name that can be chosen."""
        if self.now.text in self.signs.words:
            self.fail(f"{self.now.text!r} is a word of the language and no name")
        return "" if look else self.kind("word", "a name")

    def part(self) -> Part:
        """A definition."""
        place = self.now.place
        self.need("def", "here")
        name = self.new_name()
        self.need("(", "in this place")
        parameters: tuple[str, ...] = ()
        if not self.take(")"):
            parameters = self.many(self.new_name)
            self.need(")", "after the parameters")
        self.need("≔", "before the program")
        body, answer = self.whole()
        return Part(name, parameters, body, answer, place=place)

    # -------- statements

    def whole(self) -> tuple[Steps, Value]:
        """A block that ends with ``return``."""
        self.need("{", "before the statements")
        out: list[Step] = []
        while not self.take("return"):
            out.append(self.step())
            self.need(";", "after the statement")
        answer = self.value()
        self.take(";")
        self.need("}", "after the last statement")
        return tuple(out), answer

    def block(self) -> Steps:
        """Statements in braces."""
        self.need("{", "before the statements")
        return self.nested(self.steps)

    def steps(self) -> Steps:
        """The statements up to the end of the block."""
        out: list[Step] = []
        while not self.take("}"):
            out.append(self.step())
            if self.now.text != "}":
                self.need(";", "after the statement")
        return tuple(out)

    def step(self) -> Step:
        """One statement."""
        start, place = self.now, self.now.place
        ghost = self.take("ghost")
        if kind := self.one_of("array", "bits"):
            name = self.new_name()
            self.need("[", "and a number")
            size = self.value()
            self.need("]", "after the number")
            return Array(kind, name, size, ghost, place=place)
        if ghost:
            return self.assignment(place, ghost)
        if self.take("if"):
            condition, then = self.value(), self.block()
            other: Steps = ()
            if self.take("else"):
                other = (self.nested(self.step),) if self.now.text == "if" else self.block()
            return Choice(condition, then, other, place=place)
        if self.take("while"):
            condition = self.value()
            self.need("max", "and the largest number of turns")
            limit, facts = self.value(), self.invariants()
            return Repeat(condition, limit, self.block(), facts, place=place)
        if self.take("for"):
            over = self.range()
            most = self.value() if self.take("max") else None
            facts = self.invariants()
            return Count(over, self.block(), most, facts, place=place)
        if self.take("require"):
            return Require(self.value(), place=place)
        if self.take("return"):
            self.fail("'return' is the last statement of a decoder or of a definition", start)
        return self.call() if self.is_call() else self.assignment(place)

    def assignment(self, place: Place, ghost: bool = False) -> Assign:
        """``x ← 1``."""
        self.new_name(look=True)
        target = self.named("a statement")
        self.need("←", "and the value")
        return Assign(target, self.call() if self.is_call() else self.value(), ghost, place=place)

    def invariants(self) -> tuple[Value, ...]:
        """What stands between the first line of a loop and its body."""
        out: list[Value] = []
        while self.take("invariant"):
            self.formula = True
            out.append(self.value())
            self.formula = False
        return tuple(out)

    def is_call(self) -> bool:
        """Whether the next thing is ``f(``."""
        return self.now.kind == "word" and self.all[self.at + 1].text == "("

    def call(self) -> Call:
        """``f(x, y)``."""
        place, name = self.now.place, self.kind("word", "a definition")
        self.need("(", "in this place")
        given: tuple[Value, ...] = ()
        if not self.take(")"):
            given = self.many(self.value)
            self.need(")", "after what is given")
        return Call(name, given, place=place)

    def range(self) -> Range:
        """``i < n``, ``a ≤ i < b`` or ``d ∈ g.ends[e]``."""
        place = self.now.place
        if self.now.kind == "word" and self.all[self.at + 1].text == "∈":
            name = self.new_name()
            self.need("∈", "after the name")
            if self.formula and self.take("rest"):
                return Among(name, Name("rest"), place=place)
            start, first = self.now, self.sum()
            if self.take(".."):
                form = str(Below(name, first, self.sum()))
                self.fail(f"write '{form}': the end of a range is not one of its numbers", start)
            if not (isinstance(first, Field) and first.what in LISTS and first.at is not None):
                self.fail(_FORM, start)
            return Among(name, first, place=place)
        self.new_name(look=True)
        first = self.sum()
        if self.take("≤"):
            if self.now.kind != "word":
                self.fail(_FORM)
            name = self.new_name()
            self.need("<", "and the end, which is not one of the numbers")
            return Below(name, first, self.sum(), place=place)
        if not isinstance(first, Name) or not self.take("<"):
            raise LanguageError(_FORM, self.now.place)
        return Below(first.text, Number(0), self.sum(), place=place)

    # -------- values

    def value(self) -> Value:
        """A value, or a formula."""
        return self.nested(self._value)

    def _value(self) -> Value:
        place = self.now.place
        if self.formula and (sign := self.one_of("∀", "∃")):
            return self.big(sign)
        left = self.joined("∨", lambda: self.joined("∧", self.compared))
        if self.formula and self.take("→"):
            return Binary("→", left, self.value(), place=place)
        return left

    def joined(self, sign: str, part: Callable[[], Value]) -> Value:
        """Parts with ``∧`` or ``∨`` between them."""
        place, left = self.now.place, part()
        while self.take(sign):
            if self.formula and (many := self.one_of("∀", "∃")):
                return Binary(sign, left, self.big(many), place=place)
            left = Binary(sign, left, part(), place=place)
        return left

    def compared(self) -> Value:
        """A comparison, or a value with ``¬``."""
        place = self.now.place
        if self.take("¬"):
            inner = self.compared() if self.now.text == "¬" else self.atom()
            if self.now.text in COMPARISONS + ARITHMETIC:
                self.fail("write parentheses to say what ¬ is about")
            return Not(inner, place=place)
        left = self.starts() or self.sum()
        if sign := self.one_of(*COMPARISONS):
            left = Binary(sign, left, self.starts() or self.sum(), place=place)
            if self.now.text in COMPARISONS:
                self.fail("two comparisons need ∧ between them")
        return left

    def sum(self) -> Value:
        """Values with operations between them."""
        place = self.now.place
        left, last = self.nested(self.atom), ""
        while sign := self.one_of(*ARITHMETIC):
            if last and (sign != last or sign not in CHAINS):
                self.fail(
                    "write parentheses to say which operation comes first", self.all[self.at - 1]
                )
            left, last = Binary(sign, left, self.nested(self.atom), place=place), sign
        return left

    def starts(self) -> Value | None:
        """A sum over a range, if there is one here. Nothing can follow it."""
        sign = self.one_of("Σ", "⊕") if self.formula else ""
        if not sign:
            return None
        found = self.big(sign)
        if self.now.text in (*COMPARISONS, *ARITHMETIC, "∧", "∨", "→"):
            self.fail(f"write parentheses around '{found}'")
        return found

    def big(self, sign: str) -> Big:
        """What stands after ``∀``, ``∃``, ``Σ`` or ``⊕``."""
        place, over = self.all[self.at - 1].place, self.range()
        self.need(",", "after the range")
        of = self.value() if sign in "∀∃" else self.starts() or self.sum()
        return Big(sign, over, of, place=place)

    def atom(self) -> Value:
        """A number, a name, an entry, or something in parentheses, perhaps with a power."""
        place, found = self.now.place, self.simple()
        return Power(found, self.constant(), place=place) if self.take("^") else found

    def simple(self) -> Value:
        """The same without a power."""
        place = self.now.place
        if self.take("("):
            inner = self.value()
            self.need(")", "that closes the parenthesis")
            return inner
        if self.now.kind == "number":
            return Number(self.constant(), place=place)
        if self.now.text in ("¬", "∀", "∃", "Σ", "⊕"):
            self.fail(f"write parentheses around {self.now.text} and what belongs to it")
        if self.formula and self.take("old"):
            self.need("(", "and a value")
            inner = self.value()
            self.need(")", "after the value")
            return Old(inner, place=place)
        if self.errors and self.take("|"):
            inner = self.named("a set of edges, or a list")
            self.need("|", "after it")
            return Length(inner, place=place)
        if self.errors and self.take("∅"):
            return Braces(place=place)
        if self.errors and self.take("{"):
            inside = () if self.now.text == "}" else self.many(self.value)
            self.need("}", "after the numbers")
            return Braces(inside, place=place)
        if self.errors and self.is_call() and self.take("weight"):
            self.need("(", "and a set of edges")
            inner = self.named("a set of edges")
            self.need(")", "after the set")
            return Weight(inner, place=place)
        if self.is_call():
            self.fail(f"a call stands alone: x ← {self.now.text}(...)")
        return self.named("a value")

    def named(self, what: str) -> Name | Item | Field:
        """``x``, ``a[i]``, ``g.edges`` or ``g.weight[e]``."""
        place, name = self.now.place, self.kind("word", what)
        if self.take("."):
            field = self.kind("word", "a property of the graph")
            return Field(name, field, self.index() if self.now.text == "[" else None, place=place)
        return (
            Item(name, self.index(), place=place)
            if self.now.text == "["
            else Name(name, place=place)
        )

    def index(self) -> Value:
        """``[i]``."""
        self.need("[", "and a number")
        at = self.value()
        self.need("]", "after the number")
        return at


class _Formulas(Trees):
    formula = True


def tree(text: str) -> Program:
    """Read a decoder. What the names mean is not looked at.

    Raises:
        LanguageError: if there is an error in the text. The message has the line and the column.
    """
    return Trees(text).program()


def formula(text: str) -> Value:
    """Read a formula about a program, such as ``∀ v < g.detectors, s[v] = 0``."""
    read = _Formulas(text)
    found = read.value()
    read.end("the formula")
    return found


# ---------------------------------------------------------------- for Lean


def lean(p: Program) -> str:
    """The tree as a term of the type ``Named.Meant.Decoder``. Every node is the one of the text: ``Meant.lean`` prints the
    text again, and says what it means.
    """

    def word(x: str) -> str:
        return f'"{x}"'

    def row(items: Iterable[str]) -> str:
        return f"[{', '.join(items)}]"

    def yes(x: object) -> str:
        return str(bool(x)).lower()

    def value(e: Value) -> str:
        if isinstance(e, Number):
            return f"(.number {e.value})"
        if isinstance(e, Name):
            return f"(.name {word(e.text)})"
        if isinstance(e, Item):
            return f"(.item {word(e.of)} {value(e.at)})"
        if isinstance(e, Field):
            names = f"{word(e.graph)} {word(e.what)}"
            return f"(.field {names})" if e.at is None else f"(.entry {names} {value(e.at)})"
        if isinstance(e, Power):
            return f"(.power {value(e.of)} {e.to})"
        if isinstance(e, (Not, Old)):
            return f"(.{'no' if isinstance(e, Not) else 'old'} {value(e.of)})"
        if isinstance(e, Binary):
            return f"(.binary {word(e.sign)} {value(e.left)} {value(e.right)})"
        if isinstance(e, Braces):
            return "".join(f"(.with {value(x)} " for x in e.of) + ".nothing" + ")" * len(e.of)
        if isinstance(e, (Length, Weight)):
            return f"(.{'size' if isinstance(e, Length) else 'weight'} {value(e.of)})"
        names = f"{word(e.sign)} {word(e.over.name)}"
        if isinstance(e.over, Among):
            return f"(.among {names} {value(e.over.of)} {value(e.of)})"
        return f"(.big {names} {value(e.over.first)} {value(e.over.end)} {value(e.of)})"

    def maybe(e: Value | None) -> str:
        return "none" if e is None else f"(some {value(e)})"

    def one(s: Step) -> str:
        """A statement, without what follows it."""
        if isinstance(s, Array):
            return f"array {yes(s.ghost)} {word(s.kind)} {word(s.name)} {value(s.size)}"
        if isinstance(s, Assign) and not isinstance(s.value, Call):
            return f"assign {yes(s.ghost)} {value(s.to)} {value(s.value)}"
        if isinstance(s, (Assign, Call)):
            to, call = ("none", s) if isinstance(s, Call) else (maybe(s.to), s.value)
            assert isinstance(call, Call)
            return f"call {to} {word(call.name)} {row(map(value, call.given))}"
        if isinstance(s, Require):
            return f"require {value(s.condition)}"
        if isinstance(s, Choice):
            return f"choice {value(s.condition)} {steps(s.then)} {steps(s.other)}"
        facts = row(map(value, s.invariants))
        if isinstance(s, Repeat):
            return f"repeat {value(s.condition)} {value(s.most)} {facts} {steps(s.body)}"
        name = word(s.over.name)
        if isinstance(s.over, Among):
            return f"each {name} {value(s.over.of)} {facts} {steps(s.body)}"
        ends = f"{value(s.over.first)} {value(s.over.end)}"
        return f"count {name} {ends} {maybe(s.most)} {facts} {steps(s.body)}"

    def steps(p: Steps) -> str:
        return "".join(f"(.{one(s)}\n" for s in p) + ".done" + ")" * len(p)

    def promise(x: Promise) -> str:
        n = x.number
        number = Number(n) if isinstance(n, int) else Name(n) if isinstance(n, str) else n
        errors = f"some {word(x.errors)}" if x.errors else "none"
        return f"⟨{yes(x.assumed)}, {word(x.name)}, {maybe(number)}, {errors}⟩"

    def part(x: Part) -> str:
        return (
            f"⟨{word(x.name)}, {row(map(word, x.parameters))}, {steps(x.body)}, {value(x.answer)}⟩"
        )

    names = f"{word(p.name)}, {word(p.graph)}, {word(p.syndrome)}"
    before = f"{yes(p.pairs)}, {row(map(promise, p.promises))}, {row(map(part, p.parts))}"
    return f"⟨{names}, {before},\n{steps(p.body)},\n{value(p.answer)}⟩"


__all__ = [
    "Among",
    "Array",
    "Assign",
    "Below",
    "Big",
    "Binary",
    "Braces",
    "Call",
    "Choice",
    "Count",
    "Field",
    "Item",
    "Length",
    "Name",
    "Not",
    "Number",
    "Old",
    "Part",
    "Power",
    "Program",
    "Repeat",
    "Require",
    "Weight",
    "formula",
    "lean",
    "tree",
]
