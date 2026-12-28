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
after ``invariant``. There ``rest`` is what is left of the list of a loop, and the number of turns that are left
of a ``while``. ``|T|``, ``|∂T|``, ``weight(T)``, ``{a, b}`` and ``∅`` are only for the condition ``φ`` in
``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, fields, replace
from functools import reduce
from typing import Any, TypeAlias

from .language.reader import RAISED
from .language.source import LanguageError, Node, Place
from .promises import PROMISES, Heading, Promise, specified

COMPARISONS = ("<", "≤", ">", "≥", "=", "≠", "<±", "≤±", ">±", "≥±")
ARITHMETIC = ("+", "−", "·", "×", "&", "|", "⊕", "<<", ">>", ">>±")
CHAINS = ("+", "·", "&", "|", "⊕")
"""Between equal ones of these there are no parentheses."""
LISTS = {"ends": "edges", "near": "detectors"}
"""The lists of a graph, and how many there are."""
TABLES = {"weight": "edges", "chance": "edges", "flips": "edges"}
"""What a graph has for each edge."""
SIZES = ("edges", "detectors", "observables")

_LEVEL = {"→": 1, "∨": 2, "∧": 3, "¬": 4}
_LEVEL |= dict.fromkeys(COMPARISONS, 5) | dict.fromkeys(ARITHMETIC, 6) | {"^": 7}
_ATOM = 9
_ABOUT = "what stands after 'where' is about the graph, and not about a set of edges"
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
    """``a[i]``: an entry of an array. ``a[r, i]`` is the entry ``i`` of a ``row`` of an ``array a[n × m]``: the rows
    stand one after the other, so that it is the entry ``r·m + i``.
    """

    of: str
    at: Value
    row: Value | None = None

    def __str__(self) -> str:
        return f"{self.of}[{'' if self.row is None else f'{self.row}, '}{self.at}]"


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
    """``|T|``, ``|∂T|`` or ``|g.ends[e]|``: how many edges or detectors are in a set, or numbers in a list."""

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
class Flipped(Node):
    """``∂T``: the detectors that fire if just the edges in a set have happened."""

    of: Value

    def __str__(self) -> str:
        return f"∂{self.of}"


@dataclass(frozen=True)
class Braces(Node):
    """``{a, b}``, or ``∅``: the numbers of a list, in the condition of a promise."""

    of: tuple[Value, ...] = ()

    def __str__(self) -> str:
        return f"{{{', '.join(map(str, self.of))}}}" if self.of else "∅"


Range: TypeAlias = "Below | Among"
Value: TypeAlias = (
    "Number | Name | Item | Field | Power | Not | Binary | Old | Big | Length | Weight | "
    "Flipped | Braces"
)


def _text(e: Value, level: int, last: bool) -> str:
    """The text of a part that has to bind so strongly, with parentheses if it needs them. If something
    follows it, a big operator needs them, too.
    """
    if isinstance(e, Big):
        return str(e) if last and level <= (4 if e.sign in "∀∃" else 6) else f"({e})"
    if isinstance(e, Not):
        own, text = _LEVEL["¬"], str(e)
    elif isinstance(e, Binary) and e.sign == "min":
        return f"min({e.left}, {e.right})"
    elif isinstance(e, Binary):
        own, inside = _LEVEL[e.sign], last or _LEVEL[e.sign] < level
        again = isinstance(e.left, Binary) and e.left.sign == e.sign in (*CHAINS, "∧", "∨")
        space = "" if e.sign in "·^" else " "
        left = _text(e.left, own + (not again), False)
        right = _text(e.right, own + (e.sign != "→"), inside)
        text = f"{left}{space}{e.sign}{space}{right}"
    else:
        return str(e)
    return text if own >= level else f"({text})"


def parts(e: Value) -> Iterator[Value]:
    """The parts with ``∧`` between them."""
    if isinstance(e, Binary) and e.sign == "∧":
        yield from parts(e.left)
        yield from parts(e.right)
    else:
        yield e


def texts(all_of: Iterable[Value]) -> list[str]:
    """The texts of parts that ``∧`` joins. Only the last one can be a big operator without parentheses."""
    each = [*all_of]
    return [_text(e, _LEVEL["∧"] + 1, k == len(each)) for k, e in enumerate(each, 1)]


def put(e: Value, name: str, value: Value) -> Value:
    """A formula with a value in the place of a name. Sums of numbers are computed: ``d + 1 + 1`` is ``d + 2``, and a sum
    over no number is 0.

    Raises:
        ValueError: if a name in the value has another meaning in the formula.
    """
    if isinstance(e, Name):
        return value if e.text == name else e
    if isinstance(e, Big) and e.over.name in {name, *_names(value)}:
        raise ValueError(f"{e.over.name} has another meaning in {e}")
    e = _each(e, lambda x: put(x, name, value))
    if isinstance(e, Binary) and e.sign == "+" and isinstance(e.right, Number):
        if isinstance(e.left, Number):
            return Number(e.left.value + e.right.value)
        if isinstance(e.left, Binary) and e.left.sign == "+" and isinstance(e.left.right, Number):
            return Binary("+", e.left.left, Number(e.left.right.value + e.right.value))
    if isinstance(e, Big) and e.sign in "Σ⊕" and isinstance(e.over, Below):
        first, end = e.over.first, e.over.end
        if isinstance(first, Number) and isinstance(end, Number) and first.value >= end.value:
            return Number(0)
    return e


def _each(e: Any, change: Callable[[Any], Any]) -> Any:
    """The same node with changed parts."""
    new = {}
    for f in fields(e):
        old = None if f.name == "place" else getattr(e, f.name)
        if isinstance(old, Node):
            new[f.name] = _each(old, change) if isinstance(old, (Below, Among)) else change(old)
        elif isinstance(old, tuple):
            new[f.name] = tuple(map(change, old))
    return replace(e, **new)


def _names(e: Any) -> set[str]:
    """All names in a value."""
    inside = [getattr(e, f.name) for f in fields(e) if f.name != "place"]
    more = [x for y in inside for x in (y if isinstance(y, tuple) else [y]) if isinstance(x, Node)]
    own = {x for k in ("text", "name", "of") if isinstance(x := getattr(e, k, None), str)}
    return own.union(*map(_names, more))


def runs(e: Any) -> Any:
    """The same program without what only its proof reads: ghosts and invariants."""
    if isinstance(e, tuple):
        return tuple(runs(x) for x in e if not getattr(x, "ghost", False))
    if isinstance(e, dict):
        return {k: runs(x) for k, x in e.items()}
    if not isinstance(e, Node):
        return e
    new: dict[str, Any] = {f.name: runs(getattr(e, f.name)) for f in fields(e) if f.name != "place"}
    if "invariants" in new:
        new["invariants"] = ()
    return replace(e, **new)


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

    @property
    def head(self) -> str:
        """The loop without its body."""
        return f"while {self.condition} max {self.most}"

    def __str__(self) -> str:
        return _loop(self)


@dataclass(frozen=True)
class Count(Node):
    """``for``. It needs ``max n`` if the range does not follow from the graph."""

    over: Range
    body: Steps
    most: Value | None = None
    invariants: tuple[Value, ...] = ()

    @property
    def head(self) -> str:
        """The loop without its body."""
        return f"for {self.over}" + ("" if self.most is None else f" max {self.most}")

    def __str__(self) -> str:
        return _loop(self)


Step: TypeAlias = "Array | Assign | Require | Choice | Repeat | Count | Call"
Steps: TypeAlias = "tuple[Step, ...]"


def _loop(loop: Repeat | Count) -> str:
    """A loop with its invariants, in one line if it is short."""
    head, body, facts = loop.head, _braces(loop.body), [f"invariant {f}" for f in loop.invariants]
    line = " ".join([head, *facts, body])
    if not facts or ("\n" not in line and len(line) <= 90):
        return line
    return "\n    ".join([head, *facts]) + f" {body}"


def changed(steps: Steps) -> set[str]:
    """The variables that get a value in these statements."""
    out: set[str] = set()
    for s in steps:
        if isinstance(s, Assign) and isinstance(s.to, Name):
            out.add(s.to.text)
        elif isinstance(s, Choice):
            out |= changed(s.then) | changed(s.other)
        elif isinstance(s, (Repeat, Count)):
            out |= changed(s.body)
    return out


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


_ASSIGNED = re.compile(r"( *)((?:ghost )?\w[\w.]*(?:\[.*\])? ← (?!\w+\()[^{}]*)")


def together(text: str) -> str:
    """The text with short assignments in one line, as people write them: ``x ← 0 ; w ← 0 ;``."""
    out: list[str] = []
    for line in text.split("\n"):
        now = _ASSIGNED.fullmatch(line)
        before = _ASSIGNED.fullmatch(out[-1]) if out and out[-1].endswith(" ;") else None
        if now and before and now[1] == before[1] and len(before[2]) + len(now[2]) <= 60:
            out[-1] += f" {now[2]}"
        else:
            out.append(line)
    return "\n".join(out)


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
        return specified(head, map(str, self.promises))

    def __str__(self) -> str:
        return self.under(self.spec)

    def under(self, spec: str) -> str:
        """The whole text with this first line."""
        return "\n\n".join([*map(str, self.parts), f"{spec} ≔ {_braces(self.body, self.answer)}"])


# ---------------------------------------------------------------- from the text to the tree


class Trees(Heading):
    """Reads a decoder. What the names mean is not looked at."""

    def __init__(self, text: str):
        super().__init__(text)
        self._names: list[str] = []  # of the graph and of the syndrome

    allowed = tuple(p for p in PROMISES if p != "two_passes")
    formula = False
    """Whether a formula is read, which can have more than the values of a program."""
    errors: str | None = None
    """In the condition of ``∀ T, φ: …`` the name ``T``, and "" in what stands after ``where``."""
    where: Value | None = None
    """What ``G(g)`` means in a condition."""
    used = False
    """Whether a condition speaks of ``G(g)``."""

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
        """What a set of edges has to satisfy, in ``corrects T | φ`` or in ``∀ T, φ: …``. If ``G(g)`` is in it, the result
        is what the text would give with the meaning of ``G(g)`` in this place.
        """
        if errors in self._names:
            self.fail(f"{errors!r} has a meaning here already", self.all[self.at - 2])
        self.formula, self.errors = True, errors
        found = self.value()
        self.formula, self.errors = type(self).formula, None
        if self.where is not None:
            found = reduce(lambda a, b: Binary("∧", a, b, place=a.place), parts(found))
        return found

    def read_promises(self) -> tuple[Promise, ...]:
        """What stands after ⊨. ``where G(g) ≔ φ`` behind it is read first, since the promises speak of it."""
        start = self.at
        after = range(start, len(self.all))
        at = next((i for i in after if self.all[i].text in ("where", "≔")), None)
        if at is None or self.all[at].text != "where":
            return super().read_promises()
        self.at = at + 1
        for sign in ("G", "(", self._names[0], ")", "≔"):
            self.need(sign, f"as in 'where G({self._names[0]}) ≔ {self._names[0]}.edges < 100'")
        self.where = self.condition("")
        end, self.at = self.at, start
        found = super().read_promises()
        if self.at != at:
            raise self.expected("',' and the next promise, or 'where'")
        if not self.used:
            self.fail(f"no promise speaks of G({self._names[0]})")
        self.at = end
        assert self.between is not None
        self.between = self.between[0], self.now.place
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
        """A number, a name, an entry, or something in parentheses, perhaps with a power: ``x²`` or ``2^g.detectors``."""
        place, found = self.now.place, self.simple()
        while self.take("^"):
            if self.now.kind == "number":
                found = Power(found, self.constant(), place=place)
            else:
                found = Binary("^", found, self.simple(), place=place)
        return found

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
        if self.errors and self.now.text == "G" and self.is_call():
            return self.told()
        if self.errors is not None and self.take("|"):
            fired = self.take("∂")
            inner = self.named("a set of edges, or a list")
            if isinstance(inner, Name) and not self.errors:
                self.fail(_ABOUT)
            inner = Flipped(inner, place=place) if fired else inner
            self.need("|", "after it")
            return Length(inner, place=place)
        if self.errors is not None and self.take("∅"):
            return Braces(place=place)
        if self.errors is not None and self.take("{"):
            inside = () if self.now.text == "}" else self.many(self.value)
            self.need("}", "after the numbers")
            return Braces(inside, place=place)
        if self.errors == "" and self.is_call() and self.now.text == "weight":
            self.fail(_ABOUT)
        if self.formula and self.is_call() and self.take("min"):
            self.need("(", "and two values")
            left = self.value()
            self.need(",", "and the other value")
            right = self.value()
            self.need(")", "after both")
            return Binary("min", left, right, place=place)
        if self.errors and self.is_call() and self.take("weight"):
            self.need("(", "and a set of edges")
            inner = self.named("a set of edges")
            self.need(")", "after the set")
            return Weight(inner, place=place)
        if self.is_call():
            self.fail(f"a call stands alone: x ← {self.now.text}(...)")
        return self.named("a value")

    def told(self) -> Value:
        """``G(g)`` in a condition: what stands after ``where``."""
        graph, first = self._names[0], self.now
        self.at += 2
        self.need(graph, "since this is the name of the graph")
        self.need(")", "after the graph")
        if self.where is None:
            self.fail(
                f"write 'where G({graph}) ≔ …' behind the promises to say what this is", first
            )
        self.used = True
        return self.where

    def named(self, what: str) -> Name | Item | Field:
        """``x``, ``a[i]``, ``g.edges`` or ``g.weight[e]``."""
        place, name = self.now.place, self.kind("word", what)
        if self.take("."):
            field = self.kind("word", "a property of the graph")
            return Field(name, field, self.index() if self.now.text == "[" else None, place=place)
        if not self.take("["):
            return Name(name, place=place)
        row, at = None, self.value()
        if self.take(","):
            row, at = at, self.value()
        self.need("]", "after the number")
        return Item(name, at, row, place=place)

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


def _word(x: str) -> str:
    return f'"{x}"'


def _row(items: Iterable[str]) -> str:
    return f"[{', '.join(items)}]"


def _yes(x: object) -> str:
    return str(bool(x)).lower()


def _value(e: Value) -> str:
    if isinstance(e, Number):
        return f"(.number {e.value})"
    if isinstance(e, Name):
        return f"(.name {_word(e.text)})"
    if isinstance(e, Item):
        if e.row is not None:
            return f"(.cell {_word(e.of)} {_value(e.row)} {_value(e.at)})"
        return f"(.item {_word(e.of)} {_value(e.at)})"
    if isinstance(e, Field):
        names = f"{_word(e.graph)} {_word(e.what)}"
        return f"(.field {names})" if e.at is None else f"(.entry {names} {_value(e.at)})"
    if isinstance(e, Power):
        return f"(.power {_value(e.of)} {e.to})"
    if isinstance(e, (Not, Old)):
        return f"(.{'no' if isinstance(e, Not) else 'old'} {_value(e.of)})"
    if isinstance(e, Binary):
        return f"(.binary {_word(e.sign)} {_value(e.left)} {_value(e.right)})"
    if isinstance(e, Braces):
        return "".join(f"(.with {_value(x)} " for x in e.of) + ".nothing" + ")" * len(e.of)
    if isinstance(e, (Length, Weight, Flipped)):
        sign = {Length: "size", Weight: "weight", Flipped: "flipped"}[type(e)]
        return f"(.{sign} {_value(e.of)})"
    names = f"{_word(e.sign)} {_word(e.over.name)}"
    if isinstance(e.over, Among):
        return f"(.among {names} {_value(e.over.of)} {_value(e.of)})"
    return f"(.big {names} {_value(e.over.first)} {_value(e.over.end)} {_value(e.of)})"


def _maybe(e: Value | None) -> str:
    return "none" if e is None else f"(some {_value(e)})"


def promise_in_lean(x: Promise) -> str:
    """A promise as a term of the type ``Named.Meant.Promise``."""
    n = x.number
    number = Number(n) if isinstance(n, int) else Name(n) if isinstance(n, str) else n
    errors = f"some {_word(x.errors)}" if x.errors else "none"
    return f"⟨{_yes(x.assumed)}, {_word(x.name)}, {_maybe(number)}, {errors}⟩"


def lean(p: Program) -> str:
    """The tree as a term of the type ``Named.Meant.Decoder``. Every node is the one of the text: ``Meant.lean`` prints the
    text again, and says what it means.
    """

    def one(s: Step) -> str:
        """A statement, without what follows it."""
        if isinstance(s, Array):
            return f"array {_yes(s.ghost)} {_word(s.kind)} {_word(s.name)} {_value(s.size)}"
        if isinstance(s, Assign) and not isinstance(s.value, Call):
            return f"assign {_yes(s.ghost)} {_value(s.to)} {_value(s.value)}"
        if isinstance(s, (Assign, Call)):
            to, call = ("none", s) if isinstance(s, Call) else (_maybe(s.to), s.value)
            assert isinstance(call, Call)
            return f"call {to} {_word(call.name)} {_row(map(_value, call.given))}"
        if isinstance(s, Require):
            return f"require {_value(s.condition)}"
        if isinstance(s, Choice):
            return f"choice {_value(s.condition)} {steps(s.then)} {steps(s.other)}"
        facts = _row(map(_value, s.invariants))
        if isinstance(s, Repeat):
            return f"repeat {_value(s.condition)} {_value(s.most)} {facts} {steps(s.body)}"
        name = _word(s.over.name)
        if isinstance(s.over, Among):
            return f"each {name} {_value(s.over.of)} {facts} {steps(s.body)}"
        ends = f"{_value(s.over.first)} {_value(s.over.end)}"
        return f"count {name} {ends} {_maybe(s.most)} {facts} {steps(s.body)}"

    def steps(p: Steps) -> str:
        return "".join(f"(.{one(s)}\n" for s in p) + ".done" + ")" * len(p)

    def part(x: Part) -> str:
        return f"⟨{_word(x.name)}, {_row(map(_word, x.parameters))}, {steps(x.body)}, {_value(x.answer)}⟩"

    names = f"{_word(p.name)}, {_word(p.graph)}, {_word(p.syndrome)}"
    before = (
        f"{_yes(p.pairs)}, {_row(map(promise_in_lean, p.promises))}, {_row(map(part, p.parts))}"
    )
    return f"⟨{names}, {before},\n{steps(p.body)},\n{_value(p.answer)}⟩"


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
    "Flipped",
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
