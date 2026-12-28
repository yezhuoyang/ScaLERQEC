"""DecoderIR with names: the texts of the decoders that come with ScaLERQEC, in the folder ``written``.

Such a program knows where everything is in its memory. A program outside puts it there: the tables of
a graph, the syndrome and perhaps a correction that is to be checked. Before the program there are
names and parts::

    names i = x3, v = x7 ;             -- for variables
    words size = 0, table = 1 ;        -- for words in the memory: `size` is mem[0]
    numbers all = 0xffffffff ;
    sandbox low = 8, turns = 6, room = 7 ;

    def fill(value) ≔ { mem[table + v] ← value ; v ← v + 1 }

    decoder Name (g : Graph, s : Syndrome, mem : Memory) ⊨ total ≔ {
      v ← 0 ; for i ← size down to 1 { fill(all) } ;
      return v
    }

* A part is copied to each place where its name stands. A value can be given to it, or statements in
  braces.
* ``≤ > ≥ = ≠`` and those with ``±`` are more comparisons than the machine has, see :func:`operation`.
* ``require`` ends the program without an answer if its value is zero.
* With ``sandbox``, the program gets the checks of :func:`scalerqec.decoder_ir.sandbox`. The numbers
  say how many words the memory has at least, and where the limit for the turns and the size of the
  memory are.

:func:`written` reads one of them. Its tree gives the program in DecoderIR (`MemoryProgram.program`), and
the same tree in Lean (`MemoryProgram.lean`). There ``Memory.lean`` prints the text again, and says what it means.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from . import decoder_ir as ir
from .decoder_ir import SYMBOLS, At, Block, Check, Exp, If, Loop, Num, Op, Set, Stmt, Store, Var
from .decoder_tree import CHAINS, Number, braces
from .promises import Heading, Promise

COMPARISONS = ("≤", "≥", "=", "≠", ">", "≤±", "≥±", ">±")


@dataclass(frozen=True)
class Name:
    """A name for a variable, for a word in the memory, or for a number."""

    text: str
    value: Exp


@dataclass(frozen=True)
class Given:
    """A parameter of a part: a value, or statements."""

    text: str


@dataclass(frozen=True)
class Word:
    """``mem[address]``."""

    address: Value


@dataclass(frozen=True)
class Binary:
    """An operation or a comparison."""

    sign: str
    left: Value
    right: Value


@dataclass(frozen=True)
class Call:
    """The name of a part, with what is given to it."""

    name: str
    given: tuple[Value | Steps, ...] = ()


@dataclass(frozen=True)
class Assign:
    """``place ← value``."""

    place: Value
    value: Value


@dataclass(frozen=True)
class Choice:
    """``if``."""

    condition: Value
    then: Steps
    other: Steps


@dataclass(frozen=True)
class Repeat:
    """``while``."""

    condition: Value
    body: Steps


@dataclass(frozen=True)
class Count:
    """``for i ← first down to 1``."""

    variable: Value
    first: Value
    body: Steps


@dataclass(frozen=True)
class Require:
    """``require``."""

    condition: Value


Value = Num | Var | Name | Given | Word | Binary | Call
Step = Assign | Choice | Repeat | Count | Require | Call | Given
Steps = tuple[Step, ...]


@dataclass(frozen=True)
class Part:
    """A part of a program: what it needs, and what it is."""

    parameters: tuple[str, ...]
    body: Value | Steps


def operation(sign: str, a: Exp, b: Exp) -> Exp:
    """What a sign between two values stands for: ``Exp.same`` and so on in ``Names.lean``."""
    if sign in SYMBOLS:
        return Op(SYMBOLS[sign], a, b)
    less = "lt" if sign[-1] == "±" else "ltu"
    if sign in "=≠":
        other = a if b == Num(0) else Op("xor", a, b)
        return Op("ltu", other, Num(1)) if sign == "=" else Op("ltu", Num(0), other)
    if sign[0] == ">":
        return Op(less, b, a)
    return Op("xor", Op(less, b, a) if sign[0] == "≤" else Op(less, a, b), Num(1))


class MemoryProgram(Heading):
    """A decoder that is written in DecoderIR with names.

    Attributes:
        text: The text.
        name: Its name.
        promises: What stands after ⊨.
    """

    def __init__(self, text: str):
        """Read the text.

        Raises:
            LanguageError: if there is an error in it. The message has the line and the column.
        """
        super().__init__(text)
        self.text = text
        self.names: dict[str, Name] = {}
        self.parts: dict[str, Part] = {}
        self.box: tuple[int, int, int] | None = None
        self.inside: tuple[str, ...] = ()  # the parameters of the part that is read now
        while kind := self.one_of("names", "words", "numbers"):
            self.many(lambda kind=kind: self.read_name(kind))  # type: ignore[misc]
            self.need(";", "after the names")
        if self.take("sandbox"):
            low, turns, room = (self.equal(name) for name in ("low", "turns", "room"))
            self.box = low, turns, room
        while self.take("def"):
            self.read_part()
        self.need("decoder", "after the parts")
        self.name = self.kind("word", "the name of the decoder")
        self.inputs(memory=True)
        self.promises: tuple[Promise, ...] = self.read_promises()
        self.need("≔", "before the program")
        self.need("{", "before the statements")
        self.inside, steps = (), []
        while not self.take("return"):
            steps.append(self.step())
            self.need(";", "after the statement")
        self.answer = self.value()
        self.take(";")
        self.need("}", "after the last statement")
        self.end("the text")
        self.steps: Steps = tuple(steps)

    # -------- reading

    def new_name(self) -> str:
        """A name that has no meaning so far."""
        token = self.now
        name = self.kind("word", "a name")
        if name in self.names or name in self.parts or name == "mem":
            self.fail(f"{name!r} has a meaning already", token)
        return name

    def read_name(self, kind: str) -> None:
        """``i = x0`` for a variable, ``n = 7`` for the word at an address, or for a number."""
        name = self.new_name()
        self.need("=", "after the name")
        if kind == "names":
            self.names[name] = Name(name, self.variable())
        else:
            number = Num(self.constant())
            self.names[name] = Name(name, At(number) if kind == "words" else number)

    def equal(self, name: str) -> int:
        """``low = 14`` and the sign after it."""
        self.need(name, "in this place")
        self.need("=", "after the name")
        found = self.constant()
        self.need(";" if name == "room" else ",", "after the number")
        return found

    def read_part(self) -> None:
        """A definition."""
        name = self.new_name()
        parameters: tuple[str, ...] = ()
        if self.take("("):
            parameters = self.many(lambda: self.kind("word", "a parameter"))
            self.need(")", "after the parameters")
        self.need("≔", "before the part")
        self.inside = parameters
        body = self.braces() if self.now.text == "{" else self.value()
        self.inside = ()
        self.parts[name] = Part(parameters, body)

    def braces(self) -> Steps:
        """Statements in braces."""
        self.need("{", "before the statements")
        return self.nested(self.block)

    def block(self) -> Steps:
        """The statements up to the end of the block."""
        out: list[Step] = []
        while not self.take("}"):
            out.append(self.step())
            if not self.take(";") and self.now.text != "}":
                raise self.expected("';'")
        return tuple(out)

    def step(self) -> Step:
        """One statement."""
        if self.take("if"):
            condition, then = self.value(), self.braces()
            return Choice(condition, then, self.braces() if self.take("else") else ())
        if self.take("while"):
            return Repeat(self.value(), self.braces())
        if self.take("require"):
            return Require(self.value())
        if self.take("for"):
            variable = self.assigned()
            self.need("←", "and the first number")
            first = self.value()
            self.need("down", "to 1")
            self.need("to", "1")
            if self.constant() != 1:
                self.fail("it always counts down to 1")
            return Count(variable, first, self.braces())
        if self.now.text in self.inside and self.all[self.at + 1].text in (";", "}"):
            return Given(self.kind("word", ""))
        if self.now.text in self.parts:
            return self.call()
        place = self.assigned()
        self.need("←", "and the value")
        return Assign(place, self.value())

    def assigned(self) -> Value:
        """What can get a value: a variable, a word in the memory, or a parameter that is one."""
        token, place = self.now, self.atom()
        if (
            isinstance(place, Name)
            and isinstance(place.value, Num)
            or isinstance(place, (Num, Binary, Call))
        ):
            self.fail(_NO_PLACE, token)
        return place

    def call(self) -> Call:
        """The name of a part, with what is given to it."""
        token = self.now
        name, given = self.kind("word", "a part"), list[Value | Steps]()
        if self.take("("):
            given += self.many(lambda: self.braces() if self.now.text == "{" else self.value())
            self.need(")", "after what is given")
        if len(given) != (needed := len(self.parts[name].parameters)):
            self.fail(f"{name!r} needs {needed} values, not {len(given)}", token)
        return Call(name, tuple(given))

    def value(self) -> Value:
        """Values with operations between them."""
        left, last = self.nested(self.atom), ""
        while sign := self.one_of(*SYMBOLS, *COMPARISONS):
            if last and (sign != last or sign not in CHAINS):
                self.fail("write parentheses to say which operation comes first")
            left, last = Binary(sign, left, self.nested(self.atom)), sign
        return left

    def atom(self) -> Value:
        """A number, a name, a word in the memory, or something in parentheses."""
        if self.take("("):
            inner = self.value()
            self.need(")", "that closes the parenthesis")
            return inner
        if self.now.kind == "number":
            return Num(self.constant())
        if self.take("mem"):
            self.need("[", "and an address")
            inner = self.value()
            self.need("]", "after the address")
            return Word(inner)
        name = self.now.text
        if self.now.kind == "word" and name in self.inside:
            self.at += 1
            return Given(name)
        if name in self.parts:
            return self.call()
        if name in self.names:
            self.at += 1
            return self.names[name]
        return self.variable()

    # -------- the program in DecoderIR

    def program(self) -> Block:
        """The program in DecoderIR."""
        answer = self._value(self.answer, {})
        last = () if answer == Var(ir.ANSWER) else (Set(ir.ANSWER, answer),)
        p = (*self._steps(self.steps, {}), *last)
        return ir.sandbox(p, *self.box) if self.box else p

    def _value(self, e: Value, given: dict[str, Exp | Block]) -> Exp:
        if isinstance(e, Name):
            return e.value
        if isinstance(e, Given):
            found = given[e.text]
            if isinstance(found, tuple):
                raise ValueError(f"{e.text!r} stands for statements and has no value")
            return found
        if isinstance(e, Word):
            return At(self._value(e.address, given))
        if isinstance(e, Binary):
            return operation(e.sign, self._value(e.left, given), self._value(e.right, given))
        if isinstance(e, Call):
            body, inner = self._called(e, given)
            if isinstance(body, tuple):
                raise ValueError(f"{e.name!r} stands for statements and has no value")
            return self._value(body, inner)
        return e

    def _called(
        self, e: Call, given: dict[str, Exp | Block]
    ) -> tuple[Value | Steps, dict[str, Exp | Block]]:
        """The body of a part, and what is given to it."""
        part = self.parts[e.name]
        values = [
            self._steps(x, given) if isinstance(x, tuple) else self._value(x, given)
            for x in e.given
        ]
        return part.body, dict(zip(part.parameters, values, strict=True))

    def _steps(self, steps: Steps, given: dict[str, Exp | Block]) -> Block:
        out: list[Stmt] = []
        for s in steps:
            if isinstance(s, Given):
                block = given[s.text]
                if not isinstance(block, tuple):
                    raise ValueError(f"{s.text!r} is a value and no statement")
                out += block
            elif isinstance(s, Call):
                body, inner = self._called(s, given)
                if not isinstance(body, tuple):
                    raise ValueError(f"{s.name!r} is a value and no statement")
                out += self._steps(body, inner)
            elif isinstance(s, Assign):
                out.append(_set(self._value(s.place, given), self._value(s.value, given)))
            elif isinstance(s, Choice):
                then, other = self._steps(s.then, given), self._steps(s.other, given)
                out.append(If(self._value(s.condition, given), then, other))
            elif isinstance(s, Repeat):
                out.append(Loop(self._value(s.condition, given), self._steps(s.body, given)))
            elif isinstance(s, Require):
                out.append(Check(self._value(s.condition, given)))
            else:
                i = self._value(s.variable, given)
                step = _set(i, Op("sub", i, Num(1)))
                first = _set(i, self._value(s.first, given))
                out += [first, Loop(i, (*self._steps(s.body, given), step))]
        return tuple(out)

    # -------- the same text again

    def _tables(self) -> list[tuple[str, list[tuple[str, int]]]]:
        """The names before the parts, by their kinds."""
        out: dict[str, list[tuple[str, int]]] = {}
        for name, given in self.names.items():
            v = given.value
            if isinstance(v, Var):
                out.setdefault("names", []).append((name, v.number))
            elif isinstance(v, At) and isinstance(v.address, Num):
                out.setdefault("words", []).append((name, v.address.value))
            elif isinstance(v, Num):
                out.setdefault("numbers", []).append((name, v.value))
        return list(out.items())

    def __str__(self) -> str:
        """The text without comments, as Lean prints it."""
        head = []
        for kind, names in self._tables():
            x = "x" * (kind == "names")
            head.append(f"{kind} {', '.join(f'{name} = {x}{Number(n)}' for name, n in names)} ;")
        if self.box:
            head.append("sandbox low = {}, turns = {}, room = {} ;".format(*self.box))
        out = ["\n".join(head)]
        for name, part in self.parts.items():
            inputs = f"({', '.join(part.parameters)})" * bool(part.parameters)
            out.append(f"def {name}{inputs} ≔ {_text(part.body)}")
        promises = f" ⊨ {', '.join(map(str, self.promises))}" * bool(self.promises)
        body = braces([*map(_text, self.steps), f"return {_text(self.answer)}"])
        out.append(
            f"decoder {self.name} (g : Graph{'₂' * self.pairs}, s : Syndrome, mem : Memory){promises} ≔ {body}"
        )
        return "\n\n".join(out)

    def lean(self) -> str:
        """The tree as a term of the type ``Memory.Decoder``. Every node is the one of the text."""

        def row(items: Iterable[str]) -> str:
            return f"[{', '.join(items)}]"

        def word(x: str) -> str:
            return f'"{x}"'

        def promise(x: Promise) -> str:
            number = "none" if x.number is None else f"(some (.number {x.number}))"
            return f"⟨{str(x.assumed).lower()}, {word(x.name)}, {number}, none⟩"

        tables = row(
            f"({word(kind)}, {row(f'({word(x)}, {n})' for x, n in names)})"
            for kind, names in self._tables()
        )
        parts = row(
            f"⟨{word(name)}, {row(map(word, p.parameters))}, .{'inr' if isinstance(p.body, tuple) else 'inl'} {_in_lean(p.body)}⟩"
            for name, p in self.parts.items()
        )
        box = f"(some ({', '.join(map(str, self.box))}))" if self.box else "none"
        promises = row(map(promise, self.promises))
        return (
            f"⟨{word(self.name)}, {str(self.pairs).lower()}, {tables}, {box},\n{parts},\n{promises},\n"
            f"{_in_lean(self.steps)},\n{_in_lean(self.answer)}⟩"
        )


def _set(place: Exp, value: Exp) -> Stmt:
    """The statement that gives a value to a variable or to a word in the memory."""
    if isinstance(place, Var):
        return Set(place.number, value)
    if isinstance(place, At):
        return Store(place.address, value)
    raise ValueError(_NO_PLACE)


_NO_PLACE = "only a variable or a word in the memory can get a value"


def _text(x: Any) -> str:
    """A value, a statement, or a block of statements, as it is written."""
    if isinstance(x, tuple):
        return braces([_text(s) for s in x])
    if isinstance(x, Num):
        return str(Number(x.value))
    if isinstance(x, Var):
        return f"x{x.number}"
    if isinstance(x, (Name, Given)):
        return x.text
    if isinstance(x, Word):
        return f"mem[{_text(x.address)}]"
    if isinstance(x, Binary):
        left, right = _text(x.left), _text(x.right)
        chain = isinstance(x.left, Binary) and x.left.sign == x.sign and x.sign in CHAINS
        if isinstance(x.left, Binary) and not chain:
            left = f"({left})"
        if isinstance(x.right, Binary):
            right = f"({right})"
        return f"{left}·{right}" if x.sign == "·" else f"{left} {x.sign} {right}"
    if isinstance(x, Call):
        return x.name + f"({', '.join(map(_text, x.given))})" * bool(x.given)
    if isinstance(x, Assign):
        return f"{_text(x.place)} ← {_text(x.value)}"
    if isinstance(x, Choice):
        other = f" else {_text(x.other)}" if x.other else ""
        return f"if {_text(x.condition)} {_text(x.then)}{other}"
    if isinstance(x, Repeat):
        return f"while {_text(x.condition)} {_text(x.body)}"
    if isinstance(x, Count):
        return f"for {_text(x.variable)} ← {_text(x.first)} down to 1 {_text(x.body)}"
    return f"require {_text(x.condition)}"


def _in_lean(x: Any) -> str:
    """A value or statements as a tree of ``Memory.lean``."""
    if isinstance(x, tuple):
        return "".join(f"(.{_step(s)}\n" for s in x) + ".done" + ")" * len(x)
    if isinstance(x, Num):
        return f"(.number {x.value})"
    if isinstance(x, Word):
        return f"(.word {_in_lean(x.address)})"
    if isinstance(x, Binary):
        return f'(.binary "{x.sign}" {_in_lean(x.left)} {_in_lean(x.right)})'
    if isinstance(x, Call) and x.given:
        return f'(.call "{x.name}" {_given(x)})'
    return f'(.name "{_text(x)}")'


def _given(x: Call) -> str:
    kinds = [("steps" if isinstance(g, tuple) else "value", _in_lean(g)) for g in x.given]
    return "".join(f"(.{kind} {g} " for kind, g in kinds) + ".none" + ")" * len(kinds)


def _step(s: Step) -> str:
    """A statement, without what follows it."""
    if isinstance(s, Assign):
        return f"assign {_in_lean(s.place)} {_in_lean(s.value)}"
    if isinstance(s, Require):
        return f"require {_in_lean(s.condition)}"
    if isinstance(s, Choice):
        return f"choice {_in_lean(s.condition)} {_in_lean(s.then)} {_in_lean(s.other)}"
    if isinstance(s, Repeat):
        return f"repeat {_in_lean(s.condition)} {_in_lean(s.body)}"
    if isinstance(s, Count):
        return f"count {_in_lean(s.variable)} {_in_lean(s.first)} {_in_lean(s.body)}"
    if isinstance(s, Call):
        return f'call "{s.name}" {_given(s)}'
    return f'call "{s.text}" .none'


# ---------------------------------------------------------------- the texts of the package


FILES = {
    "Matching": "matching",
    "TwoPass": "matching",
    "Search": "search",
    "BpOsd": "bposd",
}
"""In which file of the folder ``written`` each decoder is."""


@cache
def written(name: str) -> MemoryProgram:
    """A decoder of the folder ``written``: only the parts that it uses, and the program itself.

    Args:
        name: A key of `FILES`.
    """
    file = Path(__file__).with_name("written") / f"{FILES[name]}.decoder"
    text = file.read_text(encoding="utf-8")
    head, *items = re.split(r"\n\n+(?=--|def |decoder )", text.strip())
    parts, whole = {}, ""
    for item in items:
        kind, own = re.search(r"^(def|decoder) (\w+)", item, re.MULTILINE).groups()  # type: ignore[union-attr]
        if kind == "def":
            parts[own] = item
        elif own == name:
            whole = item
    used, found = [whole], set[str]()
    while used:
        new = {p for p in parts if re.search(rf"\b{p}\b", _without_comments(used[-1]))} - found
        used.pop()
        found |= new
        used += [parts[p] for p in new]
    chosen = [*(parts[p] for p in parts if p in found), whole]
    rest = _without_comments("\n".join(chosen))

    def needed(m: re.Match) -> str:
        items = [x for x in re.split(r",\s*", m[2]) if re.search(rf"\b{x.split()[0]}\b", rest)]
        return f"{m[1]} {', '.join(items)} ;" if items else ""

    head = re.sub(r"^(names|words|numbers) (.*?) ;$", needed, head, flags=re.MULTILINE | re.DOTALL)
    return MemoryProgram("\n\n".join([head.strip(), *chosen]) + "\n")


def _without_comments(text: str) -> str:
    return re.sub(r"--[^\n]*", "", text)
