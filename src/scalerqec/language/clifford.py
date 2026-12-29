"""The Clifford layer: circuits of Stim, with results that have names, and decisions on them.

.. code-block:: python

    program = parse('''
        LET bad = 1
        WHILE bad MAX 10 THEN DISCARD {
            R 0 1 2
            H 0
            CX 0 1 1 2
            bad = MZZ 0 2
        }
    ''')
    print(program)                  # the text again; parse(str(program)) == program

Every circuit of Stim is a program of this layer and means the same. `clifford.lark` has the complete
grammar. This file has the tree, the parser and the printer, and `rules` what is checked before a
program runs.

**The tree** is made of the classes below. All are frozen, and compare by what they say, not by their
place in the text. A `Program` is a tuple of lines:

=============  ===================================================================
`Operation`    an instruction of Stim, with names for its results
`Repeat`       as in Stim
`For`          the same lines for several values. `unrolled` removes it
`If`, `While`  decisions
`Stop`         ``FAIL IF`` and ``DISCARD IF``
`Let`          a classical bit
`Decode`       the sum of some results, corrected by a decoder
`Call`         a function from bits to bits, see `tables`
`Count`        how often a shot comes here
`Syndrome`     results that a decoder may add up
=============  ===================================================================

A name can have an index, as in ``s[0]`` or ``s[$i] = M $i``. In the tree it is a part of the name:
after `unrolled` the names are ``s[0]``, ``s[1]``, and so on.

A condition is a `Bit`, `Variable`, `Record`, `Not`, or a `Combined`. The targets of an operation are
`Qubit`, `Record`, `Sweep`, `Variable` and `Star`. A `Splice` is a value from the layer above, whose
text is not read here; `unrolled` puts the values in. After it, a program has no `For` and no `Splice`.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, TypeAlias, TypeVar

import stim

from .source import LanguageError, Node, Place

DEEPEST = 100  # blocks or parentheses inside of each other


@dataclass(frozen=True)
class Splice(Node):
    """``$w`` or ``$(w + 1)``: a value from the layer above, as the text that stands there."""

    text: str

    def __str__(self) -> str:
        return f"${self.text}" if re.fullmatch(r"\w+", self.text) else f"$({self.text})"


Whole: TypeAlias = int | Splice


@dataclass(frozen=True)
class Record(Node):
    """``rec[-back]``: the result that is so many results old. 1 is the last one."""

    back: int

    def __str__(self) -> str:
        return f"rec[-{self.back}]"


@dataclass(frozen=True)
class Variable(Node):
    """The bit that has this name at this moment."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Bit(Node):
    """0 or 1."""

    value: int

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Not(Node):
    """The other value."""

    of: Condition

    def __str__(self) -> str:
        return f"!{_inner(self.of)}"


@dataclass(frozen=True)
class Combined(Node):
    """Two or more bits, with the same sign between all of them: ``^`` (their parity), ``&`` or ``|``."""

    sign: str
    parts: tuple[Condition, ...]

    def __str__(self) -> str:
        return f" {self.sign} ".join(map(_inner, self.parts))


Condition: TypeAlias = Bit | Variable | Record | Splice | Not | Combined


@dataclass(frozen=True)
class Qubit(Node):
    """A qubit, or with a letter X, Y or Z a Pauli operator on it.

    `inverted`: its result is the other value.
    """

    number: Whole
    pauli: str = ""
    inverted: bool = False

    def __str__(self) -> str:
        return f"{'!' * self.inverted}{self.pauli}{self.number}"


@dataclass(frozen=True)
class Sweep(Node):
    """``sweep[k]`` of Stim: a bit that is given from outside for every shot."""

    number: int

    def __str__(self) -> str:
        return f"sweep[{self.number}]"


@dataclass(frozen=True)
class Star(Node):
    """The sign between two factors of a product, such as ``X0*X1``."""

    def __str__(self) -> str:
        return "*"


Target: TypeAlias = Qubit | Record | Sweep | Variable | Star


@dataclass(frozen=True)
class Operation(Node):
    """An instruction of Stim: a gate, a reset, a measurement, noise, or an annotation.

    Attributes:
        name: As Stim prints it: CX, also if the text says cnot.
        targets: What it acts on.
        arguments: The numbers in parentheses.
        tag: What stands in brackets, as it was written.
        results: Names for its results. Empty: they have none.
    """

    name: str
    targets: tuple[Target, ...] = ()
    arguments: tuple[float | Splice, ...] = ()
    tag: str = ""
    results: tuple[str, ...] = ()

    def __str__(self) -> str:
        arguments = f"({', '.join(map(_number, self.arguments))})" * bool(self.arguments)
        text = f"{_to(self.results)}{self.name}{_tag(self.tag)}{arguments}"
        glued = False
        for target in self.targets:
            star = isinstance(target, Star)
            text += " " * (not (star or glued)) + str(target)
            glued = star
        return text


@dataclass(frozen=True)
class Repeat(Node):
    """``REPEAT times { body }``."""

    times: Whole
    body: tuple[Line, ...]
    tag: str = ""


@dataclass(frozen=True)
class For(Node):
    """``FOR name in over { body }``: the body once for every value. `over` is a text of the layer above."""

    name: str
    over: str
    body: tuple[Line, ...]


@dataclass(frozen=True)
class If(Node):
    """``IF``, then every ``ELIF``: a condition and what happens. ``ELSE``: None if there is none."""

    branches: tuple[tuple[Condition, tuple[Line, ...]], ...]
    otherwise: tuple[Line, ...] | None = None


@dataclass(frozen=True)
class While(Node):
    """``WHILE condition MAX most THEN then { body }``.

    The body runs at most `most` times. If the condition still holds then, `then` says what happens:
    "FAIL" or "DISCARD" end the shot, and with "GO ON" the program goes on after the loop.
    """

    condition: Condition
    most: Whole
    body: tuple[Line, ...]
    then: str = "FAIL"


@dataclass(frozen=True)
class Stop(Node):
    """``FAIL IF condition`` or ``DISCARD IF condition``. `how` is "FAIL" or "DISCARD"."""

    how: str
    condition: Condition

    def __str__(self) -> str:
        return f"{self.how} IF {self.condition}"


@dataclass(frozen=True)
class Let(Node):
    """``LET name = value``: the value of this moment."""

    name: str
    value: Condition

    def __str__(self) -> str:
        return f"LET {self.name} = {self.value}"


@dataclass(frozen=True)
class Decode(Node):
    """``name = DECODE rec[-1] a b``: the value that the sum of these results would have without faults, as
    far as a decoder can tell now. ``DECODE[bposd] a b`` names the decoder. Without a name it is the
    one that decodes at the end.

    The sum may be random, also without faults. The decoder sees what the program has named until now on
    the way that the shot took: the detectors, and all certain sums of results in SYNDROME lines. If it
    believes that the faults have changed the sum, the answer is the other value.
    """

    results: tuple[str, ...]
    bits: tuple[Record | Variable, ...]
    decoder: str = ""

    def __str__(self) -> str:
        decoder = f"[{self.decoder}]" if self.decoder else ""
        return " ".join([f"{_to(self.results)}DECODE{decoder}", *map(str, self.bits)])


@dataclass(frozen=True)
class Call(Node):
    """``names = CALL function bits``. The function comes from outside of the text, see `tables`."""

    results: tuple[str, ...]
    function: str
    bits: tuple[Condition, ...]

    def __str__(self) -> str:
        return " ".join([f"{_to(self.results)}CALL {self.function}", *map(_inner, self.bits)])


@dataclass(frozen=True)
class Count(Node):
    """``COUNT name``. The name is that of a counter, not of a bit."""

    name: str

    def __str__(self) -> str:
        return f"COUNT {self.name}"


@dataclass(frozen=True)
class Syndrome(Node):
    """``SYNDROME rec[-1] a b``: each of these is the result of a check of its own.

    It may be random. The decoder may use every sum of such results that is certain on the way that
    the shot took. ``DETECTOR rec[-1] a b`` is another thing: it is one sum, which must be certain.
    A syndrome has no number among the detectors.
    """

    checks: tuple[Record | Variable, ...]

    def __str__(self) -> str:
        return " ".join(["SYNDROME", *map(str, self.checks)])


Line: TypeAlias = (
    Operation | Repeat | For | If | While | Stop | Let | Decode | Call | Count | Syndrome
)


@dataclass(frozen=True)
class Program(Node):
    """A whole text."""

    lines: tuple[Line, ...] = ()

    def __str__(self) -> str:
        return "\n".join(_lines(self.lines, ""))


# The printer


def _lines(body: Iterable[Line], indent: str) -> Iterator[str]:
    for line in body:
        parts: list[tuple[str, tuple[Line, ...]]]
        match line:
            case Repeat():
                parts = [(f"REPEAT{_tag(line.tag)} {line.times}", line.body)]
            case For():
                parts = [(f"FOR {line.name} in {line.over}", line.body)]
            case While():
                head = f"WHILE {line.condition} MAX {line.most} THEN {line.then}"
                parts = [(head, line.body)]
            case If():
                parts = [(f"ELIF {condition}", body) for condition, body in line.branches]
                parts[0] = parts[0][0][2:], parts[0][1]
                parts += [("ELSE", line.otherwise)] if line.otherwise is not None else []
            case _:
                yield f"{indent}{line}"
                continue
        for i, (head, inside) in enumerate(parts):
            yield f"{indent}{'} ' * (i > 0)}{head} {{"
            yield from _lines(inside, indent + "    ")
        yield indent + "}"


def _inner(condition: Condition) -> str:
    """As a part of something larger. Different signs never stand side by side without parentheses."""
    return f"({condition})" if isinstance(condition, Combined) else str(condition)


def _to(results: tuple[str, ...]) -> str:
    return f"{', '.join(results)} = " if results else ""


def _tag(tag: str) -> str:
    return f"[{tag}]" if tag else ""


def _number(value: float | Splice) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


# The parser

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_GETS_VALUE = re.compile(r"\w+(\[[^\]\n]*\])?[ \t]*[=,]")
_LONG_INDEX = re.compile(r"\w+\[(?=\$\()")  # there can be a ] in the parentheses
_DIGITS = re.compile(r"\d+(?!\w)")
_DECODER = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)\](?![^\s#])")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_RECORD = re.compile(r"rec\[-0*([1-9]\d*)\]")
_SWEEP = re.compile(r"sweep\[(\d+)\]")
_PAULI = re.compile(r"[XYZxyz](?=\d+(?!\w)|\$)")
_PLAIN = re.compile(r"[ \t]+(\d{1,9})(?=[ \t\n]|$)")  # most targets are such numbers
_SPACES = re.compile(r"[ \t]*")
_BLANK = re.compile(r"(?:[ \t\n]|#[^\n]*)*")
_SMALL = re.compile(r"[a-z_]")
# In Stim, x1 is the Pauli operator X on qubit 1.
_TAKEN = re.compile(r"[xyz]\d+|rec|sweep")
KEYWORDS = (
    *("IF", "ELIF", "ELSE", "WHILE", "FOR", "LET"),
    *("FAIL", "DISCARD", "COUNT", "DECODE", "CALL", "REPEAT", "SYNDROME"),
)
T = TypeVar("T")


def parse(text: str) -> Program:
    """Reads a program.

    Raises:
        LanguageError: If the text does not follow the grammar. The message has the line, the column,
            and what should stand there. `rules.check` finds everything else.
    """
    if not isinstance(text, str):
        raise TypeError(f"parse expects a text, not {type(text).__name__}")
    return _Parser(text.replace("\r\n", "\n")).program()


@cache
def _names() -> dict[str, str]:
    """All names of instructions that Stim reads, with the one that it prints."""
    return {alias: name for name, gate in stim.gate_data().items() for alias in gate.aliases}


class _Parser:
    def __init__(self, text: str) -> None:
        self.text, self.at, self.depth = text, 0, 0
        self.starts = [0, *(m.end() for m in re.finditer("\n", text))]

    # Characters

    def here(self) -> Place:
        line = bisect_right(self.starts, self.at)
        return Place(line, self.at - self.starts[line - 1] + 1)

    def error(self, reason: str, place: Place | None = None) -> LanguageError:
        return LanguageError(reason, place or self.here())

    def expected(self, what: str) -> LanguageError:
        found = re.compile(r"\w+|[^\n#]").match(self.text, self.at)
        seen = repr(found[0]) if found else "the end of the line"
        if self.at >= len(self.text):
            seen = "the end of the text"
        return self.error(f"expected {what}, but there is {seen}")

    def space(self) -> bool:
        """Goes to the next character of this line that is no space. Whether there was a space."""
        found = self.match(_SPACES)
        return bool(found and found[0])

    def ended(self) -> bool:
        """Whether nothing else stands in this line."""
        self.space()
        return self.text[self.at : self.at + 1] in ("", "\n", "#")

    def blank(self) -> None:
        """Goes to the next character that is no space, new line or comment."""
        self.match(_BLANK)

    def take(self, sign: str) -> bool:
        """Goes over this sign or word, if it is the next."""
        self.space()
        end = self.at + len(sign)
        if not self.text.startswith(sign, self.at):
            return False
        if sign[0].isalpha() and re.compile(r"\w").match(self.text, end):
            return False
        self.at = end
        return True

    def need(self, sign: str, why: str) -> None:
        if not self.take(sign):
            raise self.expected(f"'{sign}' {why}")

    def match(self, pattern: re.Pattern[str]) -> re.Match[str] | None:
        found = pattern.match(self.text, self.at)
        if found:
            self.at = found.end()
        return found

    def end(self) -> None:
        if not self.ended():
            raise self.expected("the end of the line")

    def nested(self, inside: Callable[[], T]) -> T:
        self.depth += 1
        if self.depth > DEEPEST:
            raise self.error(f"more than {DEEPEST} blocks or parentheses are inside of each other")
        found = inside()
        self.depth -= 1
        return found

    # Lines

    def program(self) -> Program:
        place = self.here()
        lines = self.lines()
        if self.at < len(self.text):
            raise self.error("this '}' closes nothing")
        return Program(lines, place=place)

    def lines(self) -> tuple[Line, ...]:
        found: list[Line] = []
        self.blank()
        while self.at < len(self.text) and self.text[self.at] != "}":
            found.append(self.line())
            self.blank()
        return tuple(found)

    def block(self) -> tuple[Line, ...]:
        opened = self.here()
        self.need("{", "that begins the block")
        body = self.nested(self.lines)
        if self.at >= len(self.text):
            raise self.error("this block has no '}' at its end", opened)
        self.at += 1
        return body

    def line(self) -> Line:
        place = self.here()
        if self.gets_value():
            return self.assignment(place)
        start = self.at
        found = self.match(_WORD)
        if not found:
            raise self.expected("an operation, such as H or M")
        word = found[0]
        match word:
            case "IF":
                return self.decision(place)
            case "WHILE":
                condition = self.condition()
                self.need("MAX", "and the largest number of turns, such as MAX 10")
                most, then = self.whole("the largest number of turns"), "FAIL"
                if self.take("THEN"):
                    then = self.how()
                return While(condition, most, self.block(), then, place=place)
            case "FOR":
                name = self.name("the name of the variable")
                self.need("in", "after the name")
                over = self.match(re.compile(r"[^{#\n]*"))
                if over is None or not over[0].strip():
                    raise self.expected("the values, such as 0..4")
                return For(name, over[0].strip(), self.block(), place=place)
            case "LET":
                name = self.indexed("a name")
                self.need("=", "and a value")
                line: Line = Let(name, self.condition(), place=place)
            case "FAIL" | "DISCARD":
                self.need("IF", "and a condition")
                line = Stop(word, self.condition(), place=place)
            case "COUNT":
                line = Count(self.name("a name for what is counted"), place=place)
            case "SYNDROME":
                line = Syndrome(self.checks(), place=place)
            case "ELIF" | "ELSE":
                raise self.error(f"there is no IF for this {word}", place)
            case "DECODE" | "CALL":
                raise self.error(f"{word} needs a name for its result: name = {word} ...", place)
            case _ if word.upper() == "REPEAT":
                tag = self.tag()
                if not self.space():
                    raise self.expected("a space and the number of times")
                return Repeat(self.whole("the number of times"), self.block(), tag, place=place)
            case _:
                self.at = start
                return self.operation((), place)
        self.end()
        return line

    def gets_value(self) -> bool:
        """Whether this line begins with a name that gets a value. ``h[0] 0`` is the gate H with a tag."""
        if _GETS_VALUE.match(self.text, self.at):
            return True
        start = self.at
        try:
            if not self.match(_LONG_INDEX):
                return False
            self.splice()
            return bool(self.match(re.compile(r"\][ \t]*[=,]")))
        except LanguageError:
            return False
        finally:
            self.at = start

    def assignment(self, place: Place) -> Line:
        results = [self.indexed("a name")]
        while self.take(","):
            results.append(self.indexed("one more name"))
        self.need("=", "after the names of the results")
        self.space()
        if self.take("DECODE"):
            decoder = ""
            if self.text[self.at : self.at + 1] == "[":
                if not (found := self.match(_DECODER)):
                    raise self.expected("the name of a decoder, such as [bposd]")
                decoder = found[1]
            line: Line = Decode(tuple(results), self.checks(), decoder, place=place)
        elif self.take("CALL"):
            function, bits = self.word("the name of a function"), []
            while not self.ended():
                bits.append(self.bit())
            line = Call(tuple(results), function, tuple(bits), place=place)
        else:
            return self.operation(tuple(results), place)
        self.end()
        return line

    def decision(self, place: Place) -> If:
        branches = [(self.condition(), self.block())]
        while True:
            after = self.at
            self.blank()
            if self.take("ELIF"):
                branches.append((self.condition(), self.block()))
            elif self.take("ELSE"):
                return If(tuple(branches), self.block(), place=place)
            else:
                self.at = after
                return If(tuple(branches), place=place)

    def how(self) -> str:
        for word in ("FAIL", "DISCARD"):
            if self.take(word):
                return word
        if self.take("GO"):
            self.need("ON", "after GO")
            return "GO ON"
        raise self.expected("FAIL, DISCARD or GO ON")

    def operation(self, results: tuple[str, ...], place: Place) -> Operation:
        start, found = self.here(), self.match(_WORD)
        if not found:
            raise self.expected("an operation, such as M")
        word = found[0].upper()
        if word in KEYWORDS:
            hint = "" if found[0] == word or results else f": write {word} in capital letters"
            raise self.error(f"'{found[0]}' is no operation{hint}", start)
        tag = self.tag()
        arguments = self.arguments() if self.text[self.at : self.at + 1] == "(" else ()
        targets: list[Target] = []
        glued = False  # whether the next target may follow without a space
        while True:
            while found := self.match(_PLAIN):
                line, column = self.here()
                there = Place(line, column - len(found[1]))
                targets.append(Qubit(int(found[1]), place=there))
                glued = False
            spaced = self.space()
            if self.ended():
                break
            if self.text[self.at] == "*":
                targets.append(Star(place=self.here()))
                self.at += 1
                glued = True
                continue
            if not (spaced or glued):
                raise self.expected("a space")
            targets.append(self.target())
            glued = False
        return Operation(
            _names().get(word, word), tuple(targets), arguments, tag, results, place=place
        )

    # Parts of lines

    def tag(self) -> str:
        if self.text[self.at : self.at + 1] != "[":
            return ""
        found = self.match(re.compile(r"\[([^\]\r\n]*)\]"))
        if not found:  # Stim never comes to an end if this is the end of the text
            raise self.error("the tag that begins here has no ']' in this line")
        return found[1]

    def arguments(self) -> tuple[float | Splice, ...]:
        opened, values = self.here(), list[float | Splice]()
        self.at += 1
        while True:
            self.space()
            if self.text[self.at : self.at + 1] == "$":
                values.append(self.splice())
            elif found := self.match(_NUMBER):
                values.append(float(found[0]))
                if not math.isfinite(float(found[0])):
                    raise self.error("this number is too large", opened)
            else:
                values.append(0.0)  # as in Stim: (1,,2) is (1, 0, 2)
            if self.take(")"):
                return tuple(values)
            if not self.take(","):
                raise self.expected("a number, ',' or ')'")

    def target(self) -> Target:
        place = self.here()
        if found := self.match(_RECORD):
            return Record(self.integer(found[1], place), place=place)
        if found := self.match(_SWEEP):
            return Sweep(self.integer(found[1], place), place=place)
        inverted = self.text[self.at] == "!"
        self.at += inverted
        letter = self.match(_PAULI)
        pauli = letter[0].upper() if letter else ""
        if self.text[self.at : self.at + 1] == "$":
            return Qubit(self.splice(), pauli, inverted, place=place)
        if found := self.match(_DIGITS):
            return Qubit(self.integer(found[0], place), pauli, inverted, place=place)
        if inverted or pauli:
            raise self.expected("the number of a qubit")
        if re.compile(r"rec\b").match(self.text, self.at):
            raise self.error("a result is written rec[-1], rec[-2], ... : rec[-1] is the last one")
        if _SMALL.match(self.text, self.at):
            return Variable(self.indexed("a target"), place=place)
        raise self.expected("a qubit such as 3, a Pauli such as X3, a result, or a name")

    def checks(self) -> tuple[Record | Variable, ...]:
        found: list[Record | Variable] = []
        while not (found and self.ended()):
            self.space()
            place = self.here()
            if found and self.text[self.at - 1] not in " \t":
                raise self.expected("a space")
            if record := self.match(_RECORD):
                found.append(Record(self.integer(record[1], place), place=place))
            elif _SMALL.match(self.text, self.at):
                found.append(Variable(self.indexed("the name of a result"), place=place))
            else:
                raise self.expected("a result, such as rec[-1] or a name")
        return tuple(found)

    def splice(self) -> Splice:
        """A text in parentheses can have others inside."""
        place = self.here()
        self.at += 1
        if found := self.match(re.compile(r"\w+")):
            return Splice(found[0], place=place)
        start, depth = self.at + 1, 0
        for i in range(self.at, len(self.text)):
            c = self.text[i]
            depth += (c == "(") - (c == ")")
            if depth == 0 or c == "\n":
                break
        inside = self.text[start:i].strip() if self.text[self.at : self.at + 1] == "(" else ""
        if depth or not inside:
            raise self.error(
                "after $ stands a name or something in parentheses, as in $(w + 1)", place
            )
        self.at = i + 1
        return Splice(inside, place=place)

    def whole(self, what: str) -> Whole:
        self.space()
        place = self.here()
        if self.text[self.at : self.at + 1] == "$":
            return self.splice()
        found = self.match(_DIGITS)
        if not found:
            raise self.expected(what)
        return self.integer(found[0], place)

    def integer(self, digits: str, place: Place) -> int:
        digits = digits.lstrip("0") or "0"
        if len(digits) > 18:
            raise self.error("this number is too large", place)
        return int(digits)

    def word(self, what: str) -> str:
        self.space()
        found = self.match(_WORD)
        if not found:
            raise self.expected(what)
        return found[0]

    def name(self, what: str) -> str:
        self.space()
        place, word = self.here(), self.word(what)
        if _TAKEN.fullmatch(word):
            means = f"the Pauli operator {word.upper()}" if word[1:].isdigit() else "a bit"
            raise self.error(f"{word} cannot be a name: in Stim it means {means}", place)
        if word[0].isupper():
            raise self.error(f"a name begins with a small letter, and {word} does not", place)
        return word

    def indexed(self, what: str) -> str:
        """A name, with an index if there is one."""
        name = self.name(what)
        if self.text[self.at : self.at + 1] != "[":
            return name
        self.at += 1
        wanted = "the index of the name: a number, $i or $(i + 1)"
        if self.text[self.at : self.at + 1] in (" ", "\t"):
            raise self.expected(wanted)
        index = self.whole(wanted)
        if self.text[self.at : self.at + 1] != "]":
            raise self.expected("']' after the index")
        self.at += 1
        return f"{name}[{index}]"

    # Conditions

    def condition(self) -> Condition:
        """Bits with the same sign between all of them."""
        self.space()
        place, parts, sign = self.here(), [self.bit()], ""
        while True:
            self.space()
            there, new = self.here(), self.text[self.at : self.at + 1]
            if new not in ("^", "&", "|"):
                return Combined(sign, tuple(parts), place=place) if sign else parts[0]
            self.at += 1
            part = self.bit()
            if sign and new != sign:
                late = Combined(sign, (*parts[:-1], Combined(new, (parts[-1], part))))
                early = Combined(new, (Combined(sign, tuple(parts)), part))
                raise self.error(f"{sign} and {new} need parentheses: {late} or {early}", there)
            sign = new
            parts.append(part)

    def bit(self) -> Condition:
        self.space()
        place = self.here()
        if self.take("!"):
            return Not(self.nested(self.bit), place=place)
        if self.take("("):
            inside = self.nested(self.condition)
            self.need(")", "that closes the parenthesis")
            return inside
        if self.text[self.at : self.at + 1] == "$":
            return self.splice()
        if found := self.match(_RECORD):
            return Record(self.integer(found[1], place), place=place)
        if found := self.match(re.compile(r"[01](?!\w)")):
            return Bit(int(found[0]), place=place)
        if _SMALL.match(self.text, self.at):
            return Variable(self.indexed("a bit"), place=place)
        raise self.expected("a bit: a name, a result such as rec[-1], 0, 1, or '('")


# Values from the layer above


def unrolled(program: Program, value: Callable[[str, Mapping[str, Any]], Any]) -> Program:
    """The same program without ``FOR`` and ``$``.

    Args:
        program: From `parse`.
        value: Finds the value of a text of the layer above, given the values of the variables of all
            ``FOR`` around it. For ``FOR`` it returns the values one after the other. As a target,
            a list stands for several qubits.

    Raises:
        LanguageError: If a value is not of the kind that is needed at its place.
    """

    def get(splice: Splice, names: Mapping[str, Any], kind: type[T], what: str) -> T:
        return typed(value(splice.text, names), splice, kind, what)

    def typed(found: Any, splice: Splice, kind: type[T], what: str) -> T:
        try:
            result = kind(found)  # type: ignore[call-arg]
            if not isinstance(found, str) and (kind is float or result == found):
                return result
        except (TypeError, ValueError, OverflowError):
            pass
        raise LanguageError(f"{splice} must be {what}, not {found!r}", splice.place)

    def whole(number: Whole, names: Mapping[str, Any]) -> int:
        if not isinstance(number, Splice):
            return number
        found = get(number, names, int, "a whole number")
        if found < 0:
            raise LanguageError(f"{number} is {found}, but it cannot be negative", number.place)
        return found

    def named(name: str, names: Mapping[str, Any], place: Place) -> str:
        plain, bracket, index = name.partition("[$")
        if not bracket:
            return name
        text = index[1:-2] if index[0] == "(" else index[:-1]
        return f"{plain}[{whole(Splice(text, place=place), names)}]"

    def condition(of: Condition, names: Mapping[str, Any]) -> Condition:
        match of:
            case Variable():
                return replace(of, name=named(of.name, names, of.place))
            case Splice():
                return Bit(int(get(of, names, bool, "a bit, 0 or 1")), place=of.place)
            case Not():
                return replace(of, of=condition(of.of, names))
            case Combined():
                return replace(of, parts=tuple(condition(part, names) for part in of.parts))
        return of

    def targets(of: Iterable[Target], names: Mapping[str, Any]) -> Iterator[Target]:
        for target in of:
            if isinstance(target, Variable):
                yield replace(target, name=named(target.name, names, target.place))
                continue
            if not isinstance(target, Qubit) or not isinstance(target.number, Splice):
                yield target
                continue
            splice = target.number
            found = value(splice.text, names)
            for one in found if _many(found) else [found]:
                number = typed(one, splice, int, "the number of a qubit, or a list of them")
                if number < 0:
                    raise LanguageError(f"{splice} has the qubit {number}", splice.place)
                yield replace(target, number=number)

    def read(
        bits: Iterable[Record | Variable], names: Mapping[str, Any]
    ) -> tuple[Record | Variable, ...]:
        return tuple(
            replace(b, name=named(b.name, names, b.place)) if isinstance(b, Variable) else b
            for b in bits
        )

    def lines(body: Iterable[Line], names: Mapping[str, Any]) -> tuple[Line, ...]:
        found: list[Line] = []
        for line in body:
            if isinstance(line, (Operation, Decode, Call)):
                results = tuple(named(name, names, line.place) for name in line.results)
                line = replace(line, results=results)
            match line:
                case For():
                    over = value(line.over, names)
                    if not _many(over):
                        raise LanguageError(f"FOR needs several values, not {over!r}", line.place)
                    for one in over:
                        found += lines(line.body, {**names, line.name: one})
                    continue
                case Operation():
                    line = replace(
                        line,
                        targets=tuple(targets(line.targets, names)),
                        arguments=tuple(
                            get(a, names, float, "a number") if isinstance(a, Splice) else a
                            for a in line.arguments
                        ),
                    )
                case Repeat():
                    times = whole(line.times, names)
                    line = replace(line, times=times, body=lines(line.body, names))
                case While():
                    line = replace(
                        line,
                        condition=condition(line.condition, names),
                        most=whole(line.most, names),
                        body=lines(line.body, names),
                    )
                case If():
                    line = replace(
                        line,
                        branches=tuple(
                            (condition(c, names), lines(b, names)) for c, b in line.branches
                        ),
                        otherwise=None if line.otherwise is None else lines(line.otherwise, names),
                    )
                case Stop():
                    line = replace(line, condition=condition(line.condition, names))
                case Let():
                    name = named(line.name, names, line.place)
                    line = replace(line, name=name, value=condition(line.value, names))
                case Decode():
                    line = replace(line, bits=read(line.bits, names))
                case Call():
                    line = replace(line, bits=tuple(condition(b, names) for b in line.bits))
                case Syndrome():
                    line = replace(line, checks=read(line.checks, names))
            found.append(line)
        return tuple(found)

    return replace(program, lines=lines(program.lines, {}))


def _many(value: Any) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, str)
