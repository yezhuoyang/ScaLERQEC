"""From the tree of a program to commands on numbered qubits.

`meaning` goes once through a program. It gives numbers to the qubits and to the results, and makes the
lines of the derivation: a `Line` is one step as people read it, with its commands, and a `Fork` is an
``if``, whose branches have lines of their own.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, reduce
from itertools import pairwise
from operator import eq, ge, le, ne
from typing import Any as Anything
from typing import NamedTuple, TypeAlias, TypeGuard, cast

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Product,
    Range,
    Type,
    Typed,
    Unary,
    Within,
)
from ..language.reader import BARS
from ..language.source import LanguageError, Node, Place
from . import _algebra as algebra
from ._algebra import ANY, FALSE, TRUE, Assertion, Choice, Condition, Is, Not, Sum, Word, bits
from ._syntax import Bind, Def, Each, For, If, Match, Return, Step, Stop, While, things

MOST_STEPS = 200_000
LONGEST = 16  # registers with more qubits are printed qubit by qubit
COMPARED = {"=": eq, "≠": ne, "≤": le, "≥": ge}
WIDTH = "⟦n⟧"  # inside of a code: under this name, which nobody can write, is its number of qubits

X, Z = Word(x=1), Word(z=1)
Y = Word(1, 1, 1)
LETTERS = {"I": Word(), "X": X, "Y": Y, "Z": Z}


def at(p: Word, qubit: int) -> Word:
    """The operator `p` of the qubit 0, on another qubit."""
    return Word(p.a, p.x << qubit, p.z << qubit)


GATES: dict[str, Callable[..., tuple[Word, ...]]] = {
    "S": lambda a: (at(Z, a),),
    "S_DAG": lambda a: (at(-Z, a),),
    "SQRT_X": lambda a: (at(X, a),),
    "SQRT_X_DAG": lambda a: (at(-X, a),),
    "SQRT_Y": lambda a: (at(Y, a),),
    "SQRT_Y_DAG": lambda a: (at(-Y, a),),
    "H": lambda a: (at(Z, a), at(X, a), at(Z, a)),
    "C_XYZ": lambda a: (at(X, a), at(Z, a)),
    "C_ZYX": lambda a: (at(-Z, a), at(-X, a)),
    "CX": lambda a, b: _controlled(at(Z, a), at(X, b)),
    "CY": lambda a, b: _controlled(at(Z, a), at(Y, b)),
    "CZ": lambda a, b: _controlled(at(Z, a), at(Z, b)),
    "SWAP": lambda a, b: GATES["CX"](a, b) + GATES["CX"](b, a) + GATES["CX"](a, b),
}
"""Every gate as a product of rotations (1 − i p)/√2, the first one first. This table finds the lines of a
derivation. Lean has its own, which is proved."""
PAIRS = ("CX", "CY", "CZ", "SWAP")


def _controlled(p: Word, q: Word) -> tuple[Word, ...]:
    return p, q, -(p * q)


# Commands. Each has its number of results (`size`), and what has to hold before it.


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    size = 0

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        for p in reversed(GATES[self.name](*self.qubits)):
            after = algebra.rotated(p, after)
        return after


@dataclass(frozen=True)
class Pauli:
    """The Pauli operator as a gate, if the condition holds."""

    word: Word
    condition: Condition = TRUE
    size = 0

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        turned = algebra.each(
            after, lambda b: b if self.word.commutes(b.word) else replace(b, word=-b.word)
        )
        return algebra.branch(self.condition, turned, after)


@dataclass(frozen=True)
class Prepare:
    """The qubit becomes |0⟩. This has a result, which nobody sees."""

    qubit: int
    size = 1

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        after = Pauli(at(X, self.qubit), Sum(1 << first)).before(first + 1, after, tools)
        return Measure(at(Z, self.qubit)).before(first, after, tools)


@dataclass(frozen=True)
class Measure:
    word: Word
    size = 1

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        return algebra.measured(self.word, first, after, tools.names, tools.choice)


@dataclass(frozen=True)
class Abort:
    size = 0

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        return ANY


@dataclass(frozen=True)
class Decide:
    condition: Condition
    yes: tuple[Command, ...]
    no: tuple[Command, ...]

    @property
    def size(self) -> int:
        return max(size(self.yes), size(self.no))

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        branches = []
        for body, taken in ((self.yes, self.condition), (self.no, algebra.negated(self.condition))):
            wanted = algebra.taken(taken, after, tools.strict)
            wanted = algebra.without(wanted, first + size(body), first + self.size)
            branches.append(backwards(body, first, wanted, tools))
        return algebra.branch(self.condition, *branches)


@dataclass(frozen=True)
class Again:
    """The program itself, for the number before: here the proof uses that it is right."""

    size = 0  # nobody knows it, and nothing after it may depend on it

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        assert tools.again
        have, gives = tools.again
        if after in (gives, ANY):
            return have
        return algebra.Fail("the recursion does not give what is needed after it")


@dataclass(frozen=True)
class Tick:
    """The end of a time step. It does nothing to a state, so no proof has it: only the circuit."""

    size = 0
    parts: tuple[Command, ...] = ()

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        return after


@dataclass(frozen=True)
class Plus:
    """The qubit becomes |+⟩. In the circuit this is one operation, and in a proof it is |0⟩ and then H."""

    qubit: int
    size = 1

    @property
    def parts(self) -> tuple[Command, ...]:
        return Prepare(self.qubit), Gate("H", (self.qubit,))

    def before(self, first: int, after: Assertion, tools: Tools) -> Assertion:
        return backwards(self.parts, first, after, tools)


Command: TypeAlias = Gate | Pauli | Prepare | Measure | Abort | Decide | Again | Tick | Plus
"""The last two are only in circuits: `untimed` gives what a proof has for them."""


@dataclass(frozen=True)
class Tools:
    """How words are printed, and which of two right assertions to take before a measurement."""

    names: Callable[[Word], str]
    choice: Choice = lambda: False
    again: tuple[Assertion, Assertion] | None = None  # the specification that is proved
    strict: bool = False  # what `algebra.taken` does with a condition that is no sum
    given: Mapping[int, Assertion] = field(default_factory=dict)
    """What a person has written, by the `id` of a row: what holds before it. By that of all rows of a branch: after them."""


def size(body: Iterable[Command]) -> int:
    return sum(c.size for c in body)


def backwards(body: Sequence[Command], first: int, after: Assertion, tools: Tools) -> Assertion:
    last = first + size(body)
    for command in reversed(body):
        last -= command.size
        after = command.before(last, after, tools)
    return after


# Lines


@dataclass(frozen=True)
class Line(Node):
    """A step. `first` is the number of the first result that it can give."""

    text: str
    commands: tuple[Command, ...]
    first: int
    called: bool = False  # whether it is another program
    adds: int = 0  # what ``rounds ← rounds + 1`` adds to its counter

    @cached_property
    def qubits(self) -> int:
        """The qubits that it touches, as the bits of a number. −1 if it does more than gates and measurements."""
        found = 0
        for c in self.commands:
            if isinstance(c, Gate):
                found |= sum(1 << q for q in set(c.qubits))
            elif isinstance(c, Prepare):
                found |= 1 << c.qubit
            elif isinstance(c, Measure) or isinstance(c, Pauli) and c.condition == TRUE:
                found |= c.word.qubits
            else:
                return -1
        return found

    @cached_property
    def results(self) -> int:
        """The results that it can give, as the bits of a number."""
        return (1 << size(self.commands)) - 1 << self.first


@dataclass(frozen=True)
class Fork(Node):
    """An ``if``: the lines `yes` if the condition is true, and else the lines `no`. `first` is as for a line."""

    text: str
    condition: Condition
    yes: tuple[Row, ...]
    no: tuple[Row, ...]
    first: int


Row: TypeAlias = Line | Fork


class Places:
    """In which lines the qubits and the results are. A line that does more than gates and measurements is in all lists."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.rows = rows
        self.always, self.results = list[int](), dict[int, int]()
        self.qubits = defaultdict[int, list[int]](list)
        for i, row in enumerate(rows):
            if isinstance(row, Fork) or row.qubits < 0:
                self.always.append(i)
                continue
            for q in bits(row.qubits):
                self.qubits[q].append(i)
            self.results |= dict.fromkeys(bits(row.results), i)

    def last(self, end: int, after: Assertion) -> int:
        """The last line before number `end` that can change this assertion. −1 if there is none."""
        if not isinstance(after, Is):
            return end - 1
        lists = [self.always, *(self.qubits.get(q, ()) for q in bits(after.word.qubits))]
        found = [some[k - 1] for some in lists if (k := bisect_left(some, end))]
        found += [i for r in bits(after.sign) if (i := self.results.get(r, -1)) < end]
        return max(found, default=-1)


def commands(rows: Iterable[Row]) -> tuple[Command, ...]:
    found: list[Command] = []
    for row in rows:
        if isinstance(row, Line):
            found += row.commands
        else:
            found.append(Decide(row.condition, commands(row.yes), commands(row.no)))
    return tuple(found)


def untimed(rows: Iterable[Row]) -> Iterator[Row]:
    """The lines as a proof has them: with nothing about time."""

    def plain(body: Iterable[Command]) -> Iterator[Command]:
        for c in body:
            if isinstance(c, Decide):
                yield replace(c, yes=tuple(plain(c.yes)), no=tuple(plain(c.no)))
            elif isinstance(c, (Tick, Plus)):
                yield from c.parts
            else:
                yield c

    for row in rows:
        if isinstance(row, Fork):
            yield replace(row, yes=tuple(untimed(row.yes)), no=tuple(untimed(row.no)))
        elif row.commands != (Tick(),):
            yield replace(row, commands=tuple(plain(row.commands)))


# Values of names


class Qubits(tuple[int, ...]):
    """The numbers of some qubits."""


class Bits(tuple[Condition, ...]):
    """Several bits, ``s : 𝔹^n``. A table ``b : 𝔹^(n × m)`` has m `columns`, and row after row stands here."""

    columns: int

    def __new__(cls, bits: Iterable[Condition] = (), columns: int = 0) -> Bits:
        found = super().__new__(cls, bits)
        found.columns = columns
        return found


class Block(Qubits):
    """The qubits of a block of a code. What `code` is, `scalerqec.logicalq._code.Sheet` says.

    That something is a block says only what ``X̄(a)`` means. That the checks of `a` have the values of its type at the
    end is a part of the specification, and it is proved.

    Attributes:
        signs: What the type says about the checks: "" if they are 1, "?" if it says nothing, or the name of `bits`.
        bits: One bit for each check, which is ``(−1)^s[i]``.
    """

    code: Anything
    signs: str
    bits: Bits

    def __new__(
        cls, qubits: Iterable[int], code: Anything, signs: str = "", bits: Bits | None = None
    ) -> Block:
        """The block with these qubits, in the order of the code."""
        found = super().__new__(cls, qubits)
        found.code, found.signs, found.bits = code, signs, bits or Bits()
        return found

    def __getnewargs__(self) -> tuple[tuple[int, ...], Anything, str, Bits]:
        """For copies and pickles."""
        return tuple(self), self.code, self.signs, self.bits

    @property
    def known(self) -> bool | Bits:
        """What is known about the checks. Names do not matter."""
        return (
            self.bits if any(b != FALSE for b in self.bits) else bool(self.bits) or not self.signs
        )


@dataclass(frozen=True)
class Lost:
    """A name that cannot be used here, and why."""

    why: str


@dataclass(frozen=True)
class Open:
    """A number of the type ℕ without a value: the proof is for all of them."""


@dataclass(frozen=True)
class Count:
    """What a counter is, such as `rounds`: `always`, and `k` more for each (condition, k) in `more` whose condition holds.

    It is between `least` and `most`. Nothing in the program can depend on it.
    """

    always: int
    more: tuple[tuple[Condition, int], ...]
    least: int
    most: int

    def plus(self, k: int) -> Count:
        """After ``rounds ← rounds + k``."""
        return Count(self.always + k, self.more, self.least + k, self.most + k)

    def joined(self, condition: Condition, no: Count) -> Count:
        """After a decision, where this is the counter if the condition holds."""
        always, found = min(self.always, no.always), list[tuple[Condition, int]]()
        for taken, one in ((condition, self), (algebra.negated(condition), no)):
            found += [(taken, one.always - always)] * (one.always > always)
            found += [(algebra.both("∧", taken, c), k) for c, k in one.more]
        return Count(always, tuple(found), min(self.least, no.least), max(self.most, no.most))


Value: TypeAlias = int | Qubits | Bits | Lost | Open | Count | Condition


def signed(p: Word, sign: Condition) -> Assertion:
    """The operator ``(−1)^sign·p``."""
    return algebra.branch(sign, Is(-p), Is(p))


class Check(NamedTuple):
    """A check of a block that is returned. At the end it is 1, or ``(−1)^sign`` for a block such as ``q : Five[s]``."""

    name: str
    word: Word
    sign: Condition | None = None

    @property
    def after(self) -> Assertion:
        return signed(self.word, FALSE if self.sign is None else self.sign)


@dataclass
class Meaning:
    """A program for given numbers: its lines, and what its names stand for.

    Attributes:
        rows: The lines.
        begin: So many of them are not in the program: they measure the checks of the blocks that go in with a sign, such
            as ``q : Five[s]``. For a state with these checks this changes nothing.
        known: So many bits go in. They are the first results: those that are the signs of checks come last.
        timed: The same with the time steps, which are not in the proof.
        qubits: A name for every qubit.
        results: A name for every result of a measurement, or "" if it has none.
        inputs, outputs: What the names in the specification stand for, before and after.
        returned: The names and types of the results, without counters.
        counts: The counters that are returned, such as `rounds`.
        given: The checks of the blocks at the beginning that have the value 1, with their names.
        wanted: The checks of the blocks at the end. Their types say what values they have: first those that are 1.
        codes: The codes of these blocks.
        data: The qubits of all blocks that other programs take.
    """

    rows: tuple[Row, ...] = ()
    begin: int = 0
    known: int = 0
    timed: tuple[Row, ...] = ()
    qubits: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    inputs: dict[str, Value] = field(default_factory=dict)
    outputs: dict[str, Value] = field(default_factory=dict)
    returned: tuple[Typed, ...] = ()
    counts: dict[str, Count] = field(default_factory=dict)
    given: list[tuple[str, Word]] = field(default_factory=list)
    wanted: list[Check] = field(default_factory=list)
    codes: dict[str, Anything] = field(default_factory=dict)
    data: set[int] = field(default_factory=set)

    @property
    def own(self) -> tuple[Row, ...]:
        """The lines of the program itself. Its first measurement has the number `known`."""
        return self.rows[self.begin :]

    @property
    def free(self) -> int:
        """So many bits go in and are the sign of no check."""
        return self.known - self.begin

    @cached_property
    def group(self) -> algebra.Group:
        """The products of the checks at the beginning."""
        return algebra.Group(len(self.qubits), [p for _, p in self.given])

    @cached_property
    def _places(self) -> dict[int, Places]:
        return {}

    def places(self, rows: Sequence[Row]) -> Places:
        """In which of these lines the qubits and the results are. `rows` are all lines, or those of a branch."""
        if (found := self._places.get(id(rows))) is None:
            found = self._places[id(rows)] = Places(rows)
        return found

    def words(self, p: Word) -> str:
        """A Pauli operator as people read it."""
        minus = {0: "", 1: "i·", 2: "−", 3: "−i·"}[(p.a - (p.x & p.z).bit_count()) % 4]
        parts, done = [], 0
        for q in range(p.qubits.bit_length()):
            if (p.qubits & ~done) >> q & 1:
                name, register = self.register(q)
                some = p.qubits & sum(1 << r for r in register)
                if some.bit_count() > 1 and len(register) <= LONGEST:
                    parts.append(f"{''.join(p.letter(r) for r in register)}({name})")
                    done |= some
                else:
                    parts.append(f"{p.letter(q)}({self.qubits[q]})")
        return minus + ("·".join(parts) or "1")

    def register(self, qubit: int) -> tuple[str, list[int]]:
        """The name of the register that has this qubit, and all its qubits in their order."""
        name = self.qubits[qubit].split("[")[0]
        if name == self.qubits[qubit]:
            return name, [qubit]
        parts = {own: q for q, own in enumerate(self.qubits) if own.split("[")[0] == name}
        own = [parts.get(f"{name}[{i}]", -1) for i in range(len(parts))]
        return (name, own) if len(parts) > 1 and -1 not in own else (name, [qubit])

    def sum(self, of: int) -> str:
        names = [self.results[i] or f"result {i}" for i in range(of.bit_length()) if of >> i & 1]
        return " ⊕ ".join(names)

    def signed(self, p: Word, sign: int) -> str:
        if not sign:
            return self.words(p)
        s = self.sum(sign)
        power = f"(−1)^{f'({s})' if ' ' in s else s}"
        text = self.words(p)
        if text in ("1", "−1"):
            return text[:-1] + power
        return f"−{power}·{text[1:]}" if text[0] == "−" else f"{power}·{text}"

    def shown(self, a: Assertion) -> str:
        """An assertion as people read it."""
        if isinstance(a, algebra.Is):
            return self.signed(a.word, a.sign)
        never = []
        while isinstance(a, algebra.Cases) and ANY in (a.yes, a.no):
            never.append((a.of, f"{self.sum(a.of)} = {int(a.no == ANY)}"))
            a = a.yes if a.no == ANY else a.no
        if never and a != ANY:
            two = isinstance(a, algebra.Cases)
            text = f"({self.shown(a)})" if two else self.shown(a)
            return f"{text} where {', '.join(text for _, text in sorted(never))}"
        if isinstance(a, algebra.Cases):
            return f"if {self.sum(a.of)} then {self.shown(a.yes)} else {self.shown(a.no)}"
        return "anything" if a == ANY else "?"

    def when(self, e: Condition) -> str:
        """A condition."""
        if isinstance(e, Sum):
            return self.sum(e.of) or "0"
        if isinstance(e, algebra.Not):
            return "1" if e == TRUE else f"¬({self.when(e.of)})"
        return f"({self.when(e.left)}) {e.sign} ({self.when(e.right)})"

    @cached_property
    def longer(self) -> Meaning:
        """The same program, and each command of another program that it uses has a line of its own."""

        def line(c: Command, first: int, row: Line) -> Row:
            front, place = f"{row.text}: ", row.place
            if isinstance(c, Decide):
                yes, no = (tuple(lines(body, first, row)) for body in (c.yes, c.no))
                text = f"{front}if {self.when(c.condition)}"
                return Fork(text, c.condition, yes, no, first, place=place)
            if isinstance(c, Gate):
                text = f"{c.name}({', '.join(self.qubits[q] for q in c.qubits)})"
            elif isinstance(c, Prepare):
                text = f"{self.qubits[c.qubit]} ← |0⟩"
            elif isinstance(c, Measure):
                name = self.results[first]
                text = f"{name} ← " * bool(name) + f"M({self.words(c.word)})"
            elif isinstance(c, Pauli):
                sure = c.condition == TRUE
                text = self.words(c.word) + f" if {self.when(c.condition)}" * (not sure)
            else:
                text = "abort"
            return Line(front + text, (c,), first, place=place)

        def lines(body: Iterable[Command], first: int, row: Line) -> Iterator[Row]:
            for c in body:
                yield line(c, first, row)
                first += c.size

        def every(rows: Iterable[Row]) -> Iterator[Row]:
            for row in rows:
                if isinstance(row, Fork):
                    yield replace(row, yes=tuple(every(row.yes)), no=tuple(every(row.no)))
                elif row.called and len(row.commands) > 1:
                    yield from lines(row.commands, row.first, row)
                else:
                    yield row

        return replace(self, rows=tuple(every(self.rows)))

    def moved(self, to: Sequence[int], names: Sequence[str] | None = None) -> Meaning:
        """The same program on other qubits: qubit i is now `to[i]`. `names` are those of all qubits, if there are more of them."""

        def command(c: Command) -> Command:
            if isinstance(c, Gate):
                return replace(c, qubits=tuple(to[q] for q in c.qubits))
            if isinstance(c, (Prepare, Plus)):
                return replace(c, qubit=to[c.qubit])
            if isinstance(c, (Pauli, Measure)):
                return replace(c, word=placed(c.word, to))
            if isinstance(c, Decide):
                return replace(c, yes=tuple(map(command, c.yes)), no=tuple(map(command, c.no)))
            return c

        def row(r: Row) -> Row:
            if isinstance(r, Fork):
                return replace(r, yes=tuple(map(row, r.yes)), no=tuple(map(row, r.no)))
            return replace(r, commands=tuple(map(command, r.commands)))

        def value(v: Value) -> Value:
            if isinstance(v, Block):
                return Block([to[q] for q in v], v.code, v.signs, v.bits)
            return Qubits(to[q] for q in v) if isinstance(v, Qubits) else v

        own = [*(names or self.qubits)]
        for q, name in zip(to, self.qubits, strict=True):
            own[q] = name
        return replace(
            self,
            rows=tuple(map(row, self.rows)),
            timed=tuple(map(row, self.timed)),
            qubits=own,
            inputs={name: value(v) for name, v in self.inputs.items()},
            outputs={name: value(v) for name, v in self.outputs.items()},
            given=[(name, placed(p, to)) for name, p in self.given],
            wanted=[c._replace(word=placed(c.word, to)) for c in self.wanted],
            data={to[q] for q in self.data},
        )


def wrong(reason: str, node: Node) -> LanguageError:
    return LanguageError(reason, node.place)


# Expressions


def whole(e: Expression, names: Mapping[str, Value]) -> int:
    """The value of an expression that is a number."""
    if isinstance(e, Number):
        return int(e.value)
    if isinstance(e, Name):
        value = look(e, names)
        if isinstance(value, Open):
            raise wrong(f"{e} has no value here. Give it one, as in {e}=5", e)
        if isinstance(value, Count):
            raise _counts(e, value)
        if type(value) is not int:
            raise wrong(f"{e} is not a number", e)
        return value
    if isinstance(e, Unary) and e.sign == "−":
        return -whole(e.of, names)
    if isinstance(e, Apply) and (least := {"min": min, "max": max}.get(str(e.head))):
        return least(whole(a, names) for a in e.arguments)
    if isinstance(e, Binary) and e.sign in "+−·/%^":
        values = [whole(p, names) for p in e.parts]
        total = values[0]
        for v in values[1:]:
            if e.sign in "/%" and v == 0:
                raise wrong(f"{e} divides by 0", e)
            if e.sign == "/" and total % v:
                raise wrong(f"{e} is not a whole number", e)
            if e.sign == "^" and not (0 <= v <= 64 and abs(total) <= 1000):
                raise wrong(f"{e} is too large", e)
            total = {
                "+": lambda a, b: a + b,
                "−": lambda a, b: a - b,
                "·": lambda a, b: a * b,
                "/": lambda a, b: a // b,
                "%": lambda a, b: a % b,
                "^": lambda a, b: a**b,
            }[e.sign](total, v)
        return total
    raise wrong(f"{e} is not a number", e)


def _counts(e: Expression, value: Count) -> LanguageError:
    return wrong(
        f"{e} counts what the program does, so no step can depend on it. A line such as {value.least} ≤ {e} ≤ {value.most} "
        "belongs to the specification",
        e,
    )


def look(e: Name | Index, names: Mapping[str, Value]) -> Value:
    """What a name stands for."""
    if isinstance(e, Index):
        i, all_ = whole(e.at, names), names.get(str(e.of))
        own, j, columns = f"{e.of}[{i}]", None, all_.columns if isinstance(all_, Bits) else 0
        if e.then:
            j = whole(e.then, names)
            own = f"{e.of}[{i}, {j}]"
            if own not in names and not columns:
                all_ = names.get(f"{e.of}[{i}]")
        if own in names:
            value = names[own]
        elif isinstance(all_, Bits) and columns:
            rows = len(all_) // columns
            if not 0 <= i < rows or not 0 <= (j or 0) < columns:
                raise wrong(f"{e.of} has the parts [0, 0] to [{rows - 1}, {columns - 1}]", e)
            row = all_[i * columns : (i + 1) * columns]
            value = Bits(row) if j is None else row[j]
        elif isinstance(all_, (Qubits, Bits)):
            of, k = (e.of, i) if j is None else (f"{e.of}[{i}]", j)
            if not 0 <= k < len(all_):
                raise wrong(f"{of} has the parts 0 to {len(all_) - 1}, and no {k}", e)
            value = Qubits([all_[k]]) if isinstance(all_, Qubits) else all_[k]
        elif isinstance(all_, Lost):
            value = all_
        elif all_ is None and j is None and (one := _row(e.of.text, i, names)) is not None:
            value = one
        else:
            raise wrong(f"there is no {own} here", e)
    elif e.text in names:
        value = names[e.text]
        if isinstance(value, Qubits) and any(
            isinstance(v, Lost) and name.startswith(f"{e}[") for name, v in names.items()
        ):
            each = (names.get(f"{e}[{i}]") for i in range(len(value)))
            value = next((part for part in each if isinstance(part, Lost)), value)
    else:
        parts: list[Value] = []
        while (more := _row(e.text, len(parts), names)) is not None:
            parts.append(more)
        qubits = [q for p in parts if isinstance(p, Qubits) for q in p]
        bits = [p for p in parts if is_bit(p)]
        if not parts:
            raise wrong(f"there is no {e} here", e)
        if lost := [p for p in parts if isinstance(p, Lost)]:
            value = lost[0]
        elif qubits and not all(isinstance(p, Qubits) for p in parts):
            raise wrong(f"{e} has qubits and bits", e)
        elif table := [p for p in parts if isinstance(p, Bits)]:
            if len({len(p) for p in table}) > 1 or len(table) < len(parts):
                raise wrong(f"the rows of {e} have different lengths", e)
            value = Bits((b for row in table for b in row), len(table[0]))
        else:
            value = Qubits(qubits) if qubits else Bits(bits)
    if isinstance(value, Lost):
        raise wrong(f"{e} cannot be used here: {value.why}", e)
    return value


def _row(name: str, i: int, names: Mapping[str, Value]) -> Value | None:
    """The part i of a list that was made part by part. It can be a list, too."""
    if (own := names.get(part_name(name, i))) is not None:
        return own
    found: list[Condition] = []
    while (one := names.get(f"{name}[{i}, {len(found)}]")) is not None:
        if not is_bit(one):
            return one if isinstance(one, Lost) else None
        found.append(one)
    return Bits(found) if found else None


def part_name(name: str, i: int, value: Value | None = None) -> str:
    """The name of a part of this value: ``s[2]``, or ``b[0, 2]`` for a part of a table or of its row ``b[0]``."""
    if isinstance(value, Bits) and value.columns:
        return f"{name}[{i // value.columns}, {i % value.columns}]"
    return f"{name[:-1]}, {i}]" if name.endswith("]") else f"{name}[{i}]"


def is_bit(value: Value | None) -> TypeGuard[Condition]:
    return isinstance(value, (Sum, Not, algebra.Both))


def bit(e: Expression, names: Mapping[str, Value]) -> Condition:
    """The value of an expression that is a bit."""
    if isinstance(e, Number) and e.value in (0, 1):
        return TRUE if e.value else FALSE
    if isinstance(e, (Name, Index)):
        value = look(e, names)
        if isinstance(value, Bits) and len(value) == 1:
            return value[0]
        if isinstance(value, Count):
            raise _counts(e, value)
        if not is_bit(value):
            raise wrong(f"{e} is not a bit", e)
        return value
    if isinstance(e, Within):
        raise wrong(f"{e} can stand only in a step. Give it a name there, such as b ← {e}", e)
    if isinstance(e, Unary) and e.sign == "¬":
        return algebra.negated(bit(e.of, names))
    if isinstance(e, Binary) and e.sign in "∧∨⊕":
        parts = [bit(p, names) for p in e.parts]
        total = parts[0]
        for p in parts[1:]:
            total = algebra.xor(total, p) if e.sign == "⊕" else algebra.both(e.sign, total, p)
        return total
    if isinstance(e, Binary) and e.sign in COMPARED:
        if e.sign == "≠" and len(e.parts) > 2:
            raise wrong(f"{e} can be read in two ways", e)
        if e.sign in "=≠" and any(rows := [_register(p, names) for p in e.parts]):
            if len({len(row) for row in rows}) > 1:
                raise wrong(f"{e} compares lists of bits with different lengths", e)
            different = [reduce(either, map(algebra.xor, a, b)) for a, b in pairwise(rows)]
            return different[0] if e.sign == "≠" else reduce(both, map(algebra.negated, different))
        if e.sign not in "≤≥" and any(measured(p, names) for p in e.parts):
            bits = [bit(p, names) for p in e.parts]
            other = [algebra.xor(a, b) for a, b in pairwise(bits)]
            return other[0] if e.sign == "≠" else reduce(both, map(algebra.negated, other))
        values = [whole(p, names) for p in e.parts]
        return TRUE if all(map(COMPARED[e.sign], values, values[1:])) else FALSE
    raise wrong(f"{e} is not a bit", e)


def with_codes(
    e: Expression, names: Mapping[str, Value], sheet: Callable[[Type], Anything]
) -> Condition:
    """The value of a bit with parts such as ``Surface(3).Z̄(m)``. What the code is, `sheet` knows, or it is None."""
    own = dict(names)

    def plain(part: Expression) -> Expression:
        if isinstance(part, Within):
            own[str(part)] = _within(part, names, sheet(part.code))
            return Name(str(part), place=part.place)
        if isinstance(part, Unary):
            return replace(part, of=plain(part.of))
        if isinstance(part, Binary):
            return replace(part, parts=tuple(map(plain, part.parts)))
        return part

    return bit(plain(e), own)


def _within(e: Within, names: Mapping[str, Value], code: Anything) -> Condition:
    """The value of an operator of a code, if m has the result of each of its qubits: the sum of the results of the qubits
    where the operator is not 1.
    """
    of = e.of.arguments[0]
    value = look(of, names) if isinstance(of, (Name, Index)) else None
    if code is None:
        raise wrong(f"{e.code} is no code", e)
    if not isinstance(value, Bits) or len(value) != code.n:
        raise wrong(f"{e.of} needs {code.n} bits, one for each qubit of {e.code}", e)
    block = Apply(e.of.head, (Name(str(of)), *e.of.arguments[1:]), place=e.place)
    word, _ = pauli(block, {**names, str(of): Block(range(code.n), code)})
    if word.x and word.z and word.x != word.z:
        raise wrong(
            f"{e.of.head} has different letters, and one kind of measurement does not show its value",
            e,
        )
    total: Condition = FALSE
    for q, b in enumerate(value):
        total = algebra.xor(total, b) if word.qubits >> q & 1 else total
    return total if word == algebra.plain(word) else algebra.negated(total)


def _register(e: Expression, names: Mapping[str, Value]) -> Bits:
    """The bits of a list with this name. None if it is something else."""
    value = look(e, names) if isinstance(e, (Name, Index)) else None
    return value if isinstance(value, Bits) and len(value) > 1 else Bits()


def either(left: Condition, right: Condition) -> Condition:
    return algebra.both("∨", left, right)


def both(left: Condition, right: Condition) -> Condition:
    return algebra.both("∧", left, right)


def measured(e: Expression, names: Mapping[str, Value]) -> bool:
    """Whether this is a bit, and not a number."""
    if isinstance(e, (Name, Index)):
        return not isinstance(value := look(e, names), (int, Open)) and not isinstance(
            value, Qubits
        )
    return isinstance(e, (Unary, Binary)) and e.sign in {"¬", "∧", "∨", "⊕", *COMPARED}


def some_qubits(arguments: Iterable[Expression], names: Mapping[str, Value]) -> list[int]:
    found: list[int] = []
    for e in arguments:
        value = look(e, names) if isinstance(e, (Name, Index)) else None
        if not isinstance(value, Qubits):
            raise wrong(f"{e} is not a qubit", e)
        if set(value) & set(found):
            raise wrong(f"{e} is there twice", e)
        found += value
    return found


def pauli(e: Expression, names: Mapping[str, Value]) -> tuple[Word, Condition]:
    """The value of an expression that is a Pauli operator, with a sign that can depend on results."""
    if isinstance(e, Number) and e.value == 1:
        return Word(), FALSE
    if isinstance(e, Unary) and e.sign == "−":
        word, sign = pauli(e.of, names)
        return -word, sign
    if isinstance(e, Binary) and e.sign == "·":
        word, sign = Word(), FALSE
        for part in e.parts:
            w, s = pauli(part, names)
            word, sign = word * w, algebra.xor(sign, s)
        return word, sign
    if isinstance(e, Binary) and e.sign == "^" and e.parts[0] == Unary("−", Number(1)):
        sign = bit(Binary("^", e.parts[1:]) if len(e.parts) > 2 else e.parts[1], names)
        return (-Word(), FALSE) if sign == TRUE else (Word(), sign)
    if isinstance(e, Product):
        word, sign = Word(), FALSE
        for i in span(e.over, names):
            w, s = pauli(e.of, {**names, e.over.name: i})
            word, sign = word * w, algebra.xor(sign, s)
        return word, sign
    if WIDTH in names and isinstance(e, (Name, Index)):
        return in_code(e, names), FALSE
    if isinstance(e, Apply) and (
        bar := e.head.of if isinstance(e.head, Index) else e.head
    ).text in (
        *BARS,
        "S",
    ):
        return of_block(e, bar.text, names), FALSE
    if isinstance(e, Apply) and is_pauli(e):
        letters, qubits = str(e.head), some_qubits(e.arguments, names)
        if len(letters) != len(qubits):
            raise wrong(
                f"{letters} is for {len(letters)} qubit{'s' * (len(letters) > 1)}, and "
                f"{len(qubits)} {'are' if len(qubits) > 1 else 'is'} given",
                e,
            )
        word = Word()
        for letter, q in zip(letters, qubits):
            word *= at(LETTERS[letter], q)
        return word, FALSE
    if isinstance(e, Within):
        raise wrong(f"{e} is a sum of measured bits. For a block of {e.code} write {e.of}", e)
    raise wrong(f"{e} is not a Pauli operator", e)


def _one_number(e: Name | Index) -> None:
    if isinstance(e, Index) and e.then:
        raise wrong(f"{e.of}[i] has one number, not two", e)


def in_code(e: Name | Index, names: Mapping[str, Value]) -> Word:
    """``XZZXI``, or ``X[3]``: an operator on the numbered qubits of a code."""
    n = names[WIDTH]
    assert isinstance(n, int)
    _one_number(e)
    if isinstance(e, Index):
        q = whole(e.at, names)
        if e.of.text not in LETTERS:
            raise wrong(f"{e.of} is not X, Y or Z", e)
        if not 0 <= q < n:
            raise wrong(f"the code has the qubits 0 to {n - 1}, and no {q}", e)
        return at(LETTERS[e.of.text], q)
    if set(e.text) - set(LETTERS):
        raise wrong(f"{e} is not a Pauli operator", e)
    if len(e.text) != n:
        raise wrong(f"{e} has {len(e.text)} letters, and the code has {n} qubits", e)
    word = Word()
    for q, letter in enumerate(e.text):
        word *= at(LETTERS[letter], q)
    return word


def of_block(e: Apply, name: str, names: Mapping[str, Value]) -> Word:
    """``X̄(a)``, ``Z̄[1](a)`` or ``S[2](a)`` for a block `a` of a code."""
    block = look(e.arguments[0], names) if isinstance(e.arguments[0], (Name, Index)) else None
    if len(e.arguments) != 1 or not isinstance(block, Block):
        raise wrong(f"{e.head} is an operator of one block of a code", e)
    code = block.code
    _one_number(e.head)
    rows = {"X̄": code.X, "Z̄": code.Z, "Ȳ": code.X, "S": code.checks}[name]
    if isinstance(e.head, Index):
        i = whole(e.head.at, names)
    elif name == "S":
        raise wrong("S is a gate, and the checks of a block are S[0](a), S[1](a), ...", e)
    elif len(rows) == 1:
        i = 0
    else:
        raise wrong(f"{e.arguments[0]} has {len(rows)} logical qubits, so write {name}[0]", e)
    if not 0 <= i < len(rows):
        raise wrong(f"there is no {name}[{i}]: the last one is {name}[{len(rows) - 1}]", e)
    word = rows[i] if name != "Ȳ" else (code.X[i] * code.Z[i]).times(1)
    return placed(word, block)


def placed(p: Word, qubits: Sequence[int]) -> Word:
    """An operator of a code on the qubits of a block."""
    x, z = (sum(1 << qubits[i] for i in bits(part)) for part in (p.x, p.z))
    return Word(p.a, x, z)


def operators(made: Meaning, names: Mapping[str, Value]) -> list[tuple[str, Word]]:
    """X and Z of every qubit, and X̄ and Z̄ of every logical qubit of the blocks: in turn one of each."""
    found: list[tuple[str, Word]] = []
    for name, value in names.items():
        if isinstance(value, Block):
            code = value.code
            for i, (x, z) in enumerate(zip(code.X, code.Z)):
                index = f"[{i}]" if code.k > 1 else ""
                found.append((f"X̄{index}({name})", placed(x, value)))
                found.append((f"Z̄{index}({name})", placed(z, value)))
        elif isinstance(value, Qubits):
            for i, q in enumerate(value):
                own = f"{name}[{i}]" if len(value) > 1 else name
                found += [(f"X({own})", at(X, q)), (f"Z({own})", at(Z, q))]
    return found


def is_pauli(e: Expression) -> bool:
    return isinstance(e, Apply) and isinstance(e.head, Name) and not set(e.head.text) - set("IXYZ")


def span(over: Range, names: Mapping[str, Value]) -> list[int]:
    """The numbers in a range."""
    a, b = whole(over.first, names), whole(over.last, names)
    if b - a >= MOST_STEPS:
        raise wrong(f"{b - a + 1} turns are too many", over)
    some = []
    for i in range(a, b + 1):
        holds = TRUE if over.where is None else bit(over.where, {**names, over.name: i})
        if holds not in (TRUE, FALSE):
            raise wrong(f"{over.where} is not only about numbers", over)
        if holds == TRUE:
            some.append(i)
    return some


def choices(over: Sequence[Range], names: Mapping[str, Value]) -> Iterator[dict[str, Value]]:
    """The names, with the values of these variables. The last one goes fastest."""
    if not over:
        yield dict(names)
        return
    for i in span(over[0], names):
        yield from choices(over[1:], {**names, over[0].name: i})


def settled(e: Expression, names: Mapping[str, Value]) -> Expression:
    """The expression with numbers in the place of their names, as it is printed in a derivation."""
    if isinstance(e, Name):
        value = names.get(e.text)
        return Number(value) if type(value) is int else e
    if isinstance(e, Index):
        return Index(e.of, Number(whole(e.at, names)), e.then and Number(whole(e.then, names)))
    if isinstance(e, Apply):
        head = e.head
        if isinstance(head, Index):
            head = replace(head, at=Number(whole(head.at, names)))
        return Apply(head, tuple(settled(a, names) for a in e.arguments))
    if isinstance(e, Within):
        numbers = tuple(settled(a, names) for a in e.code.arguments)
        of = settled(e.of, names)
        assert isinstance(of, Apply)
        return Within(replace(e.code, arguments=numbers), of)
    if isinstance(e, Product):
        parts = [settled(e.of, {**names, e.over.name: i}) for i in span(e.over, names)]
        return Binary("·", tuple(parts)) if len(parts) > 1 else parts[0] if parts else Number(1)
    if isinstance(e, Unary):
        return Unary(e.sign, settled(e.of, names))
    if isinstance(e, Binary):
        parts = [settled(p, names) for p in e.parts]
        done = Binary(e.sign, tuple(parts))
        if e.sign in "+−·/%" and all(isinstance(p, Number) for p in parts):
            return Number(whole(done, {}))
        if e.sign in COMPARED and all(isinstance(p, Number) for p in parts):
            return Number(int(bit(done, {}) == TRUE))
        return done
    return e


# Programs


def columns(t: Type, names: Mapping[str, Value]) -> int:
    """The number of columns of a table ``𝔹^(n × m)``, or 0 if the type is no table."""
    if t.columns is None:
        return 0
    n = whole(t.columns, names)
    if t.name != "𝔹" or n < 1:
        raise wrong(f"{t} is not a type" if t.name != "𝔹" else f"{t} has {n} columns", t)
    return n


def _ends(body: Sequence[Command]) -> dict[int, int]:
    """For each qubit, how many ticks come after its last operation, and one more if this is a measurement."""
    found, ticks = dict[int, int](), 0
    for c in reversed(body):
        if isinstance(c, Tick):
            ticks += 1
        for q in _touched(c):
            found.setdefault(q, ticks + isinstance(c, Measure))
    return found


def _touched(c: Command) -> Iterator[int]:
    if isinstance(c, Gate):
        yield from c.qubits
    elif isinstance(c, (Prepare, Plus)):
        yield c.qubit
    elif isinstance(c, (Pauli, Measure)):
        yield from bits(c.word.qubits)
    elif isinstance(c, Decide):
        for inner in (*c.yes, *c.no):
            yield from _touched(inner)


class _Builder:
    """Makes the lines of one program."""

    def __init__(self, library: Mapping[str, Anything]) -> None:
        self.library = library  # programs and codes that can be used
        self.made = Meaning()
        self.steps = 0
        self.again: Def | None = None  # its recursion is not unrolled
        self.ticks = 0  # the time step
        self.deciding = 0  # how many decisions we are in
        self.counters: frozenset[str] = frozenset()  # the names of the numbers that it counts with
        self.own: list[int] = []  # the qubits that this program has made
        # The qubits that a program has left behind, with the first time step in which they are free.
        self.left: dict[str, list[tuple[int, int]]] = {}

    # Names

    def fresh(self, name: str, where: Node) -> str:
        """Refuses a name that has a meaning already."""
        taken = name in self.library or name in GATES or name == "M" or not set(name) - set("IXYZ")
        if taken or name in BARS:
            raise wrong(f"{name} has a meaning already, so it cannot be a new name", where)
        return name

    def kind(self, t: Type, names: Mapping[str, Value]) -> tuple[int, Anything]:
        """How many qubits or bits a type has, and which code it is, or None."""
        if t.name in ("𝒬", "𝔹"):
            n = (whole(t.size, names) if t.size else 1) * (columns(t, names) or 1)
            if t.arguments or t.signs or not 0 < n <= MOST_STEPS:
                bad = t.arguments or t.signs
                raise wrong(f"{t} is not a type" if bad else f"{t} has {n} parts", t)
            return n, None
        code = self.library.get(t.name)
        if code is None or not is_code(code):
            raise wrong(
                f"{t.name} is not a type. To use a code of another text: program(…, {t.name}=…)", t
            )
        if t.size:
            raise wrong(f"several blocks have several names, as in 'a b : {t.name}'", t)
        numbers = [whole(a, names) for a in t.arguments]
        if len(numbers) != len(code.missing) or min(numbers, default=0) < 0:
            open_ = ", ".join(code.missing)
            raise wrong(f"{t} should be {t.name}{f'({open_})' if open_ else ''}", t)
        name = str(Type(t.name, None, tuple(map(Number, numbers))))
        if name not in self.made.codes:
            self.made.codes[name] = code(*numbers) if numbers else code
        sheet = self.made.codes[name].sheet
        if sheet.wrong:
            line = f"{sheet.line}: " if sheet.line else ""
            raise wrong(f"{name} is not a code. {line}{sheet.wrong}", t)
        return sheet.n, sheet

    def new(self, name: str) -> int:
        """A new qubit. If a program is called again, its ancillas are the same qubits, unless they still have a gate in
        this time step. A qubit can be measured and prepared again in the same step.
        """
        left = self.left.get(name, [])
        if left and left[0][1] <= self.ticks and not self.deciding:
            self.own.append(left.pop(0)[0])
        else:
            self.own.append(len(self.made.qubits))
            self.made.qubits.append(name)
        return self.own[-1]

    # Steps

    def body(
        self, steps: Iterable[Step], names: dict[str, Value], first: int, inside: str
    ) -> tuple[Row, ...]:
        """The lines of some steps, which can use `names` and add to them."""
        rows: list[Row] = []
        for step in steps:
            self.steps += 1
            if self.steps > MOST_STEPS:
                raise wrong(f"the program has more than {MOST_STEPS} steps", step)
            for row in self.step(step, names, first, inside):
                rows.append(row)
                first += size(commands([row]))
        return tuple(rows)

    def results(self, first: int, number: int, name: str) -> None:
        """Names for the next results. In two branches the same number can have two names."""
        have = self.made.results
        have += [""] * (first + number - len(have))
        for i in range(first, first + number):
            if name and name not in have[i].split("/"):
                have[i] = f"{have[i]}/{name}" if have[i] else name

    def step(self, step: Step, names: dict[str, Value], first: int, inside: str) -> Iterable[Row]:
        place = step.place
        if isinstance(step, For):
            yield from self.loop(step.over, step.body, names, first, inside)
        elif isinstance(step, If):
            condition = self.bit(step.condition, names)
            if condition in (
                TRUE,
                FALSE,
            ):  # it is about numbers, so only one block is a part of the program
                yield from self.body(
                    step.yes if condition == TRUE else step.no, names, first, inside
                )
                return
            text = f"if {settled(step.condition, names)}"
            yes, no = dict(names), dict(names)
            self.deciding += 1
            made = self.body(step.yes, yes, first, inside), self.body(step.no, no, first, inside)
            self.deciding -= 1
            names.clear()
            names.update(self.joined(condition, yes, no, step.condition))
            yield Fork(text, condition, made[0], made[1], first, place=place)
        elif isinstance(step, While):
            if (most := whole(step.most, names)) < 1:
                raise wrong(f"this loop runs at most {most} times. Give it 1 or more", step.most)
            yield from self.turns(step, most, names, first, inside)
        elif isinstance(step, Match):
            n = names.get(step.of)
            if isinstance(n, Open):
                raise wrong("recursion has to be the only step of its program", step)
            if type(n) is not int:
                raise wrong(f"{step.of} is not a number", step)
            if n < 0:
                raise wrong(f"{step.of} is {n}, and there are cases for 0, 1, 2, ... only", step)
            if n:
                names[step.of] = n - 1
            yield from self.body(step.more if n else step.zero, names, first, inside)
            names[step.of] = n
        elif isinstance(step, Stop):
            does: dict[str, tuple[Command, ...]] = {"abort": (Abort(),), "tick": (Tick(),)}
            self.ticks += step.word == "tick" and not self.deciding
            yield Line(step.word, does.get(step.word, ()), first, place=place)
        elif isinstance(step, Return):
            raise wrong("return stands at the end of the program, not in a block", step)
        elif isinstance(step, Bind):
            if not isinstance(step.value, tuple):
                yield self.bind(step.names, step.value, place, names, first, inside)
                return
            for name, value in self.each(step.names, step.value, names, place):
                yield (row := self.bind((name,), value, value.place, names, first, inside))
                first += size(row.commands)
        else:
            what = self.do(step.what, names, first, inside)
            text, called = str(settled(step.what, names)), self.called(step.what)
            yield Line(text, what, first, called is not None, place=place)

    def turns(
        self, step: While, left: int, names: dict[str, Value], first: int, inside: str
    ) -> tuple[Row, ...]:
        """The next turn of a loop and those after it, `left` at most: ``if`` inside of ``if``."""
        condition = self.bit(step.condition, names)
        if condition == FALSE:
            return ()
        text, inner = f"while {settled(step.condition, names)}", names
        if condition != TRUE:
            inner = dict(names)
            self.deciding += 1
        if left:
            rows = self.body(step.body, inner, first, inside)
            rows += self.turns(step, left - 1, inner, first + size(commands(rows)), inside)
        else:  # the limit
            stop = Line("abort", (Abort(),), first, place=step.place)
            rows, text = (stop,) * (step.then == "discard"), f"if {settled(step.condition, names)}"
        if condition == TRUE:
            return rows
        self.deciding -= 1
        after = self.joined(condition, inner, dict(names), step.condition)
        names.clear()
        names.update(after)
        return (Fork(text, condition, rows, (), first, place=step.place),) if rows else ()

    def loop(
        self, over: Sequence[Range], body: tuple[Step, ...], names: dict[str, Value], first: int, inside: str
    ) -> Iterable[Row]:  # fmt: skip
        """The steps for all values. What they give is there afterwards, but not the variables."""
        if not over:
            yield from self.body(body, names, first, inside)
            return
        name = self.fresh(over[0].name, over[0])
        for i in span(over[0], names):
            before = names.get(name)
            names[name] = i
            for row in self.loop(over[1:], body, names, first, inside):
                first += size(commands([row]))
                yield row
            if before is None:
                del names[name]
            else:
                names[name] = before

    def each(
        self, targets: Sequence[Name | Index], given: Iterable[Each], names: dict[str, Value], place: Place
    ) -> Iterable[tuple[Index, Expression]]:  # fmt: skip
        """``s ← ⟨M(P), M(Q)⟩`` as steps ``s[0] ← M(P)``, ``s[1] ← M(Q)``."""
        if len(targets) != 1 or isinstance(targets[0], Index):
            raise LanguageError(
                "a list has one name, such as s, and its parts are s[0], s[1], ...", place
            )
        name = targets[0].text
        if name in names or _row(name, 0, names) is not None:
            raise LanguageError(f"{name} is there already", place)
        for e in given:
            for r in e.over:
                self.fresh(r.name, r)
        every = [
            replace(settled(e.of, own), place=e.place)
            for e in given
            for own in choices(e.over, names)
        ]
        for i, value in enumerate(every):
            yield Index(Name(name), Number(i)), value

    def joined(
        self, condition: Condition, yes: dict[str, Value], no: dict[str, Value], where: Expression
    ) -> dict[str, Value]:
        """The names after a decision."""
        found: dict[str, Value] = {}
        for name in [*yes, *(n for n in no if n not in yes)]:
            a, b = yes.get(name), no.get(name)
            if a is not None and type(a) is type(b) and a == b and _kind(a) == _kind(b):
                found[name] = a
            elif a is None or b is None:
                found[name] = Lost(f"only one branch of 'if {where}' gives it a value")
            elif is_bit(a) and is_bit(b):
                found[name] = algebra.choose(condition, a, b)
            elif isinstance(a, Bits) and isinstance(b, Bits) and _shape(a) == _shape(b):
                each = (algebra.choose(condition, x, y) for x, y in zip(a, b))
                found[name] = Bits(each, a.columns)
            elif isinstance(a, Count) and isinstance(b, Count):
                found[name] = a.joined(condition, b)
            else:
                lost = [v for v in (a, b) if isinstance(v, Lost)]
                found[name] = (
                    lost[0]
                    if lost
                    else Lost(f"it is something else in each branch of 'if {where}'")
                )
        return found

    def bind(
        self, given: Sequence[Name | Index], value: Expression | str, place: Place,
        names: dict[str, Value], first: int, inside: str,
    ) -> Line:  # fmt: skip
        """A new name, or several: a qubit, a result, a bit, or what a program returns."""
        targets, taken = [], set[str]()
        call = None if isinstance(value, str) else self.called(value)
        if call is not None:
            taken = set(map(str, call.arguments))
        for t in given:
            self.fresh(t.of.text if isinstance(t, Index) else t.text, t)
            targets.append(str(settled(t, names)) if isinstance(t, Index) else t.text)
            if isinstance(t, Index) and t.of.text in names and not isinstance(value, str):
                raise wrong(f"{t.of} is one thing already, and {targets[-1]} is a new one", t)
            row = targets[-1].split(",")[0] + "]"
            if isinstance(t, Index) and t.then and row in names:
                raise wrong(f"{row} is one thing already, and {targets[-1]} is a new one", t)
            there = None if targets[-1] in taken else _row(targets[-1], 0, names)
            if there is not None:
                own = part_name(targets[-1], 0, there)
                raise wrong(f"{targets[-1]} has parts already, such as {own}", t)
        if len(set(targets)) != len(targets):
            raise LanguageError("two of the names are the same", place)
        text = f"{', '.join(targets)} ← "
        if isinstance(value, str):
            if len(targets) != 1:
                raise LanguageError(f"{value} is one qubit, so it has one name", place)
            name, (target,) = targets[0], given
            whole_ = names.get(target.of.text if isinstance(target, Index) else name)
            old = Qubits()  # the qubit with this name, which can be used again
            there = name in names or isinstance(target, Index) and whole_ is not None
            if there and not isinstance(names.get(name), Lost):
                value_ = look(target, names)
                if not isinstance(value_, Qubits) or len(value_) != 1:
                    raise LanguageError(f"{name} is not a qubit", place)
                old = value_
            qubit = old[0] if old else self.new(inside + name)
            made: list[Command] = [Plus(qubit) if value == "|+⟩" else Prepare(qubit)]
            if value in ("|1⟩", "|−⟩"):
                made.append(Pauli(at(X, qubit)))
            if value == "|−⟩":
                made.append(Gate("H", (qubit,)))
            self.results(first, 1, "")
            if not (old and isinstance(whole_, Qubits)):
                names[name] = Qubits([qubit])
            return Line(text + value, tuple(made), first, place=place)
        if isinstance(value, Apply) and str(value.head) == "M":
            if len(targets) != 1:
                raise LanguageError("a measurement has one result", place)
            made = [self.measurement(value, names)]
            self.results(first, 1, inside + targets[0])
            names[targets[0]] = Sum(1 << first)
        elif call is not None:
            body, returned = self.call(call, names, first, inside)
            if len(returned) != len(targets):
                raise LanguageError(f"{call.head} returns {things(len(returned))}", place)
            text += str(settled(value, names))
            for name, part in zip(targets, returned):
                names[name] = part
                self.renamed(part, inside + name, f"{inside}{call.head}.")
            return Line(text, body, first, True, place=place)
        else:
            if len(targets) != 1:
                raise LanguageError("a bit has one name", place)
            made = []
            if targets[0] in self.counters:
                adds = self.count(targets[0], value, names)
                return Line(text + str(settled(value, names)), (), first, adds=adds, place=place)
            old_name = str(settled(value, names))
            moved = names.get(old_name)
            if isinstance(moved, Qubits) and len(moved) == 1:  # a qubit gets another name
                if isinstance(names.get(targets[0]), Qubits):
                    raise wrong(f"{targets[0]} is a qubit already", given[0])
                names[old_name] = Lost(f"it is {targets[0]} now")
                names[targets[0]] = moved
            elif isinstance(value, (Name, Index)) and isinstance(look(value, names), Qubits):
                raise wrong(
                    f"{value} cannot get another name: only one qubit with a name of its own can, such as b",
                    value,
                )
            elif isinstance(given[0], Name) and (bits := _register(value, names)):
                text += old_name
                for one in [n for n in names if n.startswith(f"{targets[0]}[")]:
                    del names[one]
                names[targets[0]] = bits
                return Line(text, (), first, place=place)
            else:
                names[targets[0]] = self.bit(value, names)
        text += str(settled(value, names))
        return Line(text, tuple(made), first, place=place)

    def count(self, name: str, value: Expression, names: dict[str, Value]) -> int:
        """``rounds ← 0``, or ``rounds ← rounds + 1``. Gives back what is added."""
        have = names.get(name)
        if isinstance(have, Lost):
            raise wrong(f"{name} cannot be used here: {have.why}", value)
        if isinstance(have, Count):
            of = value.parts if isinstance(value, Binary) and value.sign == "+" else ()
            if len(of) != 2 or of[0] != Name(name) or (more := whole(of[1], names)) < 0:
                raise wrong(
                    f"{name} counts, so its next step can only be {name} ← {name} + 1", value
                )
            names[name] = have.plus(more)
            return more
        if have is not None or (start := whole(value, names)) < 0:
            raise wrong(f"{name} counts, so it begins with {name} ← 0", value)
        names[name] = Count(start, (), start, start)
        return start

    def renamed(self, value: Value, name: str, old: str) -> None:
        """The qubits and results whose names begin with `old` get the name of the value."""
        parts = value if isinstance(value, (Qubits, Bits)) else (value,)
        for i, part in enumerate(parts):
            own = part_name(name, i, value) if len(parts) > 1 else name
            if isinstance(part, int):
                table, number = self.made.qubits, part
            elif isinstance(part, Sum) and part.of.bit_count() == 1:
                table, number = self.made.results, part.of.bit_length() - 1
            else:
                continue
            if table[number].startswith(old):
                table[number] = own

    def measurement(self, value: Apply, names: Mapping[str, Value]) -> Measure:
        if len(value.arguments) != 1:
            raise wrong("M measures one operator: M(X(a)·X(b))", value)
        word, sign = pauli(value.arguments[0], names)
        if sign != FALSE:
            raise wrong(
                "the sign of a measured operator cannot depend on results. Measure it without the "
                "sign, and add the bit to the result",
                value,
            )
        if not word.observable:
            raise wrong(f"{value.arguments[0]} cannot be measured: its square is −1", value)
        return Measure(word)

    def called(self, e: Expression) -> Apply | None:
        """``Teleport(a)``, or only ``Zero`` if nothing goes into it, if this is a program."""
        call = Apply(e, (), place=e.place) if isinstance(e, Name) else e
        if not isinstance(call, Apply) or not isinstance(call.head, Name):
            return None
        known = self.library.get(call.head.text)
        return call if isinstance(getattr(known, "definition", None), Def) else None

    def bit(self, e: Expression, names: Mapping[str, Value]) -> Condition:
        """The value of a bit in a step, which can have parts such as ``Surface(3).Z̄(m)``."""
        return with_codes(e, names, lambda t: self.kind(t, names)[1])

    def do(
        self, e: Expression, names: dict[str, Value], first: int, inside: str
    ) -> tuple[Command, ...]:
        """A gate, a Pauli operator, a measurement whose result has no name, or a program."""
        if isinstance(e, Binary) and e.sign == "^" and len(e.parts) == 2:
            what, power = e.parts
            if isinstance(what, Apply) and str(what.head) in GATES:
                raise wrong(f"write 'if {power} {{ {what} }}'", e)
            word, _ = pauli(what, names)
            return (Pauli(word, self.bit(power, names)),) if self.real(word, e) else ()
        e = self.called(e) or e
        if isinstance(e, Apply) and isinstance(e.head, Name):
            head = e.head.text
            if head == "M":
                self.results(first, 1, "")
                return (self.measurement(e, names),)
            if head in GATES:
                return self.gate(head, e, names)
            if self.called(e):
                before = {
                    str(settled(a, names)): value
                    for a in e.arguments
                    if isinstance(a, (Name, Index)) and isinstance(value := look(a, names), Qubits)
                }
                made, returned = self.call(e, names, first, inside)
                for given in returned:
                    if given not in before.values():
                        raise wrong(
                            f"{e.head} returns something new, which needs a name: "
                            f"{', '.join('...' for _ in returned)} ← {settled(e, names)}",
                            e,
                        )
                for name, value in before.items():
                    if value in returned:  # it is changed where it is
                        names.pop(name)
                        if "[" not in name or name.split("[")[0] not in names:
                            names[name] = returned[returned.index(value)]
                return made
            if not is_pauli(e) and head not in BARS:
                raise wrong(f"there is no gate and no program with the name {head}", e)
        word, _ = pauli(e, names)  # the sign of a gate cannot be seen
        return (Pauli(word),) if self.real(word, e) else ()

    def real(self, word: Word, e: Expression) -> bool:
        if not word.observable:
            raise wrong(f"{e} is not an observable: its square is −1", e)
        return bool(word.qubits)

    def gate(self, name: str, e: Apply, names: Mapping[str, Value]) -> tuple[Command, ...]:
        """A gate on qubits, or on each qubit of a register."""
        wanted = 2 if name in PAIRS else 1
        if len(e.arguments) != wanted:
            raise wrong(f"{name} is for {wanted} qubit{'s' * (wanted > 1)}", e)
        some_qubits(e.arguments, names)
        registers = [some_qubits([a], names) for a in e.arguments]
        if len({len(r) for r in registers}) != 1:
            raise wrong(
                f"{e.arguments[0]} and {e.arguments[1]} have different numbers of qubits", e
            )
        return tuple(Gate(name, pair) for pair in zip(*registers))

    # Programs inside of programs

    def call(
        self, e: Apply, names: dict[str, Value], first: int, inside: str
    ) -> tuple[tuple[Command, ...], list[Value]]:
        """The commands of another program, and what it returns. Its qubits have no name after it."""
        definition: Def = self.library[str(e.head)].definition
        if definition.counters:
            raise wrong(
                f"{e.head} counts with {min(definition.counters)}, and such a program cannot be a step of another one",
                e,
            )
        types = [p.type.name for p in definition.parameters for _ in p.names]
        given: list[Value] = []
        for i, a in enumerate(e.arguments):
            kind = types[i] if i < len(types) else ""
            if kind == "ℕ" and not (isinstance(a, Name) and isinstance(names.get(a.text), Open)):
                given.append(whole(a, names))
            elif isinstance(a, (Name, Index)):
                given.append(look(a, names))
            else:
                given.append(self.bit(a, names))
        some_qubits([a for a, g in zip(e.arguments, given) if isinstance(g, Qubits)], names)
        own = self.given(definition, given, e)
        for a, g in zip(e.arguments, given):
            if isinstance(g, Qubits):
                name = str(settled(a, names))
                for part in [n for n in names if n.startswith(f"{name}[")]:
                    del names[part]  # q[0], q[1], ... of a register that was made one by one
                names[name] = Lost(f"{e.head} has taken it")
        outside, self.own = self.own, []
        if self.again is definition:
            made: tuple[Command, ...] = (Again(),)
        else:
            label, counters = f"{inside}{e.head}.", self.counters
            self.counters = frozenset()
            made = commands(self.body(definition.steps, own, first, label))
            self.counters = counters
        found: list[Value] = []
        for t, (_, value) in zip(definition.outputs, self.returned(definition, own)):
            one = isinstance(value, Bits) and t.type.size is None  # a bit, and no list of one bit
            found.append(value[0] if one and isinstance(value, Bits) else value)
        kept = {q for value in found if isinstance(value, Qubits) for q in value}
        ends = _ends(made)
        for q in self.own:
            if q in kept:
                outside.append(q)
            elif not self.deciding:
                free = self.ticks + 1 - ends.get(q, 1)
                self.left.setdefault(self.made.qubits[q], []).append((q, free))
        self.own = outside
        return made, found

    def given(self, definition: Def, values: Sequence[Value], where: Node) -> dict[str, Value]:
        """The names of the parameters."""
        typed = [(name, t.type) for t in definition.parameters for name in t.names]
        if len(typed) != len(values):
            raise wrong(f"{definition.name} takes {things(len(typed))}, not {len(values)}", where)
        own: dict[str, Value] = {}
        blocks: list[tuple[str, Type, Qubits]] = []
        for (name, t), value in zip(typed, values):
            if t.name == "ℕ":
                if not isinstance(value, Open) and (type(value) is not int or value < 0):
                    raise wrong(f"{name} has to be one of the numbers 0, 1, 2, ...", where)
            else:
                n, code = self.kind(t, own)
                if t.name == "𝔹" and is_bit(value):
                    value = Bits([value])
                shape = isinstance(value, Bits) and value.columns != columns(t, own)
                if (
                    not isinstance(value, Bits if t.name == "𝔹" else Qubits)
                    or len(value) != n
                    or shape
                ):
                    raise wrong(f"{name} has to be of the type {t}", where)
                if isinstance(value, Qubits) and code is not None:
                    self.made.data |= set(value)
                    blocks.append((name, t, value))
                    value = Block(value, code, t.signs)
                elif isinstance(value, Qubits):
                    value = Qubits(value)
            own[name] = value
        own = dict(self.told([(t, *it) for (_, t), it in zip(typed, own.items())], definition))
        for name, t, value in blocks:
            self.fits(value, own[name], t, where, name)
        return own

    def told(
        self, names: Sequence[tuple[Type, str, Value]], definition: Def, kind: str = "parameter"
    ) -> list[tuple[str, Value]]:
        """The names of one side. Blocks such as ``q : Five[s]`` get their bits."""
        bits = {name: value for _, name, value in names if isinstance(value, Bits)}
        found: list[tuple[str, Value]] = []
        for t, name, value in names:
            if isinstance(value, Block) and value.signs not in ("", "?"):
                number, own = len(value.code.checks), bits.get(value.signs, Bits())
                if len(own) != number:
                    raise wrong(
                        f"{t} needs a {kind} {value.signs} : 𝔹^{number}, with a bit for each check",
                        t if t.place.line else definition,
                    )
                value = Block(value, value.code, value.signs, own)
            found.append((name, value))
        return found

    def fits(self, value: Qubits, wanted: Value, t: Type, where: Node, name: str) -> None:
        """Whether these qubits can be a block of the type `t`, which has to say no more about the checks than what is known."""
        assert isinstance(wanted, Block)
        have, open_ = _code(value), wanted.signs == "?"
        if have != wanted.code and not (have is None and open_):
            raise wrong(f"{name} has to be a block of the code {replace(t, signs='')}", where)
        if isinstance(value, Block) and not open_ and value.known != wanted.known:
            have, need = self.checks(value), self.checks(wanted)
            raise wrong(
                f"the checks of {name} have to be {need} for the type {t}, and here they are {have}",
                where,
            )

    def checks(self, block: Block) -> str:
        """What is known about the checks, in words."""
        if not block.bits:
            return "not known" if block.signs else "1"
        signs = [self.made.shown(signed(Word(), b)) for b in block.bits]
        return ", ".join(signs if len(signs) < 4 else [*signs[:2], "…", signs[-1]])

    def returned(self, definition: Def, names: Mapping[str, Value]) -> list[tuple[str, Value]]:
        last = definition.body[-1] if definition.body else None
        typed = definition.outputs
        given = last.names if isinstance(last, Return) else [Name(t.names[0]) for t in typed]
        found: list[tuple[Type, str, Value]] = []
        taken: set[int] = set()
        for t, e in zip(typed, given):
            value = look(e, names)
            if t.type.name == "ℕ":
                if not isinstance(value, Count):
                    raise wrong(f"{e} is not of the type ℕ", e if e.place.line else definition)
                found.append((t.type, t.names[0], value))
                continue
            n, code = self.kind(t.type, names)
            if is_bit(value):
                value = Bits([value])
            shape = isinstance(value, Bits) and value.columns != columns(t.type, names)
            if (
                not isinstance(value, Bits if t.type.name == "𝔹" else Qubits)
                or len(value) != n
                or shape
            ):
                raise wrong(f"{e} is not of the type {t.type}", e if e.place.line else definition)
            if isinstance(value, Qubits):
                value = Qubits(value) if code is None else Block(value, code, t.type.signs)
                if taken & set(value):
                    raise wrong(f"the qubits of {e} are returned twice", e)
                taken |= set(value)
            found.append((t.type, t.names[0], value))
        return self.told(found, definition, "result")

    # A whole program

    def parameters(self, definition: Def, numbers: Mapping[str, Value]) -> dict[str, Value]:
        """New qubits and new bits for the parameters. The signs of checks are the last bits."""
        made, own, blocks = self.made, dict[str, Value](), list[tuple[str, Type, Block]]()
        for name, t in ((n, p.type) for p in definition.parameters for n in p.names):
            if self.fresh(name, definition) in own:
                raise wrong(f"two parameters have the name {name}", definition)
            if t.name == "ℕ":
                own[name] = numbers[name]
            elif t.name == "𝔹":
                own[name] = Bits([FALSE] * self.kind(t, own)[0], columns(t, own))
            else:
                n, code = self.kind(t, own)
                qubits = [self.new(name if n == 1 else f"{name}[{i}]") for i in range(n)]
                own[name] = value = Qubits(qubits)
                if code is not None:
                    own[name] = value = Block(qubits, code, t.signs)
                if isinstance(value, Block) and t.signs not in ("", "?"):
                    blocks.append((name, t, value))

        def numbered(name: str, bits: Bits) -> Bits:
            """New numbers for these bits."""
            first, names = made.known, [part_name(name, i, bits) for i in range(len(bits))]
            made.known += len(bits)
            made.results += names if len(bits) > 1 else [name]
            numbers = (Sum(1 << first + i) for i in range(len(bits)))
            own[name] = found = Bits(numbers, bits.columns)
            return found

        signs = [t.signs for _, t, _ in blocks]
        for name in [n for n, v in own.items() if isinstance(v, Bits) and n not in signs]:
            numbered(name, cast(Bits, own[name]))
        for name, t, block in blocks:  # the bits are numbered as the checks
            bits, first = own.get(t.signs), made.known
            if not isinstance(bits, Bits):
                continue  # `told` says what is missing
            if FALSE not in bits:
                raise wrong(f"{t.signs} is the sign of two blocks", definition)
            own[name] = Block(block, block.code, t.signs, numbered(t.signs, bits))
            made.rows += tuple(
                Line(f"before: {bit} ← M(S[{i}]({name}))", (Measure(placed(p, block)),), first + i)
                for i, (bit, p) in enumerate(zip(made.results[first:], block.code.checks))
            )
        made.inputs = self.given(definition, list(own.values()), definition)
        made.given = [(c.name, c.word) for c in checks(made.inputs) if c.sign is None]
        made.begin = len(made.rows)
        return dict(made.inputs)

    def program(self, definition: Def, steps: Iterable[Step], own: dict[str, Value]) -> Meaning:
        """The lines, for parameters with these values."""
        made, self.counters = self.made, definition.counters
        made.timed = self.body(steps, own, made.known, "")
        made.rows += tuple(untimed(made.timed))
        made.returned = tuple(t for t in definition.outputs if t.type.name != "ℕ")
        returned = self.returned(definition, own)
        made.counts = {n: v for n, v in returned if isinstance(v, Count)}
        made.outputs = {n: v for n, v in own.items() if type(v) is int}
        made.outputs |= {n: v for n, v in returned if n not in made.counts}
        made.wanted = checks(made.outputs)
        return made


def is_code(it: Anything) -> bool:
    """Whether this is a `scalerqec.logicalq.Code`, which has a `Sheet`."""
    return hasattr(type(it), "sheet")


def _code(value: Value) -> Anything:
    return value.code if isinstance(value, Block) else None


def _kind(value: Value) -> Anything:
    """The code of a block, and what is known about its checks."""
    return (value.code, value.known) if isinstance(value, Block) else None


def checks(names: Mapping[str, Value]) -> list[Check]:
    """What the types say about the checks of all blocks. Checks that are 1 and products of others are left out."""
    blocks = [(name, block) for name, block in names.items() if isinstance(block, Block)]
    ones = [
        Check(f"S[{i}]({name})", placed(block.code.checks[i], block))
        for name, block in blocks
        if not block.signs
        for i in block.code.free
    ]
    return ones + [
        Check(f"(−1)^{block.signs}[{i}]·S[{i}]({name})", placed(p, block), sign)
        for name, block in blocks
        for i, (p, sign) in enumerate(zip(block.code.checks, block.bits))
    ]


def _shape(value: Bits) -> tuple[int, int]:
    return len(value), value.columns


def _same(value: Value, bits: Bits) -> bool:
    return (Bits([value]) if is_bit(value) else value) == bits


def meaning(
    definition: Def, library: Mapping[str, Anything], numbers: Mapping[str, int]
) -> Meaning:
    builder = _Builder(library)
    return builder.program(definition, definition.steps, builder.parameters(definition, numbers))


def types(definition: Def, library: Mapping[str, Anything], names: Iterable[Name]) -> Iterator[str]:
    """What these names are after the steps, as types."""
    builder = _Builder(library)
    own = builder.parameters(definition, {})
    builder.body(definition.steps, own, builder.made.known, "")
    for name in names:
        value = look(name, own)
        if isinstance(value, Block):
            code = next(k for k, c in builder.made.codes.items() if c.sheet is value.code)
            bits = [str(n) for n in names if value.bits and _same(look(n, own), value.bits)]
            if value.bits and not bits:
                raise wrong(f"the bits of the checks of {name} have to be returned, too", name)
            yield f"{code}[{bits[0] if bits else '?'}]" if value.signs else code
        else:
            n = len(value) if isinstance(value, (Qubits, Bits)) else 1
            size = f"^{n}" if n > 1 else ""
            if isinstance(value, Bits) and value.columns:
                size = f"^({n // value.columns} × {value.columns})"
            yield ("𝒬" if isinstance(value, Qubits) else "𝔹") + size


def recursion(
    definition: Def, library: Mapping[str, Anything], numbers: Mapping[str, int], over: str
) -> tuple[Meaning, Meaning]:
    """The cases 0 and n + 1 of a program that calls itself, for a number `over` that has no value."""
    steps = definition.steps
    if len(steps) != 1 or not isinstance(steps[0], Match) or steps[0].of != over:
        raise wrong(
            f"{definition.name} is not 'match {over} {{ ... }}' alone, so {over} needs a value",
            definition,
        )
    one = _Builder(library)
    own = one.parameters(definition, {**numbers, over: Open()})
    if one.made.known:
        raise wrong(f"bits go in, and then {over} needs a value", definition)
    more = _Builder(library)
    more.again = definition
    more.made.qubits, more.made.inputs = one.made.qubits, one.made.inputs
    more.made.given, more.made.codes = one.made.given, one.made.codes
    cases = (
        one.program(definition, steps[0].zero, dict(own)),
        more.program(definition, steps[0].more, dict(own)),
    )
    if cases[0].outputs != cases[1].outputs:
        raise wrong("the two cases return different qubits", definition)
    if some := [c.name for c in cases[0].wanted if c.sign is not None]:
        raise wrong(f"{some[0]} depends on results, and then {over} needs a value", definition)
    turned(cases[1].rows, steps[0])
    return cases


def turned(
    rows: Sequence[Row], where: Node
) -> tuple[tuple[Row, ...], Condition, tuple[Row, ...], tuple[Row, ...]]:
    """One turn of a recursion: the lines before the decision, the condition, what comes before the
    program itself, and the lines without it.
    """

    def calls(some: Iterable[Command]) -> int:
        return sum(
            calls(c.yes) + calls(c.no) if isinstance(c, Decide) else isinstance(c, Again)
            for c in some
        )

    def last(some: Sequence[Row]) -> bool:
        return bool(some) and isinstance(some[-1], Line) and some[-1].commands == (Again(),)

    if calls(commands(rows)) == 1:
        first, end = tuple(rows[:-1]), rows[-1]
        if last(rows):
            return first, TRUE, (), ()
        if isinstance(end, Fork) and last(end.yes):
            return first, end.condition, end.yes[:-1], end.no
        if isinstance(end, Fork) and last(end.no):
            return first, Not(end.condition), end.no[:-1], end.yes
    raise wrong(
        "a proof for every number needs this form: some steps, and then one 'if' with the program "
        "itself at the end of one of its branches. In another form, give the number",
        where,
    )
