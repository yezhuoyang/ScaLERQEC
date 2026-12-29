"""From a proved program to a circuit of the Clifford layer, `scalerqec.language.clifford`."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from ..language import clifford
from ._algebra import TRUE, Both, Condition, Not, Sum
from ._meaning import (
    Abort,
    Again,
    Bits,
    Command,
    Decide,
    Gate,
    Meaning,
    Measure,
    Pauli,
    Plus,
    Prepare,
    Qubits,
    Row,
    Tick,
    commands,
    size,
)


@dataclass(frozen=True)
class Compiled:
    """A circuit, and whether the specification of its program is proved.

    Attributes:
        name: The program that it comes from.
        program: The circuit.
        qubits: The numbers of the returned qubits, by name.
        bits: The returned bits, by name, as conditions on the results of the circuit.
        mark: Empty if the specification is proved, and nothing is assumed. If not, it stands above the
            printed circuit, and everything that is made of the circuit has to carry it.
        inputs: The numbers of the qubits that go in, by name.
        told: The bits that go in, by name. The circuit begins with their values.
    """

    name: str
    program: clifford.Program
    qubits: dict[str, tuple[int, ...]]
    bits: dict[str, tuple[clifford.Condition, ...]]
    mark: str = ""
    inputs: dict[str, tuple[int, ...]] = field(default_factory=dict)
    told: dict[str, tuple[clifford.Condition, ...]] = field(default_factory=dict)

    def __str__(self) -> str:
        return (f"# {self.name}: {self.mark}\n" if self.mark else "") + str(self.program)


def compiled(name: str, made: Meaning, mark: str, given: Sequence[int] = ()) -> Compiled:
    """The circuit with its time steps. `given` are the bits that go in."""
    writer = Writer(names(made))
    sets = (clifford.Let(writer.names[i], clifford.Bit(int(b))) for i, b in enumerate(given))
    return Compiled(
        name,
        clifford.Program((*sets, *writer.program(made.timed, made.known).lines)),
        _qubits(made.outputs),
        _bits(made.outputs, writer),
        mark,
        _qubits(made.inputs),
        _bits(made.inputs, writer),
    )


def _qubits(side: Mapping[str, object]) -> dict[str, tuple[int, ...]]:
    return {n: tuple(v) for n, v in side.items() if isinstance(v, Qubits)}


def _bits(side: Mapping[str, object], writer: Writer) -> dict[str, tuple[clifford.Condition, ...]]:
    return {n: tuple(map(writer.condition, v)) for n, v in side.items() if isinstance(v, Bits)}


def results(e: Condition) -> int:
    """The results that a condition reads, as the bits of a number."""
    if isinstance(e, Sum):
        return e.of
    return results(e.of) if isinstance(e, Not) else results(e.left) | results(e.right)


def _read(body: Iterable[Command]) -> int:
    used = 0
    for c in body:
        if isinstance(c, (Pauli, Decide)):
            used |= results(c.condition)
        if isinstance(c, Decide):
            used |= _read(c.yes) | _read(c.no)
    return used


def without_time(made: Meaning) -> list[str]:
    """The lines of the circuit without its time steps, and with R and H for RX: this is what Lean compares."""
    return str(Writer(names(made)).program(made.own, made.known)).splitlines()


def with_time(made: Meaning) -> list[str]:
    """The lines of the circuit with its time steps, and with R and H for RX."""
    body = (p for c in commands(made.timed) for p in (c.parts if isinstance(c, Plus) else (c,)))
    return str(clifford.Program(tuple(Writer(names(made)).lines(body, made.known)))).splitlines()


def names(made: Meaning) -> dict[int, str]:
    """A name for every result that is read. The name in the program, if the circuit allows it."""
    used = _read(commands(made.rows)) | (1 << made.known) - 1
    for v in made.outputs.values():
        for b in v if isinstance(v, Bits) else ():
            used |= results(b)
    found: dict[int, str] = {}
    for i in range(used.bit_length()):
        if used >> i & 1:
            own = re.sub(r"\[(\d+), (\d+)\]", r"_\1_\2", made.results[i].split("/")[0])
            own = re.sub(r"[^\w\[\]]", "_", own)
            own = own[:1].lower() + own[1:]
            good = re.fullmatch(r"[a-z_][a-zA-Z0-9_]*(\[\d+\])?", own)
            reserved = re.match(r"([xyz]\d+|rec|sweep)(?!\w)", own)
            found[i] = own if good and not reserved and own not in found.values() else f"result{i}"
    return found


class Writer:
    """Writes lines of the Clifford layer. `names` are the results that have a name."""

    def __init__(self, names: dict[int, str]) -> None:
        self.names = names

    def program(self, rows: Iterable[Row], first: int = 0) -> clifford.Program:
        return clifford.Program(tuple(self.lines(commands(rows), first)))

    def lines(self, body: Iterable[Command], first: int) -> Iterator[clifford.Line]:
        for c in body:
            yield from self.line(c, first)
            first += c.size

    def line(self, c: Command, first: int) -> Iterator[clifford.Line]:
        if isinstance(c, Gate):
            yield clifford.Operation(c.name, tuple(map(clifford.Qubit, c.qubits)))
        elif isinstance(c, Pauli):
            paulis = tuple(clifford.Operation(p, (clifford.Qubit(q),)) for p, q in _letters(c))
            if c.condition == TRUE:
                yield from paulis
            else:
                yield clifford.If(((self.condition(c.condition), paulis),))
        elif isinstance(c, Prepare):
            yield clifford.Operation("R", (clifford.Qubit(c.qubit),))
        elif isinstance(c, Measure):
            yield from self.measurement(c, first)
        elif isinstance(c, Decide):
            branches = [
                (*self.lines(b, first), *self.zeros(first + size(b), first + c.size))
                for b in (c.yes, c.no)
            ]
            yield clifford.If(((self.condition(c.condition), branches[0]),), branches[1] or None)
        elif isinstance(c, Abort):
            yield clifford.Stop("DISCARD", clifford.Bit(1))
        elif isinstance(c, Tick):
            yield clifford.Operation("TICK", ())
        elif isinstance(c, Plus):
            yield clifford.Operation("RX", (clifford.Qubit(c.qubit),))
        else:
            assert isinstance(c, Again)
            raise ValueError("a circuit needs a number for the recursion")

    def zeros(self, first: int, last: int) -> Iterator[clifford.Line]:
        """Results that exist only in the other branch."""
        for i in range(first, last):
            if i in self.names:
                yield clifford.Let(self.names[i], clifford.Bit(0))

    def measurement(self, c: Measure, first: int) -> Iterator[clifford.Line]:
        minus = (c.word.a - (c.word.x & c.word.z).bit_count()) % 4 == 2
        results = (self.names[first],) if first in self.names else ()
        targets: list[clifford.Target] = []
        for letter, q in _letters(c):
            if targets:
                targets.append(clifford.Star())
            targets.append(clifford.Qubit(q, letter, minus and not targets))
        if not targets:
            yield from (clifford.Let(r, clifford.Bit(int(minus))) for r in results)
        elif len(targets) == 1:
            only = targets[0]
            assert isinstance(only, clifford.Qubit)
            name = {"X": "MX", "Y": "MY", "Z": "M"}[only.pauli]
            target = clifford.Qubit(only.number, "", only.inverted)
            yield clifford.Operation(name, (target,), results=results)
        else:
            yield clifford.Operation("MPP", tuple(targets), results=results)

    def condition(self, e: Condition) -> clifford.Condition:
        if isinstance(e, Sum):
            names = [self.names[i] for i in range(e.of.bit_length()) if e.of >> i & 1]
            return _joined("^", map(clifford.Variable, names)) if names else clifford.Bit(0)
        if isinstance(e, Not):
            return clifford.Not(self.condition(e.of))
        assert isinstance(e, Both)
        sign = {"∧": "&", "∨": "|", "⊕": "^"}[e.sign]
        return _joined(sign, (self.condition(e.left), self.condition(e.right)))


def _joined(sign: str, conditions: Iterable[clifford.Condition]) -> clifford.Condition:
    """``a ^ b ^ c``, without parentheses between the same signs."""
    parts: list[clifford.Condition] = []
    for c in conditions:
        parts += c.parts if isinstance(c, clifford.Combined) and c.sign == sign else (c,)
    return clifford.Combined(sign, tuple(parts)) if len(parts) > 1 else parts[0]


def _letters(c: Pauli | Measure) -> list[tuple[str, int]]:
    w = c.word
    return [(w.letter(q), q) for q in range(w.qubits.bit_length()) if w.qubits >> q & 1]
