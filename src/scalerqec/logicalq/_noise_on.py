"""The noise of one circuit: the lines with the rates as they are written, and the proof that they are the noise of the model.

The lines come from the same engine as `Noise.apply`. Only the channels are other ones: they keep the text of their
rate. Lean gets the lines and the text of the model, finds the rule for every place itself, and compares.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from fractions import Fraction
from functools import cached_property
from itertools import chain, groupby, product, takewhile
from typing import TYPE_CHECKING, Any, NamedTuple

import stim

from .._drawn import DrawnText
from ..language.expressions import Apply, Binary, Expression, Name, Number, Unary
from ..language.shown import Shown, Text, listed, many
from ._lean import Proved
from ._noise_lean import CannotSay, Writer, bare, row, text, written
from ._noise_outcomes import Outcomes
from ._noise_records import HERALD, Loop, counted, recounted
from ._noise_rules import Plan, Put, Rules, Uniform, erasure, exact, names_of, number
from ._noise_syntax import Channel, Choice, Happens, Rule, others, paulis, report_of
from ._walk import (
    KINDS,
    MEASURE,
    MEASURE_RESET,
    NOISE,
    PARITY,
    is_ideal,
    is_operation,
    operands,
    walk,
    write_uniform,
)
from ._walk import written as stim_lines

if TYPE_CHECKING:
    from ._noise import Noise

LINE = "─" * 60
SMALL = Fraction(1, 2**40)
"""A number for the engine. It is never seen."""


class Source(NamedTuple):
    """A channel with the text of its rates.

    Attributes:
        name: The instruction of Stim, such as ``X_ERROR``.
        rates: Its numbers.
        letters: The operator of ``E``, such as ``XZ``.
        tag: The tag that people gave it.
        rule: The rule that it comes from.
        parts: The errors without a report of ``HERALDED_ERASE``, such as ``XZ``, and their rates.
        others: The rate of all operators that are not in `parts`.
        size: For ``HERALDED_ERASE``: how many qubits have one report.
    """

    name: str
    rates: tuple[Expression, ...]
    letters: str
    tag: str
    rule: str
    parts: tuple[tuple[str, Expression], ...] = ()
    others: Expression | None = None
    size: int = 1

    @property
    def reports(self) -> bool:
        """Whether there are reports."""
        return self.name == ERASE

    @property
    def words(self) -> list[tuple[str, Expression]]:
        """All errors without a report of ``HERALDED_ERASE``, and their rates."""
        found = dict(self.parts)
        if self.others:
            every = ("".join(word) for word in product("IXYZ", repeat=self.size))
            found |= {w: self.others for w in every if w.strip("I") and w not in found}
        return [*found.items()]


class Line(NamedTuple):
    """A line of the circuit with noise.

    Attributes:
        name: The operation or the instruction, or "" for a note, whose text is `note`.
        groups: The qubits of each operation.
        source: The noise, if it is one.
        wrong: The probability of a wrong result, or that of ``uniform``.
        inside: The noise between the measurement and the reset, for ``MR``.
        targets: How Stim writes the targets, if not by their numbers.
        ideal: Whether it is without noise.
        note: A detector and the like, or a gate that a result controls.
    """

    name: str
    groups: tuple[tuple[int, ...], ...] = ()
    source: Source | None = None
    wrong: Source | None = None
    inside: tuple[Line, ...] = ()
    targets: str = ""
    ideal: bool = False
    note: str = ""


class Part(NamedTuple):
    """Lines, and how often they happen, one round after the other."""

    times: int
    lines: list[Line]


ERASE = "HERALDED_ERASE"
PART = "#part"
ROUNDS = 3
"""So many rounds of a loop get their noise one by one. A round depends on what is just before and just after it. The
second one is between two rounds, and the last one is not: if they are alike, then all are alike but the first.
"""


class _Written(Rules):
    """The rules of a model for the engine, where a channel is only a number in the list `sources`.

    A report has no result here: `NoisyCircuit.lines` counts them.
    """

    reports = False

    def __init__(self, noise: Noise) -> None:
        model, kinds = noise.definition, noise.types
        for rule in model.rules:
            if rule.where.beside:
                raise CannotSay("rules for two operations of one time step, with the word 'with'")
        own = {n: v for n, v in noise.numbers.items() if not kinds[n].endswith("ℝ")}
        if lost := [n for n in noise.missing if not kinds[n].endswith("ℝ")]:
            raise ValueError(f"{noise.name} needs values for {listed(lost)}")
        super().__init__(replace(model, lets=()), own)
        self.sources: list[Source] = []

    def _add(self, source: Source) -> int:
        if source not in self.sources:
            self.sources.append(source)
        return self.sources.index(source)

    def _first(self, rules: Iterable[Rule], qubits: tuple[int, ...]) -> Rule | None:
        try:
            return super()._first(rules, qubits)
        except (KeyError, TypeError):
            raise CannotSay("a condition about rates, for all values of the parameters") from None

    def _rate(
        self, of: Expression, rule: Rule, scope: Mapping[str, Any], most: Fraction = Fraction(1)
    ) -> Fraction:
        """The number in ``flip_result(…)`` or ``uniform(…)``."""
        kinds = [c.kind for c in rule.channels if isinstance(c, Channel)]
        name = "uniform" if "uniform" in kinds else "flip_result"  # no rule has both
        k = self._add(Source(name, (put(of, scope),), "", "", str(rule)))
        return (k + 1) * SMALL

    def _plan(
        self, name: str, halves: tuple[str, ...], rules: list[Rule], qubits: tuple[int, ...]
    ) -> Plan:
        """Here ``uniform`` is written like ``flip_result``, and not with one more qubit."""
        plan = super()._plan(name, halves, rules, qubits)
        if any(put.text.startswith(ERASE) for put in plan.between):
            raise CannotSay(f"an erasure between the measurement and the reset of {name}")
        if plan.uniform is None:
            return plan
        plan.uniform(len(qubits))  # refuses more than two
        return plan._replace(wrong=float(plan.uniform.p), uniform=None)

    def _puts(
        self,
        rule: Rule,
        channels: Iterable[Happens],
        qubits: tuple[int, ...],
        flip: str = "",
        name: str = "",
    ) -> tuple[Put, ...]:
        found, scope = [], self._scope(rule, qubits)
        for channel in channels:
            source = self._source(channel, rule, scope, flip, len(qubits) or 1)
            tag = f"[#{self._add(source)}]"
            if source.name == "E":
                letters = tuple((x, i) for i, x in enumerate(source.letters))
                found.append(Put("", tag, ((float(SMALL), letters),)))
            else:
                numbers = ", ".join([str(float(SMALL))] * len(source.rates))
                found.append(Put(f"{source.name}{tag}({numbers})"))
        return tuple(found)

    @staticmethod
    def _source(
        channel: Happens, rule: Rule, scope: Mapping[str, Any], flip: str, size: int
    ) -> Source:
        report = report_of(channel)
        if isinstance(channel, Channel) and not report:
            of = {"flip": f"{flip}_ERROR", "depolarize": "DEPOLARIZE1"}.get(
                channel.kind, "DEPOLARIZE2"
            )
            return Source(of, (put(channel.rate, scope),), "", channel.tag, str(rule))
        channel = report or channel
        assert isinstance(channel, Choice)
        names = names_of(channel, rule.where.qubits)
        rates = {
            "".join((paulis(of) or {}).get(q, "I") for q in names): put(rate, scope)
            for of, rate in channel.parts
        }
        if any({*word} == {"I"} for word in rates):
            raise CannotSay("an operator that does nothing, such as {I : p}")
        given = channel.tag, str(rule)
        rest = put(channel.others, scope) if channel.others else None
        if channel.erased:
            found = Source(ERASE, (put(channel.erased, scope),), "", *given)
            return found._replace(parts=tuple(rates.items()), others=rest, size=size)
        if rest:
            rates |= {"".join(x.get(q, "I") for q in names): rest for x in others(channel, names)}
        if len(rates) == 1:
            ((word, rate),) = rates.items()
            if len(names) == 1:
                return Source(f"{word}_ERROR", (rate,), "", *given)
            return Source("E", (rate,), word, *given)
        if len(names) > 2:
            raise CannotSay("several operators on more than two qubits")
        every = ["".join(word) for word in product("IXYZ", repeat=len(names))][1:]
        numbers = tuple(rates.get(word, Number(0)) for word in every)
        return Source(f"PAULI_CHANNEL_{len(names)}", numbers, "", *given)


def put(of: Expression, scope: Mapping[str, Any]) -> Expression:
    """A rate at given qubits: ``g(a, b)`` becomes ``g(3, 4)``. Nothing else changes."""
    if isinstance(of, Apply) and isinstance(of.head, Name):
        if of.head.text in ("√", "exp", "max", "min"):
            return replace(of, arguments=tuple(put(part, scope) for part in of.arguments))
        qubits = (Number(int(number(q, scope))) for q in of.arguments)
        return replace(of, arguments=tuple(qubits))
    if isinstance(of, Unary):
        return replace(of, of=put(of.of, scope))
    if isinstance(of, Binary):
        return replace(of, parts=tuple(put(part, scope) for part in of.parts))
    return of


def lines_of(
    noise: Noise, circuit: stim.Circuit, idle_qubits: Iterable[int] | None
) -> tuple[list[Part], list[int]]:
    """The circuit with its noise, and the qubits that have noise while they rest.

    Raises:
        CannotSay: If Lean cannot check this circuit yet.
        ValueError: As `Noise.apply`.
    """
    rules, given = _Written(noise), stim.Circuit()
    marks = {r.where.names[0] for r in noise.definition.rules if r.where.kind == "at"}
    pieces = [*_pieces(circuit)]
    for op in (op for times, piece in pieces for op in _rounds(times, piece)):
        tags = op.tag.split()
        if op.gate_args_copy() and (KINDS.get(op.name) == NOISE or is_operation(op)):
            raise CannotSay("noise that was already in the circuit")
        if op.name in ("I_ERROR", "II_ERROR") and (named := [t for t in tags if t in marks]):
            if len(named) > 1:
                raise CannotSay("a mark with two names that have rules")
            for tag in "#" + named[0], named[0]:
                given.append(stim.CircuitInstruction(op.name, op.targets_copy(), tag=tag))
        elif KINDS.get(op.name) == MEASURE_RESET and not is_ideal(op):
            args = op.targets_copy(), op.gate_args_copy()
            given.append(stim.CircuitInstruction(op.name, *args, tag="#both"))
        else:
            given.append(op)
    used = operands(circuit)
    resting = sorted(used if idle_qubits is None else used.intersection(idle_qubits))
    noisy = walk(given, rules, idle_qubits).circuit
    if lost := marks - rules.marks:
        raise ValueError(
            f"{noise.name} has noise at the mark {min(lost)}, and the circuit has none"
        )
    every = _read(iter(noisy), rules.sources)
    parts: list[Part] = []

    def add(times: int, lines: list[Line]) -> None:
        if times == 1 and parts and parts[-1].times == 1:
            parts[-1].lines.extend(lines)
        elif lines:
            parts.append(Part(times, lines))

    for times, piece in pieces:
        found = [
            [*takewhile(lambda line: line.note != PART, every)] for _ in range(min(times, ROUNDS))
        ]
        plain = [*_operations(piece, rules, marks)]
        if any([*_bare(lines)] != plain for lines in found) or found[1:2] != found[2:]:
            raise AssertionError("these are not the lines of the circuit")  # a mistake here
        if times == 1:
            add(1, found[0])
        elif found[0] == found[1]:
            add(times, found[0])
        else:
            add(1, found[0])
            add(times - 1, found[1])
    end = [*every]  # what happens in the last time step, if no TICK ends it
    assert not [*_bare(end)]
    add(1, end)
    seen: set[int] = set()
    for line in chain(*(part.lines * min(part.times, 2) for part in parts)):
        if line.source and line.source.reports:
            for q, *_ in line.groups:
                if q in seen:
                    raise CannotSay(f"two reports at one place for the qubit {q}")
                seen.add(q)
        elif not (line.source or line.note):
            seen = set()
    return parts, resting


def _pieces(circuit: stim.Circuit) -> Iterator[tuple[int, stim.Circuit]]:
    """The circuit in pieces: what is between the loops, and one round of each loop, with its number of rounds.

    Loops without a TICK, short ones, and those inside of loops are written out.
    """
    left = stim.Circuit()
    for op in circuit:
        if not isinstance(op, stim.CircuitRepeatBlock):
            left.append(op)
            continue
        body = _written_out(op.body_copy())
        if op.repeat_count <= ROUNDS or all(x.name != "TICK" for x in body):
            for _ in range(op.repeat_count):
                left += body
            continue
        yield 1, left
        yield op.repeat_count, body
        left = stim.Circuit()
    yield 1, left


def _written_out(circuit: stim.Circuit) -> stim.Circuit:
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            for _ in range(op.repeat_count):
                out += _written_out(op.body_copy())
        else:
            out.append(op)
    return out


def _rounds(times: int, piece: stim.Circuit) -> Iterator[Any]:
    for _ in range(min(times, ROUNDS)):
        yield from piece
        yield stim.CircuitInstruction("SHIFT_COORDS", [], [0], tag=PART)


def _bare(lines: list[Line]) -> Iterator[str]:
    """The operations of the lines, one by one, and the notes."""
    for line in lines:
        if line.note:
            yield line.note
        elif not (line.source or line.name.startswith("at ")):
            for target in line.targets.split() or [""]:
                yield f"{line.name}{'[ideal]' * line.ideal} {target}".strip()


def _operations(circuit: stim.Circuit, rules: Rules, marks: set[str]) -> Iterator[str]:
    """The same for the circuit that was given."""
    for op in circuit:
        if op.name in ("I_ERROR", "II_ERROR") and marks & {*op.tag.split()}:
            continue
        if not is_operation(op):
            yield str(op)
            continue
        for name, groups, targets in _apart(op):
            if not name:
                yield targets
            elif name.startswith("SPP") and not rules.names(name) and not is_ideal(op):
                for size, some in groupby(zip(groups, targets.split()), lambda x: len(x[0]) > 2):
                    part = f"{name} {' '.join(target for _, target in some)}"
                    if size:
                        yield from _operations(stim.Circuit(part).decomposed(), rules, marks)
                    else:
                        yield from (f"{name} {target}" for target in part.split()[1:])
            else:
                yield from _bare([Line(name, groups, targets=targets, ideal=is_ideal(op))])


def _read(noisy: Iterator[Any], sources: list[Source]) -> Iterator[Line]:
    """The lines of the engine."""
    for op in noisy:
        if op.name in ("I_ERROR", "II_ERROR") and op.tag.startswith("#"):
            size = 1 + (op.name == "II_ERROR")
            yield Line("at " + op.tag[1:], _cut([t.value for t in op.targets_copy()], size))
        elif KINDS[op.name] == NOISE and op.tag.startswith("#"):
            yield _noise(op, sources)
        elif op.name == "TICK":
            yield Line("TICK")
        elif not is_operation(op):
            yield Line("", note=PART if op.tag == PART else str(op))
        else:
            for name, groups, targets in _apart(op):
                if not name:
                    yield Line("", note=targets)
                    continue
                args, inside = op.gate_args_copy(), []
                if op.tag == "#both" and name[1:2] != "R":  # it was cut into two: M, noise, R
                    end = next(noisy)
                    while KINDS[end.name] == NOISE:
                        inside.append(_noise(end, sources))
                        end = next(noisy)
                    assert end.tag == "#both" and end.name[0] == "R"
                    name = "MR" + name[1:]
                wrong = sources[round(Fraction(args[0]) / SMALL) - 1] if args else None
                yield Line(name, groups, None, wrong, tuple(inside), targets, ideal=is_ideal(op))


def _noise(op: stim.CircuitInstruction, sources: list[Source]) -> Line:
    source, qubits = sources[int(op.tag[1:])], [t.value for t in op.targets_copy()]
    size = len(source.letters) or 1 + (op.name in ("DEPOLARIZE2", "PAULI_CHANNEL_2"))
    size = max(size, source.size)
    return Line(source.name, _cut(qubits, size), source)


def _cut(qubits: list[int], size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(qubits[i : i + size]) for i in range(0, len(qubits), size))


def _apart(op: stim.CircuitInstruction) -> Iterator[tuple[str, tuple[tuple[int, ...], ...], str]]:
    """An instruction in parts in which every qubit is there once. The text of the targets is that of Stim."""
    groups: list[tuple[int, ...]] = []
    texts: list[str] = []
    sign = "*" if op.name in ("MPP", "SPP", "SPP_DAG") else " "
    for group in op.target_groups():
        qubits, shown = tuple(dict.fromkeys(t.value for t in group)), sign.join(map(_target, group))
        control = any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group)
        if groups and (control or {*qubits} & {q for own in groups for q in own}):
            yield op.name, tuple(groups), " ".join(texts)
            groups, texts = [], []
        if control:
            yield "", (), f"{op.name} {shown}"
        else:
            groups.append(qubits)
            texts.append(shown)
    if groups:
        yield op.name, tuple(groups), " ".join(texts)


def _target(t: stim.GateTarget) -> str:
    if t.is_measurement_record_target:
        return f"rec[{t.value}]"
    if t.is_sweep_bit_target:
        return f"sweep[{t.value}]"
    return (
        "!" * t.is_inverted_result_target
        + f"{'' if t.pauli_type == 'I' else t.pauli_type}{t.value}"
    )


# How a line is printed: for people, for Stim, and for Lean


def shown(line: Line, rate: Any = str, *, plain: bool = False) -> list[str]:
    """The text of a line. A measure-reset with noise in the middle has several.

    Args:
        line: The line.
        rate: How a rate is written.
        plain: As Lean writes it: only numbers of qubits, and no tags of people.
    """
    if line.note:
        return [line.note]
    qubits = " ".join(" ".join(map(str, group)) for group in line.groups)
    if line.source and line.source.reports:
        s, count = line.source, len(line.groups)
        words = [f"{word} : {rate(p)}" for word, p in s.parts]
        words += [f"others : {rate(s.others)}"] if s.others else []
        inner = [s.tag] if s.tag and not plain else []
        inner += [", ".join(words)] if words else []
        name = s.name + (str(s.size) if words or s.size > 1 else "")
        name += f"[{'; '.join(inner)}]" if inner else ""
        return [
            f"{name}({rate(s.rates[0])}) {qubits}",
            *(f"DETECTOR[{HERALD}] rec[-{k}]" for k in range(count, 0, -1)),
        ]
    if line.source:
        s = line.source
        if s.name == "E":
            qubits = " ".join(
                " ".join(f"{x}{q}" for x, q in zip(s.letters, group)) for group in line.groups
            )
        tag = f"[{s.tag}]" if s.tag and not plain else ""
        return [f"{s.name}{tag}({', '.join(map(rate, s.rates))}) {qubits}"]
    if line.name.startswith("at "):
        return [f"{'II' if len(line.groups[0]) == 2 else 'I'}_ERROR[{line.name[3:]}] {qubits}"]
    if plain and line.name in ("MPP", "SPP", "SPP_DAG"):
        qubits = " ".join("*".join(map(str, group)) for group in line.groups)
    targets = qubits if plain else line.targets
    wrong = f"({rate(line.wrong.rates[0])})" if line.wrong else ""
    if line.wrong and line.wrong.name == "uniform":
        wrong = f"[uniform{wrong}]"
    name, tag = line.name, "[ideal]" * line.ideal
    if not line.inside:
        return [f"{name}{tag}{wrong} {targets}".rstrip()]
    middle = [part for other in line.inside for part in shown(other, rate, plain=plain)]
    return [f"M{name[2:]}{wrong} {targets}", *middle, f"{name[1:]} {qubits}"]


def _looped(parts: Iterable[tuple[int, list[str]]]) -> Iterator[str]:
    """Lines and loops, as Stim writes them."""
    for times, lines in parts:
        if times == 1:
            yield from lines
        else:
            yield from (f"REPEAT {times} {{", *(f"    {line}" for line in lines), "}")


class _Lean(Writer):
    """Writes the lines for Lean."""

    def _groups(self, groups: tuple[tuple[int, ...], ...]) -> str:
        return row([row([*map(str, group)]) for group in groups])

    def _erased(self, line: Line) -> str:
        """An erasure. Each report has its detector, in the order of the operations."""
        s = line.source
        assert s
        parts = row([f"({row([f'.{x}' for x in word])}, {self.rate(p)})" for word, p in s.parts])
        rest = f"(some {self.rate(s.others)})" if s.others else "none"
        heralds = row([*map(str, range(len(line.groups)))])
        return (
            f".erase {self.rate(s.rates[0])} {parts} {rest} {self._groups(line.groups)} {heralds}"
        )

    def source(self, line: Line) -> str:
        """An instruction with noise, and its qubits."""
        s = line.source
        assert s
        rates = [self.rate(r) for r in s.rates]
        given = row(rates) if s.name.startswith("PAULI") else " ".join(rates)
        letters = row([f".{x}" for x in s.letters]) + " " if s.letters else ""
        return f"(.{s.name} {letters}{given}) {self._groups(line.groups)}"

    def line(self, line: Line) -> str:
        """A line."""
        groups = self._groups(line.groups)
        if line.source:
            return self._erased(line) if line.source.reports else f".noise {self.source(line)}"
        if line.name == "TICK" or line.note:
            return ".line .note" if line.note else ".line .tick"
        if line.name.startswith("at "):
            return f".line (.mark {text(line.name[3:])} {groups})"
        if line.wrong and line.wrong.name == "uniform":
            return f".uniform {self.rate(line.wrong.rates[0])} .{line.name} {groups}"
        if line.wrong or line.inside:
            wrong = f"(some {self.rate(line.wrong.rates[0])})" if line.wrong else "none"
            inside = row([f"({x})" for x in map(self._pair, line.inside)])
            return f".reads {wrong} .{line.name} {groups} {inside}"
        return f".line (.op .{line.name} {groups}{' true' * line.ideal})"

    def _pair(self, line: Line) -> str:
        of, groups = self.source(line).rsplit(") ", 1)
        return f"{of}), {groups}"


class NoisyCircuit(DrawnText, Shown):
    """A circuit with the noise of a model. Parameters without a value stay open: the proof is for all of their values.

    Args:
        noise: The model.
        circuit: The circuit without noise.
        idle_qubits: The qubits that have noise while they rest. By default all with an operation.
    """

    def __init__(
        self, noise: Noise, circuit: stim.Circuit, idle_qubits: Iterable[int] | None = None
    ) -> None:
        self.noise, self.without = noise, circuit
        self.why, self.parts, self.resting = "", list[Part](), list[int]()
        try:
            self.parts, self.resting = lines_of(noise, circuit, idle_qubits)
        except CannotSay as error:
            self.why = str(error)

    @property
    def spec(self) -> Text:
        """What is promised."""
        of = self.noise.definition
        qubits = many(len(operands(self.without)), "qubit")
        return Text(f"a circuit on {qubits} ⊨ noise = {of.signature}")

    @cached_property
    def reports(self) -> int:
        """How many errors would have a report. Each report is one more result of the circuit, and a detector."""
        return sum(
            part.times * len(line.groups)
            for part in self.parts
            for line in part.lines
            if line.source and line.source.reports
        )

    @cached_property
    def lines(self) -> list[Part]:
        """The lines, where ``rec[-3]`` also counts the reports. The first rounds of a loop can stand alone then."""
        if not self.reports:
            return self.parts

        def results(line: Line) -> tuple[int, bool]:
            if line.source:
                return len(line.groups) * line.source.reports, True
            if line.note:
                return stim.Circuit(line.note).num_measurements, False
            kind = KINDS.get(line.name)
            return len(line.groups) * (kind in (MEASURE, MEASURE_RESET, PARITY)), False

        def moved(line: Line, new: Callable[[int], int]) -> Line:
            note = re.sub(r"rec\[-(\d+)\]", lambda m: f"rec[-{new(int(m[1]))}]", line.note)
            return line._replace(note=note)

        given: list[Line | Loop[Line]] = []
        for part in self.parts:
            given += part.lines if part.times == 1 else [Loop(part.times, tuple(part.lines))]
        out: list[Part] = []
        for one in recounted(given, results, moved):
            if isinstance(one, Loop):
                inside = [line for line in one.lines if not isinstance(line, Loop)]
                out.append(Part(one.times, inside))
            elif out and out[-1].times == 1:
                out[-1].lines.append(one)
            else:
                out.append(Part(1, [one]))
        return out

    @cached_property
    def program(self) -> Text:
        """The lines of the circuit, with the rates as they are written.

        The first round of a loop stands alone if its noise is another one.
        """
        self._known()
        return Text(
            "\n".join(_looped((p.times, [*chain(*map(shown, p.lines))]) for p in self.lines))
        )

    def _known(self) -> None:
        if self.why:
            raise ValueError(f"this circuit has no written noise yet: {self.why}")

    @cached_property
    def circuit(self) -> stim.Circuit:
        """The same lines with numbers. Each is the double that is nearest to the exact one."""
        self._known()
        if self.noise.missing:
            raise ValueError(f"{self.noise.name} needs values for {listed(self.noise.missing)}")
        scope, out = self.noise.rules.scope, stim.Circuit()

        def add(to: stim.Circuit, line: Line) -> None:
            if line.name.startswith("at "):
                return
            if line.wrong and line.wrong.name == "uniform":
                p = exact(number(line.wrong.rates[0], scope))
                (op,) = stim.Circuit(f"{line.name} {line.targets}")
                if p:
                    write_uniform(to, op, Uniform(p, line.name), self.without.num_qubits)
                else:
                    to.append(op)
                return
            if line.source and line.source.reports:
                s, spare = line.source, self.without.num_qubits
                operators = {word: exact(number(p, scope)) for word, p in s.words}
                put = erasure(exact(number(s.rates[0], scope)), operators, s.size, s.tag)
                qubits = [*chain(*line.groups)]
                to.append_from_stim_program_text(
                    stim_lines([put] if put else [], qubits, s.size, spare)
                )
                return
            for part in _without_zeros(line, scope):
                for one in shown(part, lambda of: str(float(exact(number(of, scope))))):
                    to.append_from_stim_program_text(one)

        for part in self.parts:
            round_ = out if part.times == 1 else stim.Circuit()
            for line in part.lines:
                add(round_, line)
            if part.times > 1:
                out.append(stim.CircuitRepeatBlock(part.times, round_))
        return counted(out) if self.reports else out

    @cached_property
    def proof(self) -> CircuitProof:
        """The proof that this is the noise of the model."""
        return CircuitProof(self)

    @cached_property
    def outcomes(self) -> Outcomes:
        """The detectors and observables, and how likely they are for quantum mechanics."""
        return Outcomes(self)

    @property
    def review(self) -> Text:
        """What is proved about the circuit, and what is not."""
        name, open_ = self.noise.title, self.noise.missing
        pairs = any(x.wrong and x.wrong.name == "uniform" for p in self.parts for x in p.lines)
        values = f" for all values of {listed(open_)}" if open_ else ""
        out = [
            f"{self.spec}\n{self.proof.status}",
            "",
            f"• All errors together have the law that the rules of {name} say{values}.",
            "• Without noise it is the circuit that you gave. This is compared here, not in Lean.",
            f"• {name} itself: {self.noise.proof.status}",
            "",
            "What a line such as DEPOLARIZE1(p) 0 does is a definition in NoiseStim.lean.",
            *[
                "Stim has no line such as MXX[uniform(p)] 0 1. The circuit has one more qubit for it, and independent errors: "
                "Lean proves that they have the same law (uniform_spread), and the tests check that they are written so."
            ]
            * pairs,
            *[
                "Every report has a detector of its own. That is proved.",
                "Stim has no line such as HERALDED_ERASE2(p) 0 1. The circuit has one more qubit for it, and each error that is reported "
                "flips this qubit, too. The tests check that; it is not in the proof.",
                "A line such as rec[-3] is the text of your circuit, where the reports are counted, too. This is computed by Python.",
            ]
            * (self.reports > 0),
            "The letters of MPP, detectors, and gates that a result controls have no noise and are not in the proof.",
            "A number of the circuit is the double that is nearest to the exact one.",
            "That a machine has this noise is an assumption. No proof is about that.",
        ]
        return Text("\n".join(out), prose=True)

    @property
    def text(self) -> str:
        """What is promised, and whether it is proved."""
        return f"{self.spec}\n{self.proof.status}"


def _without_zeros(line: Line, scope: Mapping[str, Any]) -> list[Line]:
    """A line without channels that have the probability 0."""

    def some(source: Source | None) -> bool:
        return source is not None and any(number(r, scope) for r in source.rates)

    if line.source:
        return [line] if some(line.source) else []
    inside = tuple(part for part in line.inside if some(part.source))
    return [line._replace(inside=inside, wrong=line.wrong if some(line.wrong) else None)]


class CircuitProof(Proved):
    """The proof that a circuit has the noise of a model."""

    theorems = 1

    def __init__(self, of: NoisyCircuit) -> None:
        self.of = of

    @property
    def gap(self) -> str:
        """Why there is no proof, or ""."""
        if self.of.why:
            return f"Lean does not know yet what this means: {self.of.why}"
        return self.of.noise.found._written[1]

    @cached_property
    def writer(self) -> _Lean:
        """Writes rates and lines for Lean."""
        return _Lean(self.of.noise.types)

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        parts = [(p.times, [line for line in p.lines if not line.note]) for p in self.of.parts]
        return Text("\n".join(self.with_notes(parts)))

    def with_notes(self, own: list[tuple[int, list[Line]]]) -> tuple[str, str]:
        """The text for Lean in two parts, for these lines. What needs the proof can stand between the two."""
        noise = self.of.noise
        kinds, write = noise.types, self.writer
        sets, turns = [], []
        for name, value in noise.numbers.items():
            if kinds[name].startswith("Set"):
                rows_ = sorted(x if isinstance(x, tuple) else (x,) for x in value)
                sets.append(f"({text(name)}, {row([row([*map(str, x)]) for x in rows_])})")
            elif kinds[name] == "𝒬 → 𝒬":
                pairs = row([f"({a}, {b})" for a, b in sorted(value.items())])
                turns.append(f"({text(name)}, {pairs})")
        inside = [(times, ",\n    ".join(map(write.line, some))) for times, some in own]
        lines = ",\n  ".join(f"⟨{times}, [\n    {some}]⟩" for times, some in inside)
        plain = [
            (n, [one for x in some if not x.note for one in shown(x, plain=True)])
            for n, some in own
        ]
        guard = ",\n  ".join(map(text, _looped(plain)))
        parts = [
            "import LogicalQ.NoiseLoops",
            "import LogicalQ.NoiseText",
            "set_option maxRecDepth 1000000",
            "namespace LogicalQ.Noise.Checked",
            f"/-!\n{self.of.spec}\n\n{bare(noise.definition)}\n-/",
            "",
            written(noise.definition),
            "",
            "/-- The sets and tables of qubits. -/",
            f"def data : Data := ⟨{row(sets)}, {row(turns)}⟩",
            "/-- The qubits that have noise while they rest. -/",
            f"def resting : List ℕ := {row([*map(str, self.of.resting)])}",
            f"def circuit : List Part := [\n  {lines}]",
            "",
            f"-- These are the lines of the circuit.\n#guard circuit.flatMap Part.text = [\n  {guard}]",
            "",
            "/-- This circuit has the noise of the model, for all values of its parameters. -/",
            "theorem fits : model.IsNoiseOf data resting (unroll circuit) := Model.fitsAll_right (by decide +kernel)",
            "",
            "#print axioms fits",
        ]
        return "\n".join(parts), "end LogicalQ.Noise.Checked\n"

    @property
    def _numbers(self) -> str:
        names = [n for n, kind in self.of.noise.types.items() if kind.endswith("ℝ")]
        return f" for every {listed(names)}{self.of.noise.found.within}" if names else ""

    @property
    def text(self) -> str:
        """The lines, each with the rule that it comes from."""
        out = [f"{self.of.spec}   {self.status}"]
        if self.of.why:
            return out[0]
        table = []
        for part in self.of.lines:
            loop = part.times > 1
            table += [(f"REPEAT {part.times} {{", "")] * loop
            for line in part.lines:
                own = line.source or line.wrong
                whys = [own.rule if own else ""]
                whys += [*(x.source.rule for x in line.inside if x.source), ""]
                table += zip(("    " * loop + one for one in shown(line)), whys)
            table += [("}", "")] * loop
        wide = min(50, max((len(a) for a, why in table if why), default=0))
        out += ["", *(f"  {a:{wide}}   {why}".rstrip() for a, why in table)]
        name = self.of.noise.title
        out += [f"  {LINE}", f"  {name}   {self.of.noise.proof.status}"]
        return "\n".join(out)


__all__ = ["CircuitProof", "NoisyCircuit", "Part", "lines_of", "shown"]
