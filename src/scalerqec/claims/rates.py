"""What a theorem is about, as numbers: the values at the beginning, what the decoder gets, what the event compares, and what each
error flips. From this, a derivation is searched, and the exact probability is found by a look at every case.

Nobody has to trust this file. Lean computes the same numbers again, and refuses a proof if one of them differs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from itertools import product
from operator import xor

import numpy as np
import stim

from ..language.expressions import Apply, Binary, Expression, Index, Name, Number, Unary
from ..language.shown import listed
from ..language.source import LanguageError
from ..logicalq import Noise
from ..logicalq import Program as Specified
from ..logicalq._algebra import Sum, Word, bits
from ..logicalq._meaning import Bits, Block, Measure, Qubits, Tick, Value, bit, pauli, placed
from ..logicalq._noise_on import Line, NoisyCircuit
from ..logicalq._noise_outcomes import Fault, Outcomes
from ..logicalq._statement import written
from .assertion import Assertion, comparisons
from .each import folded
from .ends import Places, merged, places
from .runs import Course, NoRule, Once, course, wires

CASES = 200_000
"""So many cases are looked at one by one."""
VALUES = 1024
"""For so many values of the bits of a theorem, such as x, the probability is calculated."""


@dataclass(frozen=True)
class Compared:
    """``A = B``, as the value of one operator: ``word = (−1)^sum``, or ``−(−1)^sum`` with a `sign`. `sum` has the numbers of the
    bits as a number.
    """

    word: Word
    sum: int
    sign: bool

    def odd(self, values: int) -> bool:
        """Whether it is −1 for these values of the bits."""
        return ((self.sum & values).bit_count() % 2 == 1) != self.sign


@dataclass(frozen=True)
class Part:
    """A comparison in the event, by the numbers of its operator, of the results and of the bits of the answer."""

    operators: tuple[int, ...]
    results: tuple[int, ...]
    answer: tuple[int, ...]


class _Flips(Outcomes):
    """What each error flips. Whether a circuit without noise has these outputs is no question here."""

    @staticmethod
    def _lines(lines: list[Line]) -> Iterator[tuple[Line, list[str]]]:
        for line in lines:
            yield line, []


def parts_of(e: object) -> Iterator[object]:
    """An expression and all expressions in it, but not the name in ``c[0]``."""
    yield e
    inside = e.parts if isinstance(e, Binary) else (e.of,) if isinstance(e, Unary) else ()
    for part in e.arguments if isinstance(e, Apply) else inside:
        yield from parts_of(part)


def short(comma: str, names: list[str]) -> str:
    """``a, b, c``, and ``a, …, e`` if there are more than three."""
    return comma.join(names if len(names) <= 3 else [names[0], "…", names[-1]])


def letters(word: Word) -> list[tuple[int, str]]:
    """The qubits of an operator, each with its letter."""
    return [(q, word.letter(q)) for q in bits(word.qubits)]


def minus(word: Word) -> bool:
    """Whether it is -1 times its letters.

    Raises:
        NoRule: If it is i times them. Then two operators do not commute.
    """
    turns = (word.a - (word.x & word.z).bit_count()) % 4
    if turns % 2:
        raise NoRule(
            "it compares two operators that do not commute, so they have no values together"
        )
    return turns == 2


class Experiment:
    """Programs with noise and a decoder, and an assertion about them.

    Raises:
        LanguageError: If a name in the text is not there, or is something else.
        NoRule: If there is no rule for something in it.
    """

    def __init__(self, tree: Assertion, programs: Mapping[str, Specified], noise: Noise) -> None:
        self.tree, self.noise = tree, noise
        self.programs = {(head := str(run.program.head)): programs[head] for run in tree.every}
        self.program = programs[str(tree.every[0].program.head)]
        self.title = self.program.title if tree.only else "one of the programs"
        self.course: Course = course(tree, programs)
        self.qubits = len(self.course.qubits)
        self._names()
        self._circuit()
        self.known = [self.compared(e, self.before) for e in tree.facts]
        self._start()
        self._parts()

    # Names

    def _names(self) -> None:
        tree, goes_in = self.tree, self.course.inputs
        self.outputs = self.course.outputs
        types = {n: typed for typed in tree.inputs for n in typed.names}
        self.apart = [n for typed in tree.inputs for n in typed.names if n not in goes_in]
        for name in self.apart:
            if str(types[name].type) != "𝒬":
                raise LanguageError(
                    f"{name} does not go into the program. A reference is one qubit, {name} : 𝒬",
                    types[name].place,
                )
        rest = {name: Qubits((self.qubits + i,)) for i, name in enumerate(self.apart)}
        self.size = self.course.size
        self.bits = [bit for own in tree.bits.values() for bit in own]
        self.reads = [str(a) for a in tree.decoder.arguments]
        got = self.course.read(tree.decoder.arguments[0]) if len(self.reads) == 1 else None
        if got is None:
            head = str(tree.only.program.head) if tree.only else "the programs"
            has = [n for n in tree.results if self.course.read(Name(n))]
            gives = "returns" if tree.only else "return"
            why = f"the bits of {head} are {', '.join(has)}" if has else f"{head} {gives} no bits"
            raise LanguageError(
                f"{tree.decoder.head} gets the bits of one result: {why}", tree.decoder.place
            )
        self.detectors = got
        self.event = tree.plain
        """The event without short names, with all ranges written out."""
        self.answers = len([*comparisons(self.event)])
        self._bits()

        def known(first: int) -> dict[str, Value]:
            number = iter(range(first, first + len(self.bits)))
            return {
                name: Bits(Sum(1 << next(number)) for _ in own) for name, own in tree.bits.items()
            }

        first = self.size + len(self.bits)
        answer = Bits(Sum(1 << first + i) for i in range(self.answers))
        self.before: dict[str, Value] = {**goes_in, **rest, **known(0)}
        self.after: dict[str, Value] = {
            **self.outputs,
            **rest,
            **known(self.size),
            tree.answer: answer,
        }

    def _bits(self) -> None:
        """Whether the event uses each bit of the answer once, in their order.

        Raises:
            NoRule: If not.
        """
        c, found = self.tree.answer, []
        for e in comparisons(self.event):
            of = [
                x for x in parts_of(e) if x == Name(c) or isinstance(x, Index) and x.of == Name(c)
            ]
            found.append([str(x) for x in of])
        want = [f"{c}[{i}]" for i in range(self.answers)]
        if found != [[x] for x in want] and found != [[c]]:
            how = (
                f"{c}, because there is one comparison"
                if len(want) == 1
                else f"{listed(want)}, one after the other"
            )
            raise NoRule(f"{c} has one bit for each comparison in the event: write {how}")

    def _circuit(self) -> None:
        self.measured: list[Word] = []
        for once in self.course.every:
            steps = [c for c in once.commands if not isinstance(c, Tick)]
            if not all(isinstance(c, Measure) for c in steps):
                raise NoRule(f"{self.title} does more than to measure operators")
            self.measured += [c.word for c in steps if isinstance(c, Measure)]
        self.circuit = self._with_noise_on(lambda once: once.on)
        if other := next(
            (r.noise for r in self.tree.every if r.noise not in (None, self.tree.noise)), None
        ):
            raise NoRule(f"{self.tree.noise} and {other} are two noise models")
        names = [n for typed in self.noise.parameters for n in typed.names]
        noise = self.tree.noise
        given = [str(a) for a in noise.arguments] if isinstance(noise, Apply) else []
        if given != names:
            raise LanguageError(
                f"write {self.noise.title}({', '.join(names)}): the parameters of a theorem have the names of those of the noise",
                noise.place,
            )
        kinds, numbers = self.noise.types, [n for n in names if n in self.tree.named("ℝ")]
        for name, kind in kinds.items():
            if kind not in ("ℝ", "Set 𝒬"):
                raise NoRule(f"{name} : {kind}, and a theorem has only numbers and sets of qubits")
            if (kind == "ℝ") != (name in numbers):
                what = "a number" if kind == "ℝ" else "a set of qubits"
                raise LanguageError(f"{name} is {what} in {self.noise.title}", noise.place)
        if len(numbers) != 1:
            raise NoRule(f"{self.noise.title} has {len(numbers)} numbers as parameters")
        self.parameter = numbers[0]
        self.sets = {n: wires(of.plain.parts, self.before) for n, of in self.tree.sets}
        """The qubits in each set that the noise has."""
        if self.sets:
            self.noise = self.noise(**{n: {*of} for n, of in self.sets.items()})

    def _with_noise_on(self, qubits: Callable[[Once], Sequence[int]]) -> stim.Circuit:
        """The programs, with the place ``at round`` on these qubits at the beginning of each one that has noise."""
        rows: list[str] = []
        for once in self.course.every:
            if once.noise:
                rows.append("I_ERROR[round] " + " ".join(map(str, qubits(once))))
            own = "MPP" if once.noise else "MPP[ideal]"
            words = [c.word for c in once.commands if isinstance(c, Measure)]
            rows += [f"{own} {'*'.join(f'{p}{q}' for q, p in letters(w))}" for w in words]
        return stim.Circuit("\n".join(rows))

    # What is known, and what is compared

    def compared(self, e: Expression, names: Mapping[str, Value]) -> Compared:
        """``A = B``, for operators or for bits."""
        assert isinstance(e, Binary)
        left, right = e.parts
        if any(self._operator(p) for p in e.parts):
            (a, s), (b, t) = pauli(left, names), pauli(right, names)
            word = a * b
            sign = minus(word)
        else:
            s, t = bit(left, names), bit(right, names)
            word, sign = Word(), False
        ones = [self.sum_in(c, e) for c in (s, t)]
        return Compared(word, ones[0][0] ^ ones[1][0], sign ^ ones[0][1] ^ ones[1][1])

    def _operator(self, e: Expression) -> bool:
        """Whether it is an operator, and not a bit."""
        if isinstance(e, Apply):
            return True
        if isinstance(e, Binary):
            return e.sign in ("^", "·") or any(map(self._operator, e.parts))
        return isinstance(e, Unary) and e.sign == "−"

    @staticmethod
    def sum_in(c: object, e: Expression) -> tuple[int, bool]:
        """The bits in an XOR, and whether a 1 is added."""
        from ..logicalq._algebra import Not

        added = False
        while isinstance(c, Not):
            c, added = c.of, not added
        if not isinstance(c, Sum):
            raise NoRule(f"{e} uses ∧ or ∨ inside of a comparison: only ⊕ has a rule there")
        return c.of, added

    def _start(self) -> None:
        """The values at the beginning: the checks of all blocks, and what the text says."""
        blocks = [v for v in self.course.inputs.values() if isinstance(v, Block)]
        checks = [Compared(placed(w, b), 0, False) for b in blocks for w in b.code.checks]
        self.lines = [*(replace_sign(c) for c in checks), *self.known]
        self.values: dict[int, int] = {}
        for i in range(len(self.bits)):
            found = next(
                (k for k, c in enumerate(self.lines) if c.sum == 1 << i and not c.sign), None
            )
            if found is not None:
                self.values[i] = found
        if 1 << len(self.bits) <= VALUES and not any(self.values_of_a_state()):
            raise NoRule(
                f"no state has these values at the beginning: {listed(map(str, self.tree.known))}"
            )
        self._line = {(c.word.x, c.word.z): c for c in reversed(self.lines)}
        for word in self.measured:
            if (word.x, word.z) not in self._line:
                raise NoRule(
                    f"{self.title} measures {self._shown(word)}, and nothing says what its value is at the beginning"
                )

    def state(self, values: int) -> stim.Tableau | None:
        """How to make a state with the values at the beginning, for these bits of the theorem. None if there is no such state."""
        qubits = self.qubits + len(self.apart)
        signed = []
        for line in self.lines:
            made = stim.PauliString(qubits)
            for q, letter in letters(line.word):
                made[q] = letter
            signed.append(-made if line.odd(values) else made)
        try:
            return stim.Tableau.from_stabilizers(
                signed, allow_redundant=True, allow_underconstrained=True
            )
        except ValueError:  # they do not commute, or one says the opposite of others
            return None

    def values_of_a_state(self) -> Iterator[bool]:
        """For each value of the bits of the theorem, whether there is a state for it. They are as many as VALUES at most."""
        for values in range(min(1 << len(self.bits), VALUES)):
            yield self.state(values) is not None

    def _without_errors(self, of: Compared) -> Compared:
        """Whether the two sides differ if no error happens and the answer is 0. This can depend on the bits of the theorem."""
        words = [of.word] * bool(of.word.qubits)
        words += [self.measured[i] for i in bits(of.sum & (1 << self.size) - 1)]
        lines = [self._line[w.x, w.z] for w in words]
        known = of.sum >> self.size & (1 << len(self.bits)) - 1
        return Compared(
            Word(),
            reduce(xor, (c.sum for c in lines), known),
            reduce(xor, (c.sign for c in lines), of.sign),
        )

    def differ(self, values: int) -> tuple[int, int]:
        """What the decoder gets, and which comparisons in the event are not equal, if no error happens and the answer is 0.

        The bits of the theorem have these values.
        """
        asked, parts = (
            sum(c.odd(values) << k for k, c in enumerate(of)) for of in (self.gets, self.begins)
        )
        return asked, parts

    @property
    def depends(self) -> bool:
        """Whether the probability can be another one for other bits of the theorem, such as x."""
        return any(c.sum for c in (*self.gets, *self.begins))

    @property
    def unlike(self) -> str:
        """Why the errors alone do not say whether the event happens, or ""."""
        tree = self.tree
        for i, c in enumerate(self.gets):
            if c.sum or c.sign:
                return f"{tree.decoder.head} gets {tree.decoder.arguments[0]}[{i}], and without errors this is {'not always' if c.sum else 'never'} 0"
        for e, c in zip(comparisons(self.event), self.begins, strict=True):
            if c.sum or c.sign:
                known = (
                    f", but at the beginning {listed(map(str, tree.known))}" if tree.known else ""
                )
                return f"the event has {e}{known}: without errors and with {tree.answer} = 0, the two sides are {'not always' if c.sum else 'never'} equal"
        return ""

    def _shown(self, word: Word) -> str:
        return (
            "".join(p for _, p in letters(word))
            + f"({', '.join((*self.course.qubits, *self.apart)[q] for q, _ in letters(word))})"
        )

    def _parts(self) -> None:
        """What the event compares."""
        self.parts: list[Part] = []
        self.operators: list[Word] = []
        self.begins: list[Compared] = []
        first, own = len(self.lines), (1 << self.size) - 1
        gets = [Compared(Word(), *self.sum_in(c, self.tree.decoder)) for c in self.detectors]
        self.asked = [tuple(first + i for i in bits(c.sum)) for c in gets]
        self.gets = [*map(self._without_errors, gets)]
        for e in comparisons(self.event):
            of = self.compared(e, self.after)
            if of.sign:
                raise NoRule(f"{e} has a sign that is not (−1)^ of a bit")
            if of.word.qubits and (of.word.x, of.word.z) not in self._line:
                raise NoRule(
                    f"the event has {e}, and nothing says what the value of this operator is at the beginning"
                )
            inputs = [i for i in range(len(self.bits)) if of.sum >> self.size + i & 1]
            if missing := next((self.bits[i] for i in inputs if i not in self.values), None):
                raise NoRule(f"{missing} is the value of no operator at the beginning")
            self.begins.append(self._without_errors(of))
            at = (len(self.operators),) if of.word.qubits else ()
            if of.word.qubits:
                self.operators.append(of.word)
            results = (*(first + i for i in bits(of.sum & own)), *(self.values[i] for i in inputs))
            self.parts.append(Part(at, results, tuple(bits(of.sum >> self.size + len(self.bits)))))
        assert [p.answer for p in self.parts] == [(i,) for i in range(len(self.parts))]

    # The errors

    @property
    def says(self) -> Expression:
        """The event as Lean prints it: without short names, and with ∀ and ∃ for ranges."""
        return folded(written(self.event, self.after), self.tree.letter)

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The circuit with the noise."""
        return self.noise.on(self.circuit)

    @property
    def errors(self) -> Places:
        """What each error flips.

        Raises:
            NoRule: If the noise is not the same at every place.
        """
        if self.places.shares:
            raise NoRule("the noise is not the same at every place")
        return self.places

    @cached_property
    def places(self) -> Places:
        """The same, also for noise with a probability of its own at each place: `Places.shares`."""
        if self.tree.on:
            # The place is on a qubit that is not there, so whatever happens elsewhere is not 'at round'.
            rows = _Flips(self.noise.on(self._with_noise_on(lambda _: [self.qubits]))).rows
            if any(row.place.split()[1:] != [str(self.qubits)] for row in rows):
                raise NoRule(
                    f"{self.noise.title} has more than 'at round', and only this can be on some of the qubits"
                )
        made, self._faults, self.sources = self._errors_in(self.circuit)
        return made

    @cached_property
    def everywhere(self) -> stim.Circuit:
        """The program with the place for the noise on all qubits."""
        return self._with_noise_on(lambda once: once.data)

    @cached_property
    def _all(self) -> tuple[Places, Sequence[Fault]]:
        return self._errors_in(self.everywhere)[:2]

    @property
    def drawn(self) -> Places:
        """The same for the graph of the decoder, which does not know that only some of the qubits have noise."""
        return self._all[0] if self.tree.on else self.places

    def edge(self, v: int) -> list[str]:
        """The errors of the noise on all qubits that flip `v`, such as ``X(q[2])``. They are one edge of the graph."""
        places, rows = self._all
        table = zip(places.flips, rows, strict=True)
        return [self._error(row, i) for flips, row in table for i, x in enumerate(flips) if x == v]

    def _errors_in(self, circuit: stim.Circuit) -> tuple[Places, Sequence[Fault], Sequence[Fault]]:
        """What each error flips, the errors at each place, and the same with the places where no error flips anything."""
        rows = str(circuit).splitlines()
        first = len(self.lines)
        count = len(self.measured)
        rows += [
            "DETECTOR " + " ".join(f"rec[{i - first - count}]" for i in ones) for ones in self.asked
        ]
        for k, part in enumerate(self.parts):
            targets = [f"{p}{q}" for i in part.operators for q, p in letters(self.operators[i])]
            targets += [f"rec[{i - first - count}]" for i in part.results if i >= first]
            rows.append(f"OBSERVABLE_INCLUDE({k}) {' '.join(targets)}")
        if self.noisy.why:
            raise NoRule(self.noisy.why)
        found = _Flips(self.noise.on(stim.Circuit("\n".join(rows))))
        table = [[(v, rate.of, rate.parts) for v, rate in row.sets] for row in found.rows]
        size = self.parameter, len(self.asked), len(self.parts)
        made, kept = places(table, *size), found.rows
        if isinstance(made, str):
            made = merged(table, *size)
            kept = [row for row in kept if any(v for v, _ in row.sets)]
        if isinstance(made, str):
            raise NoRule(made)
        return made, kept, found.rows

    def model(self, p: Fraction) -> stim.DetectorErrorModel:
        """The errors for a decoder: each one flips detectors, and the comparisons of the event.

        They are those of the noise on all qubits. It names all detectors and all comparisons, also those that no error flips: the decoder answers
        for them, too. The flipped results of all rounds come first, and then the other errors. Two errors that flip the same are one error of the
        model, at the place of the first one.
        """
        chances: dict[int, float] = {}
        drawn = self.drawn
        kept = self._all[1] if self.tree.on else self._faults
        rows = zip(drawn.flips, drawn.shares or [1] * drawn.count, kept, strict=True)
        for row, share, _ in sorted(rows, key=lambda x: not _is_result(x[2])):
            for v in row:
                one, old = float(p * share / drawn.parts), chances.get(v, 0.0)
                chances[v] = old * (1 - one) + one * (1 - old)
        made, many = stim.DetectorErrorModel(), len(self.asked)
        for v, chance in chances.items():
            if v:
                ends = [
                    stim.target_relative_detector_id(i)
                    if i < many
                    else stim.target_logical_observable_id(i - many)
                    for i in bits(v)
                ]
                made.append("error", chance, ends)
        for i in range(many):
            made.append("detector", [], [stim.target_relative_detector_id(i)])
        for k in range(len(self.parts)):
            made.append("logical_observable", [], [stim.target_logical_observable_id(k)])
        return made

    def happens(self, value: int, answer: int | None) -> bool:
        """Whether the event happens, if the errors flip the comparisons `value`, and this is the answer."""
        every = iter(
            [answer is None or bool((value ^ answer) >> k & 1) for k in range(len(self.parts))]
        )

        def of(e: Expression) -> bool:
            if isinstance(e, Unary):
                return not of(e.of)
            assert isinstance(e, Binary)
            if e.sign in ("∧", "∨"):
                parts = [*map(of, e.parts)]
                return all(parts) if e.sign == "∧" else any(parts)
            unequal = next(every)
            return unequal if e.sign == "≠" else not unequal

        return of(self.event)

    def one(self, a: int, b: int) -> bool:
        """Whether, for each answer, the event happens with the errors that flip `a`, or with those that flip `b`."""
        answers = [None, *range(1 << len(self.parts))]
        return all(self.happens(a, c) or self.happens(b, c) for c in answers)

    @cached_property
    def never(self) -> bool:
        """Whether the event does not happen if the answer is what the errors flip."""
        return not any(self.happens(a, a) for a in range(1 << len(self.parts)))

    def cases(self) -> Iterator[tuple[tuple[int, ...], int]]:
        """Each case: which error happens at each place, 0 for none, and what they flip together."""
        rows = [(0, *row) for row in self.errors.flips]
        for choice in product(*(range(len(row)) for row in rows)):
            yield choice, reduce(lambda v, x: v ^ x[0][x[1]], zip(rows, choice), 0)

    def choice(self, names: Iterable[str]) -> tuple[int, ...]:
        """The case with these errors, such as ``X(q[0])``, or ``X[0]`` if only one register goes into the program.

        Raises:
            ValueError: If one of them is no error of this noise, or if two of them are at the same place.
        """
        many, registers = self.errors.errors, [str(a) for a in self.tree.every[0].program.arguments]
        known = {
            self._error(row, i): (place, i + 1)
            for place, row in enumerate(self._faults)
            for i in range(many)
        }
        found = [0] * self.errors.count
        for name in names:
            short = re.fullmatch(r"([XYZ]+)(\[\d+\])", name) if len(registers) == 1 else None
            whole = f"{short[1]}({registers[0]}{short[2]})" if short else name
            if whole not in known:
                there = [*known] if len(known) <= 9 else [*known][:9] + ["…"]
                raise ValueError(f"{name} is no error of this noise. There are {', '.join(there)}")
            place, i = known[whole]
            if found[place]:
                raise ValueError(f"only one error happens at the place of {name}")
            found[place] = i
        return tuple(found)

    def flipped(self, choice: Sequence[int]) -> int:
        """What the errors of a case flip together."""
        return reduce(xor, (row[i - 1] for row, i in zip(self.errors.flips, choice) if i), 0)

    def names(self, choice: tuple[int, ...]) -> str:
        """The errors of a case, such as ``X(q[0])·X(q[2])``."""
        rows = zip(choice, self._faults, strict=True)
        return "·".join(self._error(row, i - 1) for i, row in rows if i)

    def _error(self, row: Fault, i: int) -> str:
        """Such as ``X(q[0])``, or ``flip(ZZ(q[0], q[1]))`` for the result of a measurement."""
        if _is_result(row):
            name, *targets = row.place.removeprefix("result of ").split()
            if name == "MPP":
                targets = targets[0].split("*")
                letters = "".join(x[0] for x in targets)
                targets = [x[1:] for x in targets]
            else:  # M, MX, MRY or MXX
                letters = (name[-1] if name[-1] in "XYZ" else "Z") * len(targets)
            return f"flip({letters}({', '.join(self.qubit(int(q)) for q in targets)}))"
        qubits = [self.qubit(int(q)) for q in row.place.split()[1:]]
        return f"{row.words[i]}({', '.join(qubits)})" if row.words else f"error {i} of {row.place}"

    def qubit(self, q: int) -> str:
        """The name of a qubit, such as ``q[0]``."""
        for name, value in self.before.items():
            if isinstance(value, Qubits) and q in value:
                return name if len(value) == 1 else f"{name}[{value.index(q)}]"
        raise LookupError(q)

    @cached_property
    def kinds(self) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
        """If at every place one of the same errors on one qubit can happen, and each qubit is there once: these errors, and the qubits."""
        assert self.places.count == len(self._faults)
        words = {row.words for row in self._faults}
        if len(words) > 1 or () in words:
            return None
        places = [tuple(map(int, row.place.split()[1:])) for row in self._faults]
        if any(len(p) > 1 for p in places) or len({*places}) < len(places):
            return None
        return words.pop(), tuple(q for (q,) in places)

    @cached_property
    def sorts(self) -> str | None:
        """If only one thing can happen at each place: ``6 times X on a qubit and 4 times a flipped result``."""
        assert self.places.count == len(self._faults)
        found = []
        for row in self._faults:
            if _is_result(row):
                found.append("a flipped result")
            elif len(row.words) == 1 and len(row.place.split()) == 2:
                found.append(f"{row.words[0]} on a qubit")
            else:
                return None
        return " and ".join(f"{found.count(x)} times {x}" for x in dict.fromkeys(found))

    def part(self, share: int) -> Expression:
        """The probability ``share·p/parts``: ``p``, ``2·p`` or ``2·p/3``."""
        parts, name = self.places.parts, Name(self.parameter)

        def whole(k: int) -> Expression:
            return name if k == 1 else Binary("·", (Number(k), name))

        if share % parts == 0:
            return whole(share // parts)
        return Binary("/", (whole(share), Number(parts)))

    @cached_property
    def own_sorts(self) -> str:
        """For places with their own probabilities: ``432 times X or Y on a qubit, each with probability 2·p/3, and 216 times …``."""
        found = []
        for row, share in zip(self._faults, self.places.shares, strict=True):
            if _is_result(row):
                found.append(("a flipped result", share))
            elif row.words and len(row.place.split()) == 2:
                same = [w for w, (v, _) in zip(row.words, row.sets, strict=True) if v]
                found.append((f"{' or '.join(same)} on a qubit", share))
            else:
                raise NoRule("the noise is not the same at every place")
        return ", and ".join(
            f"{found.count(x)} times {x[0]}, each with probability {self.part(x[1])}"
            for x in dict.fromkeys(found)
        )

    @cached_property
    def effects(self) -> str:
        """What the kernel puts together: ``on each qubit X and Y flip the same, so they are one error with probability 2·p/3, and Z …``."""
        assert self.places.shares
        qubits, nothing = [], 0
        for row in self.sources:
            if _is_result(row):
                nothing += not any(v for v, _ in row.sets)
            else:
                of = [*zip(row.words, (v for v, _ in row.sets), strict=True)]
                qubits.append((tuple(w for w, v in of if v), tuple(w for w, v in of if not v)))
        if len({*qubits}) != 1:
            raise NoRule("the noise is not the same on every qubit")
        same, zero = qubits[0]
        return "".join(
            [
                f"on each qubit {' and '.join(same)} flip the same, so they are one error with probability {self.part(self.places.shares[0])}",
                f", and {' and '.join(zero)} flips nothing" if zero else "",
                f"; {nothing} of the flipped results flip nothing" if nothing else "",
            ]
        )

    @cached_property
    def together(self) -> str:
        """The errors at all places together, and the logical operator that this is: ``X(q[0])·X(q[1])·X(q[2]) = X̄(q)``."""
        if self.kinds is None or len(self.kinds[0]) > 1:
            return "the errors at all places"
        (letter,), qubits = self.kinds
        every = reduce(
            Word.__mul__,
            (
                Word(int(letter == "Y"), (letter in "XY") << q, (letter in "YZ") << q)
                for q in qubits
            ),
        )
        same = ""
        for name, value in self.before.items():
            if isinstance(value, Block):
                numbers = range(len(value.code.X))
                heads = [
                    Name(bar) if len(numbers) == 1 else Index(Name(bar), Number(i))
                    for i in numbers
                    for bar in ("X̄", "Ȳ", "Z̄")
                ]
                for operator in (Apply(head, (Name(name),)) for head in heads):
                    word = every * pauli(operator, self.before)[0]
                    if not same and not word.qubits and not minus(word):
                        same = f" = {operator}"
        return short("·", [f"{letter}({self.qubit(q)})" for q in qubits]) + same

    def answered(self, decoder: object, of: Sequence[int] | None = None) -> list[int | None]:
        """The answers of a decoder for these syndromes, or for all."""
        many = len(self.asked)
        wide = (many + 7) // 8
        if of is None:
            rows = np.arange(1 << many, dtype="<u8").view(np.uint8).reshape(-1, 8)[:, :wide]
        else:
            data = b"".join(x.to_bytes(wide, "little") for x in of)
            rows = np.frombuffer(data, dtype=np.uint8).reshape(len(of), wide)
        found, none = decoder.attempt(rows)  # type: ignore[attr-defined]
        numbers = [int.from_bytes(bytes(row), "little") for row in found]
        return [None if no else x for x, no in zip(numbers, none, strict=True)]


def _is_result(row: Fault) -> bool:
    """Whether the only error of this place is a flipped result."""
    return row.place.startswith("result of ")


def replace_sign(c: Compared) -> Compared:
    """A check of a code with its sign."""
    return Compared(c.word, c.sum, minus(c.word))
