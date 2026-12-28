"""What a theorem is about, as numbers: the values at the beginning, what the decoder gets, what the event compares, and what each
error flips. From this, a derivation is searched, and the exact probability is found by a look at every case.

Nobody has to trust this file. Lean computes the same numbers again, and refuses a proof if one of them differs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from itertools import product
from operator import xor

import numpy as np
import stim

from ..language.expressions import Apply, Binary, Expression, Index, Name, Number, Unary
from ..language.shown import listed, many
from ..language.source import LanguageError
from ..logicalq import Noise
from ..logicalq import Program as Specified
from ..logicalq._algebra import Sum, Word, bits
from ..logicalq._meaning import (
    Bits,
    Block,
    Meaning,
    Measure,
    Qubits,
    Tick,
    Value,
    bit,
    commands,
    pauli,
    placed,
)
from ..logicalq._noise_on import Line, NoisyCircuit
from ..logicalq._noise_outcomes import Fault, Outcomes
from .assertion import Assertion, comparisons
from .ends import Places, places

CASES = 200_000
"""So many cases are looked at one by one."""
VALUES = 1024
"""For so many values of the bits of a theorem, such as x, the probability is calculated."""


class NoRule(ValueError):
    """Something that the text can say, but for which there is no rule yet."""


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
    """A program with noise and a decoder, and an assertion about them.

    Raises:
        LanguageError: If a name in the text is not there, or is something else.
        NoRule: If there is no rule for something in it.
    """

    def __init__(self, tree: Assertion, program: Specified, noise: Noise) -> None:
        self.tree, self.program, self.noise = tree, program, noise
        self.made: Meaning = program.cases[0]
        self.qubits = len(self.made.qubits)
        self._names()
        self._circuit()
        self.known = [self.compared(e, self.before) for e in tree.known]
        self._start()
        self._parts()

    # Names

    def _names(self) -> None:
        tree, made = self.tree, self.made
        goes_in = {n: v for n, v in made.inputs.items() if isinstance(v, (Qubits, Bits))}
        head = str(tree.program.head)
        named = [str(a) for a in tree.program.arguments]
        for what, has, names in (
            ("takes", [*goes_in], named),
            ("returns", [*made.outputs], tree.results),
        ):
            if len(has) != len(names):
                raise LanguageError(
                    f"{head} {what} {listed(has)}, and here {'is' if len(names) == 1 else 'are'} {many(len(names), 'name')}",
                    tree.program.place,
                )
        goes_in = dict(zip(named, goes_in.values()))
        self.outputs: dict[str, Value] = dict(zip(tree.results, made.outputs.values()))
        types = {n: typed for typed in tree.inputs for n in typed.names}
        for name, value in goes_in.items():
            if name not in types:
                raise LanguageError(f"{{ … }} has to say what {name} is", tree.place)
            if isinstance(value, Bits) or isinstance(value, Block) and value.signs:
                raise NoRule(f"{name} brings bits into the program")
            kind = value.code.name if isinstance(value, Block) else "𝒬"
            if str(types[name].type) != kind:
                raise LanguageError(
                    f"{name} is {kind} in the program, not {types[name].type}", types[name].place
                )
        self.apart = [n for typed in tree.inputs for n in typed.names if n not in goes_in]
        for name in self.apart:
            if str(types[name].type) != "𝒬":
                raise LanguageError(
                    f"{name} does not go into the program. A reference is one qubit, {name} : 𝒬",
                    types[name].place,
                )
        rest = {name: Qubits((self.qubits + i,)) for i, name in enumerate(self.apart)}
        self.size = sum(c.size for c in commands(made.own))
        self.bits = tree.named("𝔹")
        self.reads = [str(a) for a in tree.decoder.arguments]
        got = self.outputs.get(self.reads[0]) if len(self.reads) == 1 else None
        if not isinstance(got, Bits):
            has = [n for n, v in self.outputs.items() if isinstance(v, Bits)]
            why = f"the bits of {head} are {', '.join(has)}" if has else f"{head} returns no bits"
            raise LanguageError(
                f"{tree.decoder.head} gets the bits of one result: {why}", tree.decoder.place
            )
        self.detectors = got
        self.answers = len([*comparisons(tree.whole)])
        self._bits()

        def known(first: int) -> dict[str, Value]:
            return {name: Bits((Sum(1 << first + i),)) for i, name in enumerate(self.bits)}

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
        for e in comparisons(self.tree.whole):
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
        made = self.made
        steps = [c for c in commands(made.own) if not isinstance(c, Tick)]
        if made.known or not all(isinstance(c, Measure) for c in steps):
            raise NoRule(f"{self.program.title} does more than to measure operators")
        self.measured = [c.word for c in steps if isinstance(c, Measure)]
        self.data = [q for v in made.inputs.values() if isinstance(v, Qubits) for q in v]
        self.places = [*map(self._place, self.tree.on)] or self.data
        self.circuit = self._with_noise_on(self.places)
        names = [n for typed in self.noise.parameters for n in typed.names]
        noise = self.tree.noise
        given = [str(a) for a in noise.arguments] if isinstance(noise, Apply) else []
        if given != names:
            raise LanguageError(
                f"write {self.noise.title}({', '.join(names)}): the parameters of a theorem have the names of those of the noise",
                noise.place,
            )
        if len(names) != 1:
            raise NoRule(f"{self.noise.title} has {len(names)} parameters")
        self.parameter = names[0]

    def _place(self, e: Expression) -> int:
        """The number of a qubit such as ``q[0]``."""
        name, at = (e.of, e.at) if isinstance(e, Index) else (e, None)
        (value,) = (v for n, v in self.before.items() if n == str(name))
        assert isinstance(value, Qubits)
        number = at.value if isinstance(at, Number) else 0
        if (at is None and len(value) > 1) or number not in range(len(value)):
            there = listed(f"{name}[{i}]" for i in range(len(value)))
            if len(value) > 3:
                there = f"{name}[0] to {name}[{len(value) - 1}]"
            raise LanguageError(f"{e} is no qubit of {name}, which has {there}", e.place)
        return value[int(number)]

    def _with_noise_on(self, qubits: Sequence[int]) -> stim.Circuit:
        """The program, with the place ``at round`` on these qubits at its beginning."""
        rows = ["I_ERROR[round] " + " ".join(map(str, qubits))]
        rows += ["MPP " + "*".join(f"{p}{q}" for q, p in letters(w)) for w in self.measured]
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
        blocks = [v for v in self.made.inputs.values() if isinstance(v, Block)]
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
                    f"{self.program.title} measures {self._shown(word)}, and nothing says what its value is at the beginning"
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
        for e, c in zip(comparisons(tree.whole), self.begins, strict=True):
            if c.sum or c.sign:
                known = (
                    f", but at the beginning {listed(map(str, tree.known))}" if tree.known else ""
                )
                return f"the event has {e}{known}: without errors and with {tree.answer} = 0, the two sides are {'not always' if c.sum else 'never'} equal"
        return ""

    def _shown(self, word: Word) -> str:
        return (
            "".join(p for _, p in letters(word))
            + f"({', '.join((*self.made.qubits, *self.apart)[q] for q, _ in letters(word))})"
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
        for e in comparisons(self.tree.whole):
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

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The circuit with the noise."""
        return self.noise.on(self.circuit)

    @cached_property
    def errors(self) -> Places:
        """What each error flips.

        Raises:
            NoRule: If the noise is not the same at every place.
        """
        if self.tree.on:
            # The place is on a qubit that is not there, so whatever happens elsewhere is not 'at round'.
            rows = _Flips(self.noise.on(self._with_noise_on([self.qubits]))).rows
            if any(row.place.split()[1:] != [str(self.qubits)] for row in rows):
                raise NoRule(
                    f"{self.noise.title} has more than 'at round', and only this can be on some of the qubits"
                )
        made, self._faults = self._errors_in(self.circuit)
        return made

    @cached_property
    def everywhere(self) -> stim.Circuit:
        """The program with the place for the noise on all qubits."""
        return self._with_noise_on(self.data)

    @cached_property
    def _all(self) -> tuple[Places, Sequence[Fault]]:
        return self._errors_in(self.everywhere)

    @property
    def drawn(self) -> Places:
        """The same for the graph of the decoder, which does not know that only some of the qubits have noise."""
        return self._all[0] if self.tree.on else self.errors

    def edge(self, v: int) -> list[str]:
        """The errors of the noise on all qubits that flip `v`, such as ``X(q[2])``. They are one edge of the graph."""
        places, rows = self._all
        table = zip(places.flips, rows, strict=True)
        return [self._error(row, i) for flips, row in table for i, x in enumerate(flips) if x == v]

    def _errors_in(self, circuit: stim.Circuit) -> tuple[Places, Sequence[Fault]]:
        """What each error flips, and the errors."""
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
        made = places(table, self.parameter, len(self.asked), len(self.parts))
        if isinstance(made, str):
            raise NoRule(made)
        return made, found.rows

    def model(self, p: Fraction) -> stim.DetectorErrorModel:
        """The errors for a decoder: each one flips detectors, and the comparisons of the event.

        They are those of the noise on all qubits. It names all detectors and all comparisons, also those that no error flips: the decoder answers
        for them, too.
        """
        chances: dict[int, float] = {}
        for row in self.drawn.flips:
            for v in row:
                one, old = float(p / self.drawn.parts), chances.get(v, 0.0)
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

        return of(self.tree.whole)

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
        many, registers = self.errors.errors, [str(a) for a in self.tree.program.arguments]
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
        """If at every place one of the same errors on one qubit can happen: these errors, and the qubits."""
        assert self.errors.count == len(self._faults)
        places = [tuple(map(int, row.place.split()[1:])) for row in self._faults]
        words = {row.words for row in self._faults}
        if len(words) > 1 or () in words or any(len(p) > 1 for p in places):
            return None
        return words.pop(), tuple(q for (q,) in places)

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
        rows = np.arange(1 << many, dtype="<u8") if of is None else np.array(of, dtype="<u8")
        packed = rows.view(np.uint8).reshape(-1, 8)[:, : (many + 7) // 8]
        found, none = decoder.attempt(packed)  # type: ignore[attr-defined]
        numbers = [int.from_bytes(bytes(row), "little") for row in found]
        return [None if no else x for x, no in zip(numbers, none, strict=True)]


def replace_sign(c: Compared) -> Compared:
    """A check of a code with its sign."""
    return Compared(c.word, c.sum, minus(c.word))
