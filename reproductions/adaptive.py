"""The error rate of a program that decides by itself what it measures next, for every p, as a file for Lean.

Such a program needs no decoder: its text says which results lead to which correction, and it returns the correction. A reference qubit r is entangled with the logical qubit at the
beginning, so one statement is about every state of the logical qubit, and the event is that any logical error is left:

    { X̄(q)·X(r) = 1, Z̄(q)·Z(r) = 1 }  { ℙ[ A(q)·X(r) ≠ (−1)^x ∨ B(q)·Z(r) ≠ (−1)^z ] }  (q, x, z ← P(q)) ∥ noise

Every run takes one way through the program. A way is a circuit without decisions, so its errors flip sums of its results. The decisions on this way and the event are one condition on such sums,
and `_events` finds how often it holds, for every p. The numbers of all ways are added up. Python only searches: the kernel follows the program from one decision to the next, compares each way with its
table of errors, and finds the numbers again.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from typing import Any

import numpy as np
import stim
from cat_curves import _pair, _printed, _raised

from scalerqec.certify import _events, _spectrum
from scalerqec.claims.derived import Read, Step
from scalerqec.claims.edges import shares_of
from scalerqec.claims.schemes.form import HOLDS, AtP, EveryP
from scalerqec.claims.schemes.near import _lines, _strings
from scalerqec.logicalq import Noise, Program
from scalerqec.logicalq._algebra import Both, Not, Sum, Word
from scalerqec.logicalq._meaning import Command, Decide, Gate, Measure, Prepare, commands, size
from scalerqec.logicalq._noise_lean import written

UNIT = 15
"""The probabilities of all errors are multiples of p/15."""
MOST = 7
"""The numbers of runs with 0, 1, …, 7 errors are exact."""
CUTS = 10**4
"""The cuts of `Crossing.numbers` are whole numbers divided by this."""

Numbers = tuple[int, ...]
"""An XOR of results: their numbers. The first ones are the values that are known at the beginning."""
Formula = bool | tuple[Any, ...]
"""A bit that depends on results: ``("bit", numbers)``, ``("not", f)``, ``("and", f, g)``, ``("xor", f, g)``, or a value."""
HIDDEN, ZERO = -1, -2
"""A result of the program that no line can use, and one of the other side of a decision"""


@dataclass(frozen=True)
class Part:
    """The lines from one decision to the next, and the decision: an XOR of results. The two ways begin after it."""

    commands: tuple[Command, ...]
    results: tuple[int, ...]
    asks: Numbers = ()
    yes: Part | None = None
    no: Part | None = None

    def __iter__(self) -> Iterator[Part]:
        yield self
        for part in (self.yes, self.no):
            if part:
                yield from part


def _ones(x: int) -> list[int]:
    return [i for i in range(x.bit_length()) if x >> i & 1]


def _numbers(of: Sum, results: Sequence[int]) -> Numbers:
    found = [results[i] for i in _ones(of.of) if i < len(results)]
    assert HIDDEN not in found
    return tuple(sorted(x for x in found if x != ZERO))


def _parts(commands: Sequence[Command | int], results: Sequence[int], number: int) -> Part:
    """The program as a tree. `results` has for each result of the program its number in a run. A number among the commands is how many more results the other way has."""
    results, plain = [*results], list[Command]()
    for k, c in enumerate(commands):
        if isinstance(c, int):
            results += [ZERO] * c
        elif isinstance(c, Decide):
            assert isinstance(c.condition, Sum)
            yes, no = (
                _parts([*way, c.size - size(way), *commands[k + 1 :]], results, number)
                for way in (c.yes, c.no)
            )
            return Part((*plain,), (*results,), _numbers(c.condition, results), yes, no)
        else:
            plain.append(c)
            if isinstance(c, Prepare):
                results.append(HIDDEN)
            if isinstance(c, Measure):
                results.append(number)
                number += 1
    return Part((*plain,), (*results,))


def _folded(of: Any, results: Sequence[int], known: Mapping[Numbers, bool]) -> Formula:
    """A bit that the program returns, where the decisions on this way are known."""
    if isinstance(of, Sum):
        some = _numbers(of, results)
        if some in known:
            return known[some]
        # as Lean does, put in the values of single results
        rest = tuple(x for x in some if (x,) not in known)
        odd = sum(known[x,] for x in some if (x,) in known) % 2 == 1
        bit: Formula = known.get(rest, ("bit", rest)) if rest else False
        return bit if not odd else not bit if isinstance(bit, bool) else ("not", bit)
    if isinstance(of, Not):
        a = _folded(of.of, results, known)
        return not a if isinstance(a, bool) else ("not", a)
    assert isinstance(of, Both)
    if of.sign == "∨":
        return _folded(Not(Both("∧", Not(of.left), Not(of.right))), results, known)
    a = _folded(of.left, results, known)
    if (
        of.sign == "∧" and a is False
    ):  # the other side can be about results that this way does not have
        return False
    b = _folded(of.right, results, known)
    if of.sign == "∧":
        return b if a is True else a if b is True else b is not False and ("and", a, b)
    assert of.sign == "⊕"
    for one, other in ((a, b), (b, a)):
        if isinstance(one, bool):
            return other if not one else not other if isinstance(other, bool) else ("not", other)
    return ("xor", a, b)


def _atoms(f: Formula) -> list[Numbers]:
    if isinstance(f, bool):
        return []
    return [f[1]] if f[0] == "bit" else [x for g in f[1:] for x in _atoms(g)]


def _value(f: Formula, of: Mapping[Numbers, Any]) -> Any:
    """The value of a bit: of one, or of an array of them."""
    if isinstance(f, bool):
        return np.bool_(f)
    match f[0]:
        case "bit":
            return np.asarray(of[f[1]], dtype=bool)
        case "not":
            return ~_value(f[1], of)
        case "and":
            return _value(f[1], of) & _value(f[2], of)
    return _value(f[1], of) ^ _value(f[2], of)


def _word(w: Word) -> list[tuple[int, str]]:
    return [(q, "IXZY"[(w.x >> q & 1) + 2 * (w.z >> q & 1)]) for q in _ones(w.x | w.z)]


def _product(w: Word, *more: tuple[int, str]) -> str:
    return "*".join(f"{letter}{q}" for q, letter in (*_word(w), *more))


def _mask(some: Numbers) -> int:
    return sum(1 << i for i in some)


@dataclass(frozen=True)
class Way:
    """One way through the program: a circuit without decisions.

    Attributes:
        of: The theorem.
        parts: What it runs.
        decided: The decisions on it.
    """

    of: Adaptive
    parts: tuple[Part, ...]
    decided: tuple[tuple[Numbers, bool], ...]

    @cached_property
    def _checks(self) -> dict[Numbers, int]:
        """For each XOR of results that is needed, the known values at the beginning that it is the XOR of, as a mask."""
        of, count = self.of, len(self.of.known)
        qubits = " ".join(str(q) for q in sorted({q for w in of.known for q, _ in w}))
        body = [f"DEPOLARIZE1(0.75) {qubits}", *of.start, *self.lines]
        runs = stim.Circuit("\n".join(body)).compile_sampler(seed=1).sample(64)
        columns = [int("".join(map(str, column)), 2) for column in runs.T.astype(int)]

        def total(some: Sequence[int]) -> int:
            return reduce(lambda x, i: x ^ columns[i], some, 0)

        found = {total(_ones(m)): m for m in range(1 << count)}
        assert len(found) == 1 << count
        return {s: found[total(s)] for s in (*(k for k, _ in self.decided), *self._some)}

    @cached_property
    def lines(self) -> list[str]:
        """The circuit for Stim, line by line."""
        return [line for part in self.parts for line in _stim(part.commands)]

    @cached_property
    def returns(self) -> tuple[Formula, ...]:
        """The bits that the program returns."""
        known = dict(self.decided)
        return tuple(_folded(b, self.parts[-1].results, known) for b in self.of.bits)

    @cached_property
    def _some(self) -> list[Numbers]:
        """What the returned bits depend on, the earliest first."""
        return sorted(
            {x for f in self.returns for x in _atoms(f)}, key=lambda s: (max(s), len(s), s)
        )

    @cached_property
    def _found(self) -> tuple[list[Numbers], dict[Numbers, tuple[int, ...]]]:
        """The bits of the table, and for each XOR that is needed those that it is the XOR of.

        Each bit is about at most one of the known values at the beginning: Lean looks for one line. The decisions for which this is true are the first bits. Those that are 0 on this way
        are in no other XOR, so the event does not ask for them.
        """
        alone = [k for k, _ in self.decided if self._checks[k].bit_count() <= 1]
        zero = {k for k, v in self.decided if not v and k in alone}
        needed = [s for s in (*(k for k, _ in self.decided), *self._some) if s not in zero]
        span = {0: 0}
        for s in needed:
            if _mask(s) not in span:
                span |= {x ^ _mask(s): v ^ self._checks[s] for x, v in span.items()}
        good = [(*_ones(x),) for x, v in span.items() if x and v.bit_count() <= 1]
        good.sort(key=lambda s: (s not in alone, s not in self._some, max(s), len(s), s))
        bits, have = [*alone], {0: ()}
        for s in good:
            if _mask(s) not in have:
                if s not in bits:
                    bits.append(s)
                k = bits.index(s)
                have |= {x ^ _mask(s): (*c, k) for x, c in have.items()}
        assert len(have) == len(span)
        return bits, {s: have[_mask(s)] for s in needed} | {s: (bits.index(s),) for s in zero}

    @property
    def table(self) -> list[Numbers]:
        """The bits of the table: XORs of results that are 0 without errors."""
        return self._found[0]

    @cached_property
    def rows(self) -> list[tuple[tuple[int, int], ...]]:
        """For each place of an error: which bits its errors flip, and their shares of 1/15. Behind the bits are the two comparisons of the event."""
        of, one = self.of, Fraction(1, 100)
        body = [*of.start, *self.lines, *of.end]
        count = sum(line.startswith("M") for line in body)
        both = len(of.known)
        # a bit is 0 only together with the known value that it repeats
        runs = stim.Circuit("\n".join(body)).compile_sampler(seed=1).sample(64)

        def whole(some: Numbers) -> list[int]:
            for more in ([], *([k] for k in range(both))):
                if not np.bitwise_xor.reduce(runs[:, [*some, *more]], axis=1).any():
                    return [*some, *more]
            raise ValueError(f"the XOR of the results {some} is not 0 without errors")

        ends = [[count - 2 + i, both - 2 + i] for i in range(2)]
        detectors = [
            "DETECTOR " + " ".join(f"rec[{i - count}]" for i in some)
            for some in (*map(whole, self.table), *ends)
        ]
        noisy = of.noise(p=one).on(stim.Circuit("\n".join([*body, *detectors])))
        out = []
        for row in shares_of(noisy):
            shares = [(v, k / one * UNIT) for v, k in row]
            assert all(k.denominator == 1 for _, k in shares)
            rest = UNIT - sum(k for _, k in shares)
            out.append((*((v, int(k)) for v, k in shares), *([(0, int(rest))] if rest else [])))
        return out

    @cached_property
    def about(self) -> list[int]:
        """The event is about these bits: all others are 0 on this way."""
        zero = {self._found[1][k] for k, v in self.decided if not v}
        return [i for i in range(len(self.table) + 2) if (i,) not in zero]

    @cached_property
    def event(self) -> _events.Event:
        """How often a run takes this way and ends with a logical error."""
        place, many = {y: i for i, y in enumerate(self.about)}, len(self.table)
        found = self._found[1]
        decided = [
            (_mask(tuple(place[i] for i in found[k])), v)
            for k, v in self.decided
            if v or len(found[k]) > 1
        ]
        x, z = self.returns
        sums = {s: _mask(tuple(place[i] for i in found[s])) for s in self._some}

        ys = np.arange(1 << len(self.about))

        def odd(mask: int) -> np.ndarray:
            return np.bitwise_count(ys & mask) % 2 == 1

        values = {s: odd(m) for s, m in sums.items()}
        happens = np.zeros(len(ys), dtype=bool)
        for i, returned in enumerate((x, z)):
            happens |= odd(1 << place[many + i]) ^ _value(returned, values)
        for m, v in decided:
            happens &= odd(m) == v

        idle = [((0, UNIT),)] * (self.of.places - len(self.rows))
        return _events.event([*idle, *self.rows], many + 2, self.about, happens, MOST + 1)


def _stim(body: Sequence[Command]) -> list[str]:
    """The lines of a part for Stim."""
    out, rest = list[str](), [*body]
    while rest:
        match rest.pop(0):
            case Prepare(qubit=q):
                h = rest.pop(0) if rest and rest[0] == Gate("H", (q,)) else None
                out.append(f"R{'X' * (h is not None)} {q}")
            case Gate(name=name, qubits=qubits):
                out.append(f"{name} {' '.join(map(str, qubits))}")
            case Measure(word=word):
                assert not word.a
                (q, letter), *more = _word(word)
                out.append(f"MPP {_product(word)}" if more else f"M{letter} {q}")
            case other:
                raise ValueError(f"no line for {other}")
    return out


@dataclass(frozen=True)
class Adaptive(EveryP):
    """The error rate of a program with decisions, for every p.

    Attributes:
        name: The name of the theorem.
        program: The program. It takes a block with one logical qubit, and returns its qubits and two bits.
        noise: The noise. Its only parameter is p.
        p: The largest p.
        beside: Two neighbouring values of p. Up to the first one the rate is at most p, and from the second one at least.
    """

    name: str
    program: Program
    noise: Noise
    p: Fraction = Fraction(1, 100)
    beside: tuple[Fraction, Fraction] | None = None

    # The program

    @cached_property
    def _meaning(self) -> Any:
        (made,) = self.program.cases
        return made

    @cached_property
    def bits(self) -> tuple[Any, ...]:
        """The two bits that come out."""
        found = [
            x for bits in self._meaning.outputs.values() for x in bits if not isinstance(x, int)
        ]
        assert len(found) == 2
        return (*found,)

    @cached_property
    def qubits(self) -> int:
        """Those of the program. The reference has the next number."""
        return len(self._meaning.qubits)

    @cached_property
    def _operators(self) -> list[tuple[Word, Word]]:
        """What the specification says about X̄ and Z̄: before and after the program."""
        found = [(d.before, d.after.word) for (d,) in self.program.proof.derivations]
        assert len(found) == 2
        return found

    @cached_property
    def known(self) -> list[list[tuple[int, str]]]:
        """What has a known value at the beginning: the checks, X̄(q)·X(r), and Z̄(q)·Z(r)."""
        checks = [_word(w) for _, w in self._meaning.given]
        first = [
            [*_word(before), (self.qubits, x)]
            for (before, _), x in zip(self._operators, "XZ", strict=True)
        ]
        return [*checks, *first]

    @cached_property
    def start(self) -> list[str]:
        """They are measured before the program, for Stim."""
        return ["MPP " + "*".join(f"{x}{q}" for q, x in w) for w in self.known]

    @cached_property
    def end(self) -> list[str]:
        """The two operators of the event."""
        return [
            f"MPP {_product(after, (self.qubits, x))}"
            for (_, after), x in zip(self._operators, "XZ", strict=True)
        ]

    @cached_property
    def tree(self) -> Part:
        """The program from one decision to the next."""
        return _parts(commands(self._meaning.rows), (), len(self.known))

    @cached_property
    def ways(self) -> list[Way]:
        """All ways, first those where the first decision says yes."""

        def after(part: Part, parts: tuple[Part, ...], decided: tuple[Any, ...]) -> Iterator[Way]:
            parts = (*parts, part)
            if part.yes and part.no:
                yield from after(part.yes, parts, (*decided, (part.asks, True)))
                yield from after(part.no, parts, (*decided, (part.asks, False)))
            else:
                yield Way(self, parts, decided)

        return [*after(self.tree, (), ())]

    @cached_property
    def places(self) -> int:
        """The errors of all ways are written for so many places."""
        return max(len(way.rows) for way in self.ways)

    # The numbers

    @cached_property
    def numbers(self) -> tuple[int, ...]:
        """How often 0, 1, …, 7 errors end in the event, times 15ᵏ."""
        return tuple(sum(k) for k in zip(*(way.event.numbers for way in self.ways), strict=True))

    @property
    def beyond(self) -> int:
        """At p, more errors on one way are at most so likely, times p⁸."""
        return math.comb(self.places, MOST + 1)

    def lower(self, p: Fraction) -> Fraction:
        """The lower end."""
        some = enumerate(self.numbers)
        return sum(
            (x * (p / UNIT) ** k * (1 - p) ** (self.places - k) for k, x in some), Fraction(0)
        )

    def upper(self, p: Fraction) -> Fraction:
        """The upper end."""
        return self.lower(p) + len(self.ways) * self.beyond * p ** (MOST + 1)

    @property
    def low(self) -> Fraction:
        """At the largest p."""
        return self.lower(self.p)

    @property
    def high(self) -> Fraction:
        """At the largest p."""
        return self.upper(self.p)

    @property
    def published(self) -> Mapping[str, Fraction]:  # type: ignore[override]
        """No single values of p have a theorem of their own."""
        return {}

    @cached_property
    def crossing(self) -> Crossing:
        """The pseudothreshold."""
        assert self.beside
        return Crossing(f"{self.name}Pseudothreshold", self, self.beside[0])

    # The text

    @cached_property
    def _said(self) -> tuple[str, str, str, str]:
        """The first line about the state, the event, the program beside its noise, and what the program promises."""
        block, code = self._takes
        (x, x_), (z, z_) = self._flows
        known = f"{{ {block} : {code}, r : 𝒬, {x}·X(r) = 1, {z}·Z(r) = 1 }}"
        a, b = [
            n for n, v in self._meaning.outputs.items() if not all(isinstance(q, int) for q in v)
        ]
        event = f"{x_}·X(r) ≠ (−1)^{a} ∨ {z_}·Z(r) ≠ (−1)^{b}"
        out, name = ", ".join(self._meaning.outputs), self.program.name
        runs = f"({out} ← {name}({block})) ∥ {self.noise.name}(p)"
        return known, event, runs, f"  {name}({block}) : ({out}) ⊨ {x} ↦ {x_}, {z} ↦ {z_}"

    @cached_property
    def _takes(self) -> tuple[str, str]:
        """``q`` and ``Five``."""
        (block,), (code,) = self._meaning.inputs, self._meaning.codes
        return str(block), str(code)

    @cached_property
    def _flows(self) -> list[tuple[str, str]]:
        """``X̄(q)`` and ``XXXXX(q)``."""
        found = [str(x).split(" ↦ ") for x in self.program.definition.flows]
        return [(a, b) for a, b in found]

    def _terms(self, numbers: Sequence[int]) -> str:
        return " + ".join(
            f"{x}·" * (x != 1)
            + (f"(p/{UNIT}){_raised(k)}·" if k else "")
            + f"(1 − p){_raised(self.places - k)}"
            for k, x in enumerate(numbers)
            if x
        )

    def _curve(self, asks: str, numbers: Sequence[int], ways: int = 1) -> tuple[str, str]:
        rest = f"{ways * self.beyond}·p{_raised(MOST + 1)}"
        return f"L(p) ≤ ℙ[ {asks} ] ≤ L(p) + {rest}", f"L(p) = {self._terms(numbers)}"

    def text(self, name: str, about: str, *ends: str) -> str:
        """The assertion, with this line about p and these lines about the rate."""
        known, _, runs, promise = self._said
        return "\n".join([f"theorem {name} (p : ℝ)", about, known, *ends, runs, promise])

    @property
    def top(self) -> Fraction:
        """The largest p."""
        return self.p

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        both, what = self._curve(self._said[1], self.numbers, len(self.ways))
        return self.text(self.name, f"0 ≤ p ≤ {_decimal(self.p)}", f"{{ {both} }}", f"  {what}")

    @property
    def lines(self) -> list[str]:
        """The derivation: one line for each way, and the sum. The first ``z`` results are known before the run, so its own are r[0], r[1], …"""
        z, out = len(self.known), []
        for way in self.ways:
            asks = [
                f"{' ⊕ '.join(f'r[{i - z}]' for i in some)} = {int(v)}" for some, v in way.decided
            ]
            out.append(",  ".join(self._curve(" ∧ ".join([*asks, "E"]), way.event.numbers)))
        return [*out, ",  ".join(self._curve("E", self.numbers, len(self.ways)))]

    @cached_property
    def read(self) -> Read:
        """The derivation: for each way how likely it is together with the event, and the sum over all ways."""
        *ways, last = self.lines
        steps = [Step(x, "H-way", (), True, WHY["way"]) for x in ways]
        steps.append(Step(last, "H-ways", tuple(range(1, len(ways) + 1)), False, WHY["ways"]))
        return Read(
            tuple(self.spec.splitlines()),
            (f"E ≔ {self._said[1]}", "r[0], r[1], … ≔ the results of the run, one after the other"),
            tuple(steps),
            (len(steps),),
        )

    @property
    def formula(self) -> str:
        """Both ends, for a page."""
        first = self._terms(self.numbers).partition(" + ")[0]
        return f"L(p) ≤ ℙ[E] ≤ L(p) + {len(self.ways) * self.beyond}·p{_raised(MOST + 1)} for all p ≤ {_decimal(self.p)}, where L(p) = {first} + …"

    @property
    def after(self) -> list[str]:
        """What follows about the pseudothreshold."""
        return self.crossing.lines if self.beside else []

    # The file

    @property
    def claims(self) -> list[str]:
        """The assertion for every p, and the two about the pseudothreshold."""
        more = [f"Stated.{x}.Holds" for x in self.crossing.names] if self.beside else []
        return [HOLDS, *more]

    @property
    def proofs(self) -> list[str]:
        """Their names."""
        return [f"Stated.{self.name}"] + [f"Stated.{self.crossing.name}"] * (
            self.beside is not None
        )

    @cached_property
    def _parts(self) -> dict[int, str]:
        """The names of the parts of the program."""
        return {id(part): f"part{i}" for i, part in enumerate(self.tree)}

    @cached_property
    def _asked(self) -> list[Numbers]:
        """All decisions."""
        return [*dict.fromkeys(part.asks for part in self.tree if part.yes)]

    def _plan(self, part: Part) -> str:
        name = self._parts[id(part)]
        if not (part.yes and part.no):
            return f".ends {name}"
        test = f"[.bit [{self._asked.index(part.asks)}]]"
        return f".decide {name} {test} ({self._plan(part.yes)}) ({self._plan(part.no)})"

    def _noisy(self, part: Part) -> str:
        """A part beside its noise."""
        text = _stim(part.commands)
        proof = self.noise(p=Fraction(1, 100)).on(stim.Circuit("\n".join(text))).proof
        inside = []
        for x in proof.of.parts:
            some = ",\n    ".join(proof.writer.line(line) for line in x.lines if not line.note)
            inside.append(f"⟨{x.times}, [\n    {some}]⟩")
        words = [
            c.word
            for c in part.commands
            if isinstance(c, Measure) and (c.word.x | c.word.z).bit_count() > 1
        ]
        operators = [
            "["
            + ", ".join(f"⟨{q}, {_bool(x in 'XY')}, {_bool(x in 'ZY')}⟩" for q, x in _word(w))
            + "]"
            for w in words
        ]
        return f".measures (unroll [{', '.join(inside)}]) [{', '.join(operators)}]"

    def _ends(self, numbers: str, ways: int = 1) -> str:
        some = f'{self.places} {UNIT} (.name "p") {numbers}'
        return f"[(.ge, least {some}), (.le, most {some} {ways * self.beyond} {MOST + 1})]"

    @cached_property
    def lean(self) -> str:
        """The program, its noise, and the theorem."""
        many, last = len(self.ways), len(self.ways) + 1
        numbers = "".join(f"List.forall_mem_cons.2 ⟨line{i + 1} V h, " for i in range(many))
        out = [
            "import LogicalQ.AdaptiveTables",
            "import LogicalQ.NoiseText",
            "import LogicalQ.QuickTable",
            str(self.program.proof.lean),
            "set_option maxRecDepth 1000000",
            "set_option maxHeartbeats 0",
            "set_option Elab.async false",
            "set_option linter.dupNamespace false",
            "namespace LogicalQ.Noise.Checked",
            written(self.noise.definition),
            "end LogicalQ.Noise.Checked",
            "namespace LogicalQ.Stated",
            "open Noise Noise.Signs Noise.Spectrum LerProof",
            "",
            *self._assertion,
            *(line for i, way in enumerate(self.ways) for line in self._way(i, way)),
            "/-! ## The derivation -/",
            *(
                f"def fact{i + 1} : Adaptive.Fact := .way {i} {self._ends(f'way{i}.Ns')}"
                for i in range(many)
            ),
            f"def fact{last} : Adaptive.Fact := .rate assertion.ends",
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(last))}].map (assertion.line plan B₀ {len(self.known)}) = {_strings(self.lines)}",
            "",
            f'theorem small (V : Values) (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 / ({self.p.denominator} : ℕ) := by',
            f"  have p := (RateCalls.in_range (V := V) (x := (0, 0)) (y := {_pair(self.p)}) (show assertion.alone.range = _ from rfl)).1 h.2",
            "  exact ⟨by simpa using p.1, p.2.trans (by norm_num)⟩",
            *(
                f"theorem line{i + 1} (V : Values) (h : assertion.InRange V) : assertion.fact start comparisons returned.at (plan.run B₀) V fact{i + 1} :=\n"
                f"  Adaptive.H_way (way := way{i}.way) (K := way{i}.K) rfl way{i}.table way{i}.same way{i}.counted inside (by decide +kernel) h.1 (small V h).1 (small V h).2"
                for i in range(many)
            ),
            f"theorem line{last} (V : Values) (h : assertion.InRange V) : assertion.fact start comparisons returned.at (plan.run B₀) V fact{last} :=",
            f"  Adaptive.H_ways fine inside (ks := [{', '.join(f'(way{i}.Ns, {self.beyond})' for i in range(many))}])",
            f"    ({numbers}List.forall_mem_nil _{'⟩' * many}) rfl (by decide +kernel) (by decide)",
            "",
            "theorem allowed (V : Values) (h : assertion.InRange V) : assertion.noise.InRange V := by",
            '  have : V.number "p" ≤ 3 / 4 := (small V h).2.trans (by norm_num)',
            "  simp [Model.InRange, Model.numbers, Model.tables, assertion, Noise.Checked.model, Rate.at, (small V h).1, this]",
            f"/-- **{self.name}**, for every p -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds (by decide +kernel) Checked.meets allowed (by simp [assertion]) begins compared returns runs plain line{last}",
            *(self.crossing.rows if self.beside else []),
            f"#print axioms {self.proofs[-1].removeprefix('Stated.')}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(out)

    @cached_property
    def _assertion(self) -> list[str]:
        outputs, z, high = [*self._meaning.outputs], len(self.known), _rate(self.p)
        names, ref = ", ".join(f'"{x}"' for x in outputs), len(outputs)

        def side(k: int, x: str) -> str:
            return f".differ (.mul Checked.line{k}.2 (.on [.{x}] [.all {ref}])) (.sign (.is (.all {k})))"

        known = [
            f".is (.mul Checked.line{k}.1 (.on [.{x}] [.all 1])) .one"
            for k, x in ((1, "X"), (2, "Z"))
        ]
        parts = [
            f"def {self._parts[id(part)]} : Straight := {self._noisy(part)}" for part in self.tree
        ]
        return [
            "/-- How often 0, 1, …, 7 errors end in the event -/",
            f"def Ns : List ℕ := {[*self.numbers]}",
            f"def assertion : Adaptive {self.qubits} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[.num 0 0, .name "p", {high}]]',
            '  apart := ["r"]',
            f"  input := [{', '.join(known)}]",
            f"  event := .or ({side(1, 'X')}) ({side(2, 'Z')})",
            f"  ends := {self._ends('Ns', len(self.ways))}",
            f"  returns := [{names}]",
            f'  calls := "{self.program.name}"',
            f'  takes := ["{self._takes[0]}"]',
            "  body := Checked.program",
            "  spec := Checked.spec",
            "  noise := Noise.Checked.model",
            f"#guard assertion.text = {_strings(self.spec.splitlines())}",
            "",
            "/-! ## The program from one decision to the next, beside its noise -/",
            *parts,
            f"def plan : Plan := {self._plan(self.tree)}",
            "/-- The decisions: XORs of results -/",
            f"def B₀ : List (List ℕ) := {[[*x] for x in self._asked]}",
            f"theorem runs : assertion.body.circuit.counted.Runs {z} (plan.run B₀) := Plan.isOfFast_right (by decide +kernel)",
            "theorem plain : (plan.run B₀).plain = true := by decide +kernel",
            "",
            "def start : Start := (assertion.alone.start []).get (by decide +kernel)",
            "theorem begins : assertion.alone.start [] = some start := (Option.some_get _).symm",
            "def signs : SignSums := start.map fun x => (x.1, ⟨0, x.2⟩)",
            "def comparisons : List Compared := assertion.compared.get (by decide +kernel)",
            "theorem compared : assertion.compared = some comparisons := (Option.some_get _).symm",
            f"def returned : Outs := (assertion.body.circuit.counted.returnsOuts {z} assertion.bits).get (by decide +kernel)",
            "theorem returns : assertion.body.circuit.counted.returnsOuts start.length assertion.bits = some returned := (Option.some_get _).symm",
            f"theorem fine : plan.fine {self.qubits + 1} B₀ {{ recs := start.length }} = true := by decide +kernel",
            f"theorem inside : (comparisons.all fun c => c.operator.all fun a => decide (a.qubit < {self.qubits + 1})) = true := by decide +kernel",
            "",
        ]

    def _way(self, i: int, way: Way) -> list[str]:
        """One way: its circuit, its table of errors, the event on it, and the numbers."""
        found, bits = way.event, len(way.table) + 2
        ys = [*found.about]
        steps = [f"steps{j}" for j in range(1, len(found.parts) + 1)]
        *before, last = (self._parts[id(part)] for part in way.parts)
        runs = reduce(lambda x, part: f"{part}.then ({x})", reversed(before), last)
        known = [f"([.bit [{self._asked.index(s)}]], {_bool(v)})" for s, v in way.decided]
        rows = _lines(["[" + ", ".join(f"({v}, {k})" for v, k in row) + "]" for row in way.rows])
        den, idle = self.p.denominator, self.places - len(way.rows)
        checks = " ".join(["(by decide +kernel)"] * 8)
        return [
            f"namespace way{i}",
            f"def way : Straight := {runs}",
            "/-- XORs of results that are 0 without errors -/",
            f"def B : List (List ℕ) := {[[*x] for x in way.table]}",
            f"def K : List (List Factors.Test × Bool) := [{', '.join(known)}]",
            f"/-- For each place of an error: which bits its errors flip, and their shares of 1/{UNIT} -/",
            f"def rows : Shares := {rows}",
            f"event_of here assertion comparisons returned B₀ B K {ys}",
            f"def Ns : List ℕ := {[*found.numbers]}",
            *(
                f"def {s} : List Spectrum.Step := [{', '.join(map(_spectrum.step_text, part))}]"
                for s, part in zip(steps, found.parts, strict=True)
            ),
            f"any_event_tables numbers {found.width} {found.modulus} {found.digit} {len(ys)} here.g {' '.join(steps)}",
            f"abbrev tests : List Factors.Test := asked (Spectrum.others {bits} {ys}) (({ys} : List ℕ).map ([·])) here.g",
            f"theorem counted : Coefficients (Adaptive.idle {UNIT} {idle} rows) {bits} {UNIT} {MOST} tests Ns :=",
            f"  .of_steps (b := {found.digit}) (n := {self.places}) (ys := {ys}) (g := here.g) (steps := {' ++ '.join(steps)}) (ms := {[*found.deals]}) {checks} numbers.start numbers (by decide +kernel)",
            "theorem same : assertion.isWay comparisons returned B₀ B K here.k here.w tests = true := by decide +kernel",
            f"theorem table : way.Fits ⟨assertion.noise, List.range {self.qubits}, {self.qubits} + assertion.apart.length, start⟩ assertion.data signs 0 [] (comparisons.map (·.operator)) (Adaptive.along B comparisons)",
            f'    [("p", 1, 1, 1)] {UNIT} {UNIT} 1 {den} ({UNIT} * {den}) (asCircuit ({UNIT} * {den}) (Adaptive.along B comparisons).bits.length (Adaptive.along B comparisons).parts.length rows) :=',
            f"  ⟨by decide +kernel, by decide +kernel, Asked.quickAs_right (by decide +kernel), by decide +kernel, show ∀ op ∈ allOps way.does, op.isFault = false ∧ op.physical {self.qubits + 1} from by decide +kernel⟩",
            f"end way{i}",
            "",
        ]


@dataclass(frozen=True)
class Crossing(AtP):
    """The pseudothreshold: the p for which the rate is p. It is between two neighbouring values of p."""

    of: Adaptive

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """The two values of p."""
        assert self.of.beside
        return self.of.beside

    @property
    def names(self) -> tuple[str, str]:
        """The names of the two statements."""
        return "below", "above"

    @property
    def claims(self) -> list[str]:
        """The two statements."""
        return [f"Stated.{x}.Holds" for x in self.names]

    @property
    def what(self) -> str:
        """What the two values are about."""
        return "the pseudothreshold"

    @property
    def how(self) -> str:
        """In words."""
        return f"up to the lower p the rate is at most p, and from the upper one to p = {_decimal(self.of.p)} at least"

    @property
    def _both(self) -> list[tuple[str, str, str]]:
        low, high = map(_decimal, self.ends)
        event = self.of._said[1]
        return [
            (f"{self.name}Below", f"0 ≤ p ≤ {low}", f"{{ ℙ[ {event} ] ≤ p }}"),
            (f"{self.name}Above", f"{high} ≤ p ≤ {_decimal(self.of.p)}", f"{{ ℙ[ {event} ] ≥ p }}"),
        ]

    @property
    def lines(self) -> list[str]:
        """Both statements, each in one line."""
        return [f"{about}: ℙ[E] {ends[-6:-2].strip()}" for _, about, ends in self._both]

    @property
    def spec(self) -> str:
        """Both statements as people read them."""
        return "\n\n".join(self.of.text(*some) for some in self._both)

    @cached_property
    def numbers(self) -> tuple[tuple[int, int], tuple[int, int], list[int]]:
        """A number between p and the lower end at the second p, one between the upper end and p at the first p, and cuts: between two of them, the smallest value of each factor of
        the lower end is enough for all larger p.
        """
        of, (below, above) = self.of, self.ends
        low, high = of.lower(above), of.upper(below)
        assert high <= below and low >= above
        after = next(
            k
            for k in range(400)
            if math.floor(low * 10**k) >= above * 10**k and math.ceil(high * 10**k) <= below * 10**k
        )
        end = int(of.p * CUTS)
        cuts = [min(CUTS // (of.places - 1), (math.ceil(above * CUTS) + end) // 2)]

        def enough(a: int, b: int) -> bool:
            p, q = Fraction(a, CUTS), Fraction(b, CUTS)
            some = enumerate(of.numbers)
            return sum(x * (p / UNIT) ** k * (1 - q) ** (of.places - k) for k, x in some) >= q

        while cuts[-1] < end:
            cuts.append(next(b for b in range(end, cuts[-1], -1) if enough(cuts[-1], b)))
        return (math.floor(low * 10**after), after), (math.ceil(high * 10**after), after), cuts

    @property
    def rows(self) -> list[str]:
        """The theorem for Lean."""
        below, above = map(_pair, self.ends)
        low, high, cuts = self.numbers
        names = self.names
        sides = [
            (names[0], f"{(0, 0)} {below} .le (1, 1)", self._both[0]),
            (names[1], f"{above} {_pair(self.of.p)} .ge (1, 1)", self._both[1]),
        ]
        out = ["", "/-! ## The pseudothreshold -/"]
        for name, text, (title, about, ends) in sides:
            out += [
                f'def {name} : Adaptive {self.of.qubits} := assertion.over "{title}" {text}',
                f"#guard {name}.text = {_strings(self.of.text(title, about, ends).splitlines())}",
            ]
        return [
            *out,
            f"/-- **{self.name}**: up to the first p the rate is at most p, and from the second one at least. -/",
            f"theorem {self.name} : {names[0]}.Holds ∧ {names[1]}.Holds :=",
            f"  {self.of.name}.crossing rfl rfl rfl (by decide) {low} {high} {CUTS} {cuts} (by decide +kernel) _ _",
        ]


def _decimal(x: Fraction) -> str:
    return _printed(_pair(x))


def _rate(x: Fraction) -> str:
    return ".num {} {}".format(*_pair(x))


def _bool(x: bool) -> str:
    return "true" if x else "false"


WHY = {
    "way": "the kernel carries each error through this way, and sums over all sets of places",
    "ways": "each run takes exactly one way",
}
