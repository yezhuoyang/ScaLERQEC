"""A derivation for a theorem: which lines it has, with which rule each one comes from those before it, and the same for Lean.

Python only searches here. The text for Lean has the assertion as a tree, which Lean prints again, and each line is a theorem in it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from itertools import chain, count, islice, product
from math import comb
from typing import Any

from ..corrects import Corrects
from ..decoder_language import WrittenProgram
from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Quantified,
    Unary,
)
from ..language.shown import listed
from ..logicalq._algebra import Word
from ..logicalq._meaning import Block, Qubits, Value
from ..logicalq._noise_lean import Writer, row
from ..logicalq._noise_lean import text as quoted
from ..logicalq._statement import _registers, _Tree, written
from .alike import Alike
from .assertion import COMPARED, Loop, Run, Runs, comparisons, used
from .each import Members, all_folded, instance, numbers, plain
from .ends import Places, Polynomial, ended, nonnegative, plus, polynomial, power, times
from .rates import Experiment, letters, parts_of, short
from .runs import NoRule, OtherEnd
from .syntax import filled

ONE = Number(1)
TWIN = "T'"
SIGNS = {"=": "eq", "≤": "le", "≥": "ge"}
MANY = 4096
"""So many cases are too many for the search for twins in Lean."""


@dataclass(frozen=True)
class Line:
    """A line of a derivation.

    Attributes:
        fact: What it says, in Lean.
        text: What it says, for people. Lean prints the same.
        proof: Its proof in Lean.
    """

    fact: str
    text: str
    proof: str


# Polynomials as they are written


def _times(*parts: Expression) -> Expression:
    parts = tuple(p for p in parts if p != ONE)
    return Binary("·", parts) if len(parts) > 1 else parts[0] if parts else ONE


def _power(of: Expression, k: int) -> Expression:
    return ONE if not k else of if k == 1 else Binary("^", (of, Number(k)))


def _chance(e: Experiment) -> Expression:
    """The probability of an error at one place."""
    many, parts, p = e.errors.errors, e.errors.parts, Name(e.parameter)
    if many == parts:
        return p
    over = Fraction(many, parts)
    top = _times(Number(over.numerator), p)
    return top if over.denominator == 1 else Binary("/", (top, Number(over.denominator)))


def exactly(e: Experiment, k: int) -> Expression:
    """The probability of errors at `k` places: ``10·p²·(1 − p)³``."""
    n, one = e.errors.count, _chance(e)
    none = Binary("−", (ONE, one))
    return _times(Number(comb(n, k)), _power(one, k), _power(none, n - k))


def more(e: Experiment, k: int) -> Expression:
    """The probability of errors at more than `k` places."""
    parts = tuple(exactly(e, i) for i in range(k + 1, e.errors.count + 1))
    return Binary("+", parts) if len(parts) > 1 else parts[0]


def _number(x: Fraction) -> str:
    return str(x) if x.denominator == 1 else f"{x.numerator} / {x.denominator}"


def bernstein(a: Polynomial, most: Fraction) -> str | None:
    """A sum of terms that are not negative for ``0 ≤ p ≤ most``, and which is equal to the polynomial."""
    found = nonnegative(a, most)
    if found is None:
        return None
    n = len(found) - 1
    terms = [
        " * ".join(
            [
                f"({_number(b)})",
                *[f"p ^ {i}"] * bool(i),
                *[f"({_number(most)} - p) ^ {n - i}"] * bool(n - i),
            ]
        )
        for i, b in enumerate(found)
        if b
    ]
    return " + ".join(terms) or "0"


def values(*of: Expression) -> str:
    """The step in Lean that writes the values of these numbers. `values` knows whole numbers, and leaves a decimal such as 3·10⁻⁸ as it is."""
    small = any(re.search(r"\d\.\d", str(x)) for x in of)
    return "values" + "; simp only [Rate.at, Nat.cast_ofNat, Nat.cast_one]" * small


def below(e: Experiment, most: Fraction, a: Polynomial, unfold: str) -> str | None:
    """A proof in Lean that a polynomial is not negative: ``unfold`` makes the statement one about real numbers."""
    terms = bernstein(a, most)
    if terms is None:
        return None
    p = f"V.number {quoted(e.parameter)}"
    return (
        f"by\n      {unfold}\n      generalize {p} = p at h0 h1 ⊢\n"
        f"      have h2 : 0 ≤ {_number(most)} - p := by linarith\n      rw [← sub_nonneg]\n"
        f"      calc (0 : ℝ) ≤ {terms} := by positivity\n        _ = _ := by ring"
    )


# The programs, one after the other


def _many(loop: Loop) -> int:
    """How many times a loop runs.

    Raises:
        NoRule: If it is no loop over one number from 0 on, with programs in it.
    """
    over, last = loop.over[0], loop.over[0].last
    if (
        len(loop.over) > 1
        or over.where
        or over.first != Number(0)
        or not isinstance(last, Number)
        or not all(isinstance(run, Run) for run in loop.body)
    ):
        raise NoRule(
            "the derivation is for a loop such as for t ∈ {0..5} { … }, without another one in it"
        )
    return int(last.value) + 1


def _printed(run: Runs, how: Callable[[Run], str]) -> str:
    """A program or a loop in one line, as Lean prints it."""
    if isinstance(run, Run):
        return how(run)
    return f"for {run.over[0]} {{ {' ; '.join(_printed(x, how) for x in run.body)} }}"


def calls(e: Experiment) -> str:
    """The programs without their noise: ``for t ∈ {0..5} { q, a[t] ← Wait(q) } ; q, d ← Checks(q, a)``."""
    return " ; ".join(_printed(run, lambda x: x.call) for run in e.tree.runs)


# The search


@dataclass(frozen=True)
class Groups:
    """For each case with errors at `more` places there is one with errors at `few` places, the same syndrome and another effect; and
    at most `most` such cases have the same syndrome.
    """

    few: int
    more: int
    most: int


class Derivation:
    """A derivation of the theorem.

    Raises:
        NoRule: If there is none with the rules that are there.

    Attributes:
        lines: Its lines. The last one is the assertion, for this decoder.
        most: For which numbers it is: from 0 to this one.
        imports, facts, about: For Lean: the files with the rules, the type of the lines, and what they are about.
        checked: For Lean: why the circuit, the errors and the event are those of the derivation.
        every: Whether a lower end has to be one for every decoder that reads the same bits.
    """

    imports: tuple[str, ...] = ("import LogicalQ.Steps",)
    facts, about = "Fact", "assertion found"
    flow, of_flow, checked = ".flow", "H_flow", "by decide +kernel"
    own: tuple[str, ...] = ()
    """The promises of the decoder that it uses, besides the one about ``c = L(T)``."""
    also: tuple[str, ...] = ()
    """What it uses of the proof of the decoder that is no promise in the text of the decoder."""
    whole = "{}"
    """How a line about ``ℙ[E]`` is written as one of these `facts`."""

    def __init__(self, of: Experiment, decoder: WrittenProgram, every: bool = False) -> None:
        self.of, self.decoder, self.every = of, decoder, every
        self.most = self._range()
        self.lines: list[Line] = []
        self.rates: list[Expression] = []
        self.name = decoder.name
        self._search()

    @property
    def every_one(self) -> str:
        """The decoders that a lower end is about: they know the same bits as this one, and nothing else that was measured."""
        return f"for every decoder that reads {self.of.reads[0]}"

    @property
    def errors(self) -> Places:
        """What each error flips. The rules here are for noise that is the same at every place."""
        return self.of.errors

    @property
    def source(self) -> Derivation:
        """The same with the noise of the theorem, if the lines are about a parameter ``u`` of their own."""
        return _Source(self) if isinstance(self.of, Alike) else self

    def _range(self) -> Fraction:
        """The largest number in the range."""
        e, found = self.of, None
        for part in e.tree.range:
            assert isinstance(part, Binary)
            parts = [polynomial(x, e.parameter) for x in part.parts]
            where = [i for i, x in enumerate(part.parts) if x == Name(e.parameter)]
            if len(parts) == 3 and where == [1] and not any(parts[0]) and len(parts[2]) == 1:
                found = parts[2][0]
            else:
                raise NoRule(f"{part} is no range such as 0 ≤ {e.parameter} ≤ 1/2")
        if found is None or len(e.tree.range) > 1 or found <= 0:
            raise NoRule(
                f"it has to say for which {e.parameter} it is, such as 0 ≤ {e.parameter} ≤ 1/2"
            )
        if found * max(self.errors.shares, default=self.errors.errors) > self.errors.parts:
            raise NoRule(
                f"for {e.parameter} = {found} the probabilities of the errors at one place are more than 1 together"
            )
        # the noise has the parameter of the theorem
        name, last = e.parameter, found
        if isinstance(e, Alike):
            name = e.source.parameter
            last = found / polynomial(e.means, name)[1]
        for end in (Fraction(0), last):
            if outside := e.noise(**{name: end}).outside:
                raise NoRule(f"{e.noise.name} does not allow this range: {outside}")
        return found

    def poly(self, of: Expression) -> Polynomial:
        """An expression as a polynomial in the parameter."""
        return polynomial(of, self.of.parameter)

    def rate(self, of: Expression) -> str:
        """The name of a number in the text for Lean."""
        if of not in self.rates:
            self.rates.append(of)
        return f"rate{self.rates.index(of) + 1}"

    def add(self, fact: str, text: str, proof: str) -> int:
        """One more line, or the number of the same one."""
        for i, line in enumerate(self.lines, 1):
            if line.fact == fact:
                return i
        self.lines.append(Line(fact, text, proof))
        return len(self.lines)

    def _search(self) -> None:
        e = self.of
        if e.unlike:
            raise NoRule(e.unlike)
        if not e.never:
            raise NoRule(
                "the event also happens if the answer is just what the errors flip, and there is no rule for that"
            )
        if len({run.on for run in e.tree.every if run.noise}) > 1:
            raise NoRule("the noise is on other qubits in one program than in another one")
        given = f"{{ {e.tree.input} }} {calls(e)} with errors T"
        ends = [f"{e.tree.decoder.arguments[0]} = ∂T", *self._equations()]
        rule = "H_flow_flips" if isinstance(e, Alike) else self.of_flow
        self.add(self.flow, f"{given} {{ {', '.join(ends)} }}", f"{rule} checked")
        wanted = dict(e.tree.ends)
        if (value := wanted.get("=")) is not None and (line := self._decided(value)):
            self.high, self.low = line, None
            return
        high = wanted.get("≤", wanted.get("="))
        low = wanted.get("≥", wanted.get("="))
        self.high = self._above(high, "=" in wanted) if high is not None else None
        if self._never and "=" in wanted:  # ℙ[E] = 0 is one line
            self.low = None
            return
        self.low = self._under(low, "=" in wanted) if low is not None else None
        if value is not None and self.high and self.low:
            a, b = (self.rates[i] for i in self._both)
            proof = "H_both " + " ".join(
                "rfl"
                if x == value
                else f"(by unfold {self.rate(x)} {self.rate(value)}; {values(x, value)}; ring)"
                for x in (a, b)
            )
            self.high = self.add(
                self.whole.format(f"(.bound false .eq {self.rate(value)})"),
                f"ℙ[E] = {ended(value)}",
                f"{proof} {self.used(self.high)} {self.used(self.low)}",
            )
            self.low = None

    high: int | None = None
    low: int | None = None
    """The lines that give the assertion. If it has ``=``, there is only `high`."""
    _both: tuple[int, int] = (0, 0)
    _never = False
    """Whether the event never happens."""
    named: Sequence[int] = ()
    """The edges of g that the lines name, as in ``T[2] = 0``."""

    @property
    def before(self) -> list[str]:
        """What stands before the lines in the text for Lean."""
        return []

    @property
    def after(self) -> list[str]:
        """What stands after the theorem, such as others from the same lines."""
        return []

    @property
    def data(self) -> list[str]:
        """What stands before `found` in the text for Lean."""
        return []

    @property
    def computed(self) -> list[str]:
        """What stands between `found` and `checked` in the text for Lean."""
        return []

    @property
    def places(self) -> str:
        """For Lean: what the errors at each place flip."""
        return row([_numbers(x) for x in self.errors.flips])

    @property
    def shares(self) -> str:
        """For Lean: the parts of the probability at each place, if they are not the same."""
        return _numbers(self.errors.shares)

    @property
    def measures(self) -> list[str]:
        """For Lean: what each line of the circuit measures. That is nothing for ``at round``, and noise does not count."""
        measured = iter([f".measure false {_product(w)}" for w in self.of.measured])
        # disjoint operators can stand in one line of the circuit
        return [
            row([*islice(measured, len(line.groups))]) if line.name == "MPP" else "[]"
            for part in self.of.noisy.lines
            for line in part.lines
            if line.name in ("MPP", "at round")
        ]

    @property
    def given(self) -> str:
        """For Lean: `measures`, as a list."""
        return f"[{(',' + chr(10) + '    ').join(self.measures)}]"

    shown = "found.text assertion"
    meanings: tuple[str, ...] = ()
    """Lines above the derivation, after those of `about`, and what Lean prints for all of them."""

    def _equations(self) -> Iterator[str]:
        """What the operators and bits in the event are, if the errors T happen: L(T) stands for the answer."""

        def parts(of: Expression) -> Iterator[Expression]:
            if isinstance(of, Unary):
                yield from parts(of.of)
            elif isinstance(of, Quantified):
                yield from (Quantified("∀", of.over, x) for x in parts(of.of))
            elif isinstance(of, Binary) and of.sign not in COMPARED:
                yield from chain(*map(parts, of.parts))
            else:
                assert isinstance(of, Binary)
                yield Binary("=", of.parts)

        for part in parts(self.event):
            yield str(filled(part, {self.of.tree.answer: Name("L(T)")}))

    @property
    def event(self) -> Expression:
        """The event without short names, as Lean prints it."""
        return self.of.says

    def apart(self, twin: str) -> str:
        """What T and its twin differ in."""
        return f"L({twin}) ≠ L(T)" if self._full else f"for each c, E with T or with {twin}"

    @property
    def _full(self) -> bool:
        """Whether the event is that one of the comparisons is another one than the answer says."""
        e, every = self.of, range(1 << len(self.of.parts))
        return all(e.happens(a, c) == (a != c) for a in every for c in every)

    def _back(self, mark: tuple[int, int]) -> None:
        """Forgets the lines and the numbers after this many of them."""
        del self.lines[mark[0] :], self.rates[mark[1] :]

    @property
    def _mark(self) -> tuple[int, int]:
        """How many lines and numbers there are."""
        return len(self.lines), len(self.rates)

    def _over(
        self, every: bool, sign: str, line: int, many: str, found: Expression, proof: str
    ) -> int:
        """``ℙ[E] ≤ ℙ[ |T| > 1 ] = …``, where `line` says the last part."""
        which = (
            self.lines[line - 1].fact.removeprefix("(.sum ").removesuffix(f" {self.rate(found)})")
        )
        front = f"{self.every_one}: " if every else ""
        return self.add(
            f"(.over {str(every).lower()} .{SIGNS[sign]} {which} {self.rate(found)})",
            f"{front}ℙ[E] {sign} ℙ[ |T| {many} ] = {found}",
            proof,
        )

    def used(self, line: int) -> str:
        """How a rule uses a line about ``ℙ[E]``."""
        return f"line{line}.1" if self.lines[line - 1].fact.startswith("(.over") else f"line{line}"

    def _sum(self, many: str, k: int) -> int:
        """``ℙ[ |T| > k ] = …`` or ``ℙ[ |T| = k ] = …``"""
        of = (more if many == ">" else exactly)(self.of, k)
        name = self.rate(of)
        fact, rule = ("more", "H_more") if many == ">" else ("just", "H_just")
        proof = f"{rule} (by decide) (by\n      simp only [found, List.length_cons, List.length_nil]\n      unfold {name}\n      values\n      "
        proof += "norm_num [Finset.sum_Icc_succ_top, Nat.choose]\n      try ring)"
        return self.add(f"(.sum (.{fact} {k}) {name})", f"ℙ[ |T| {many} {k} ] = {of}", proof)

    def _promise(self) -> tuple[int, int | None, str]:
        """The line with what the decoder promises, for how many errors, and why the errors that happen are edges of its graph, or "" if
        the line is about the errors that happen.

        Raises:
            NoRule: If it promises nothing about ``c = L(T)`` that a rule can use.
        """
        e, name = self.of, self.name
        if self._among_which is not None:
            return self._promised(self._among_which)
        most = self.decoder.proof.most
        if most is None:
            promise, graph = self.decoder.written.certain, self.decoder.graph
            if no := promise and Corrects(promise, self.decoder.written.graph_name).false(graph):
                raise NoRule(
                    f"{name} promises nothing for the graph of these errors, because '{no}' is not true"
                )
            raise NoRule(
                f"nothing is proved about the errors for which {name} answers what they flip: its specification needs {{ s = ∂T }} ↦ {{ c = L(T) }}"
            )
        promise = self.decoder.written.certain
        if re.search(r"weight|distance", str(promise and promise.number)):
            raise NoRule(
                f"what {name} promises depends on the weights of its graph, and only |T| has a rule"
            )
        t = min(most, e.errors.count - 1)
        edges = len(self.decoder.graph.edges)
        enough = f"(fun x h => by have : {name}.board.graph.length = {edges} := (by decide); simp only [found] at h; unfold {name}.Errors; omega)"
        promised = self.add(
            f"(.answers {t})",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ c = L(T) }}",
            f"H_decoder (f := found) {name}.program_corrects {enough} (by decide) (by decide +kernel)",
        )
        return promised, t, ""

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        given, t, noise = self._promise()
        if t is None or t >= self.of.errors.count:
            self._never, zero = True, Number(0)
            proof = f"H_promise_always (by decide) (by decide) (by intro k hk; cases hk <;> decide) line1 line{given} {noise}"
            got = self.add(
                f"(.bound false .{'eq' if both else 'le'} {self.rate(zero)})",
                f"ℙ[E] {'=' if both else '≤'} 0",
                f"{proof} (by unfold {self.rate(zero)}; values)",
            )
            return self._weaker(zero, wanted, got, both, 1)
        line, found = self._sum(">", t), more(self.of, t)
        on = (
            f"_on (by decide) line1 line{given} {noise}"
            if noise
            else f" (by decide) line1 line{given}"
        )
        got = self._over(False, "≤", line, f"> {t}", found, f"H_promise{on} line{line}")
        return self._weaker(found, wanted, got, both, 1)

    def _decided(self, value: Expression) -> int | None:
        """``ℙ[E] = ℙ[ |T| > t ] = …``, if the promise of the decoder says for all errors whether E happens."""
        if self.facts != "Fact":  # the other rules have lines of their own
            return None
        given, t, noise = self._promise()
        if t is None or t >= self.of.errors.count:
            return None
        mark = self._mark
        for many, k, proof in self._happens(given, t, noise):
            if (many, k) != (">", t):
                self._back(mark)
                continue
            proof += f" |>.decided{'_on' * bool(noise)} (by decide) line{given} {noise}"
            text = f"∀ T: {{ s = ∂T }} {self.name} {{ E ⇔ |T| > {t} }}"
            decided = self.add(f"(.decided (.more {t}))", text, proof.rstrip())
            line, found = self._sum(">", t), more(self.of, t)
            if any(plus(self.poly(value), self.poly(found), -1)):
                raise NoRule(f"the rules give ℙ[E] = {found}, and this is not {value}")
            proof = f"H_promise_decided line{decided} line{line}"
            return self._as(value, found, self._over(False, "=", line, f"> {t}", found, proof))
        return None

    def _as(self, wanted: Expression, found: Expression, line: int) -> int:
        """The line ``ℙ[E] ≥ ℙ[ |T| > 1 ] = …`` with its number written as in the theorem, if it is the same one."""
        last = self.lines[line - 1]
        if found != wanted:
            a, b = self.rate(found), self.rate(wanted)
            self.lines[line - 1] = Line(
                f"{last.fact.removesuffix(f' {a})')} {b})",
                f"{last.text.removesuffix(f'{found}')}{wanted}",
                f"{last.proof} |>.same (by unfold {a} {b}; {values(found, wanted)}; ring)",
            )
        return line

    def _happens(self, given: int, t: int, noise: str) -> Iterator[tuple[str, int, str]]:
        """For which numbers of errors the answer that the decoder promises makes E happen, such as ``|T| > 1``, each with its proof."""
        promise = f"line1 line{given}"
        if noise:
            if others := self._others(t):
                yield ">", t, f"H_weaken_others {promise} line{others}"
            return
        if all_ := self._opposite():
            k = self.of.errors.count - t - 1
            yield (
                ">",
                k,
                f"H_weaken_opposite (s := {k}) (by decide) (by decide) {promise} line{all_}",
            )
        for many, k in self._lighter(t):
            with_few = self.add(
                f"(.lighter (.{'more' if many == '>' else 'just'} {k}) {t})",
                f"∀ T, |T| {many} {k}: ∃ {TWIN}, |{TWIN}| ≤ {t}, ∂{TWIN} = ∂T, {self._answered}",
                "H_lighter (by decide) (by decide +kernel)",
            )
            yield many, k, f"H_weaken_lighter {promise} line{with_few}"

    @property
    def _answered(self) -> str:
        """What T has if the decoder answers L(T')."""
        return f"L({TWIN}) ≠ L(T)" if self._full else f"E for T with c = L({TWIN})"

    def _lighter(self, t: int) -> Iterator[tuple[str, int]]:
        """For all T with so many errors there is one with at most `t`, the same ∂T, and E happens for T with its L."""
        e = self.of
        if (e.errors.errors + 1) ** e.errors.count > MANY:
            return
        many = e.errors.detectors
        few, other = dict[int, set[int]](), set[int]()
        cases = [(sum(map(bool, choice)), v % (1 << many), v >> many) for choice, v in e.cases()]
        for k, s, a in cases:
            if k <= t:
                few.setdefault(s, set()).add(a)
        for k, s, a in cases:
            if not any(e.happens(a, c) for c in few.get(s, ())):
                other.add(k)
        if not any(k in other for k in range(t + 1, e.errors.count + 1)):
            yield ">", t
        else:
            yield from (("=", k) for k in range(t + 1, e.errors.count + 1) if k not in other)

    @cached_property
    def _among_which(self) -> Corrects | None:
        """For which sets of edges of its graph the decoder promises something, if the noise is on some of the qubits, or if the
        promise names an edge. The errors that happen have to be some of these sets.
        """
        promise, claims = self.decoder.written.certain, self.decoder.proof.claims
        if promise is None or "program_corrects" not in claims:
            return None
        which = Corrects(promise, self.decoder.written.graph_name)
        return which if (self.of.tree.on or which.fixed) and not which.times else None

    def _promised(self, which: Corrects) -> tuple[int, int | None, str]:
        """The line with the promise, the largest number of errors in its sets, and a proof that the errors are among these."""
        e, name, graph, places = self.of, self.name, self.decoder.graph, self.of.errors
        t, self.named = which.limit(graph), [*which.fixed]
        for i, value in which.fixed.items():
            can = e.edge(self._flipped(i))
            if value or any(self._flipped(i) in row for row in places.flips):
                raise NoRule(
                    f"{name} promises something only if T[{i}] = {value}, and {' or '.join(can)} {'can happen' if not value else 'does not always happen'}"
                )
        says = [f"|T| ≤ {t}"] * (t is not None) + [f"T[{i}] = 0" for i in self.named]
        zeros = _numbers(self.named)
        known = [f"z{i}" for i in self.named]
        enough = "".join(f"have {z} := z {z[1:]} (by decide); " for z in known)
        if t is not None:
            enough += f"have h := h _ rfl; have : {name}.board.graph.length = {len(graph.edges)} := (by decide); simp only [found] at h; "
        enough += f"unfold {name}.Errors; "
        if known:
            enough += f"simp only [{', '.join(known)}, Bool.toNat_false, true_and, and_true]"
        enough += " <;> " * bool(known and t is not None) + "omega" * (t is not None)
        given = self.add(
            f"(.given {'none' if t is None else f'(some {t})'} {zeros})",
            f"∀ T ⊆ g{', ' * bool(says)}{' ∧ '.join(says)}: {{ s = ∂T }} {name} {{ c = L(T) }}",
            f"H_given (f := found) {name}.program_corrects (fun x h z => by {enough})",
        )
        noise = "H_places (by decide) (by decide +kernel)"
        if self.named:
            text = " ∧ ".join(f"T[{i}] = 0" for i in self.named)
            noise = f"line{self.add(f'(.absent {zeros})', f'∀ T: {text}', noise)}"
        else:
            noise = f"({noise})"
        return given, t, noise

    def _every(self, line: int) -> bool:
        """Whether the line with a lower end is about every decoder."""
        return " false " not in self.lines[line - 1].fact

    def _flipped(self, edge: int) -> int:
        """What an edge of g flips: bits that the decoder gets, and then comparisons of the event."""
        ends, flips, _ = self.decoder.graph.edges[edge]
        return sum(1 << d for d in ends) | flips << self.of.errors.detectors

    def _weaker(
        self, found: Expression, wanted: Expression, line: int, both: bool, sign: int
    ) -> int:
        """The end that the text asks for, from the one that was found. `sign` is 1 for an upper end, and -1 for a lower one."""
        gap = plus(self.poly(wanted), self.poly(found), -1)
        gap = tuple(sign * x for x in gap)
        how = "≤" if sign == 1 else "≥"
        if both:
            self._both = (
                (self.rates.index(found), self._both[1])
                if sign == 1
                else (self._both[0], self.rates.index(found))
            )
            if any(gap):
                raise NoRule(f"the rules give ℙ[E] {how} {found}, and this is not {wanted}")
            return line
        over = self.lines[line - 1].fact.startswith("(.over")
        if found == wanted or (over and not any(gap)):
            return self._as(wanted, found, line)
        a, b = (found, wanted) if sign == 1 else (wanted, found)
        unfold = f"unfold {self.rate(a)} {self.rate(b)}; {values(a, b)}"
        proof = below(self.of, self.most, gap, unfold)
        if proof is None:
            raise OtherEnd(
                f"the rules give ℙ[E] {how} {found}, and this does not prove {how} {wanted}"
            )
        every = sign == -1 and self._every(line)
        own = "" if every else "_own"
        rule = "H_above" if sign == 1 else f"H_below{own} (e := assertion) (f := found)"
        return self.add(
            self.whole.format(f"(.bound {str(every).lower()} .{SIGNS[how]} {self.rate(wanted)})"),
            f"{f'{self.every_one}: ' * every}ℙ[E] {how} {ended(wanted)}",
            f"{rule} ({proof}) {self.used(line)}",
        )

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for every decoder, or with the promise of this one."""
        e = self.of
        why = NoRule(
            f"H-twins found no lower end for {e.parameter} ≤ {self.most}: it needs errors with the same ∂T and another L(T), of which those with "
            "fewer places are more likely"
        )
        for search in (*[self._own] * (not self.every), self._halves, self._groups):
            mark = self._mark
            try:
                for line, of in search():
                    try:
                        return self._weaker(of, wanted, line, both, -1)
                    except NoRule as error:
                        why = error
            except NoRule as error:
                why = error
            self._back(mark)
        raise why

    def _own(self) -> Iterator[tuple[int, Expression]]:
        """What the decoder promises says for some errors that E happens."""
        given, t, noise = self._promise()
        if t is None:
            return
        mark = self._mark
        for many, k, proof in self._happens(given, t, noise):
            which = f"(.{'more' if many == '>' else 'just'} {k})"
            text = f"∀ T, |T| {many} {k}: {{ s = ∂T }} {self.name} {{ E }}"
            happens = self.add(f"(.happens {which})", text, proof)
            line, found = self._sum(many, k), (more if many == ">" else exactly)(self.of, k)
            why = f"H_promise_happens line{happens} line{line}"
            yield self._over(False, "≥", line, f"{many} {k}", found, why), found
            self._back(mark)

    def _opposite(self) -> int | None:
        """The line that says that errors at all places together are a logical operator, if this is so."""
        e = self.of
        of, many = e.errors.logical, 1 << len(e.parts)
        if not of or not all(e.one(a, a ^ of) for a in range(many)):
            return None
        return self.add(
            f"(.opposite {of})",
            f"A ≔ {e.together}; for every T: ∂(T·A) = ∂T, {self.apart('T·A')}, |T·A| = {e.errors.count} − |T|",
            f"H_opposite (l := {[x for (x,) in e.errors.flips]}) rfl (by decide) (by decide)",
        )

    def _halves(self) -> Iterator[tuple[int, Expression]]:
        """Of T and T·A, one has at most half of the errors, and it is more likely."""
        e, n = self.of, self.of.errors.count
        if self.most / e.errors.parts > Fraction(1, 2) or not (same := self._opposite()):
            return
        t = n // 2
        line, found = self._sum(">", t), more(e, t)
        p = f"V.number {quoted(e.parameter)}"
        small = f"(by simpa [found] using h0) (by simp only [found]; norm_num; linarith [h0, h1, (rfl : {p} = {p})])"
        proof = f"H_twins {small} rfl line1 line{same} line{line}"
        yield self._over(True, "≥", line, f"> {t}", found, proof), found

    def _pairs(self) -> Groups | None:
        """The lightest cases that no decoder can tell from lighter ones."""
        e = self.of
        n, many = e.errors.count, e.errors.detectors
        if (e.errors.errors + 1) ** n > MANY:
            return None
        by: dict[int, dict[int, set[int]]] = {}
        number: dict[tuple[int, int], int] = {}
        for choice, v in e.cases():
            k, s, a = sum(map(bool, choice)), v % (1 << many), v >> many
            by.setdefault(s, {}).setdefault(k, set()).add(a)
            number[s, k] = number.get((s, k), 0) + 1
        for high, few in ((h, f) for h in range(1, n + 1) for f in range(h)):
            with_more = [s for s, sizes in by.items() if high in sizes]
            good = all(
                any(e.one(a, b) for b in by[s].get(few, ())) for s in with_more for a in by[s][high]
            )
            if with_more and good:
                return Groups(few, high, max(number[s, high] for s in with_more))
        return None

    def _groups(self) -> Iterator[tuple[int, Expression]]:
        """Groups of cases with the same syndrome."""
        e, of = self.of, self._pairs()
        if of is None:
            return
        n, one = e.errors.count, (Fraction(0), Fraction(1, e.errors.parts))
        none = plus((Fraction(1),), times((Fraction(e.errors.errors),), one), -1)

        def case(k: int) -> Polynomial:
            return times(power(one, k), power(none, n - k))

        gap = plus(case(of.few), times((Fraction(of.most),), case(of.more)), -1)
        unfold = "simp only [chance, found, List.length_cons, List.length_nil]; push_cast"
        less = below(e, self.most, gap, unfold)
        if less is None:
            return
        same = self.add(
            f"(.groups {of.few} {of.more} {of.most})",
            f"∀ T, |T| = {of.more}: ∃ T', |T'| = {of.few}, ∂T' = ∂T, {self.apart(TWIN)}; at most {of.most} such T have the same ∂T",
            "H_groups (by decide +kernel) (by decide)",
        )
        line, found = self._sum("=", of.more), exactly(e, of.more)
        small = "(by simp only [found]; positivity) (by simp only [found]; push_cast; linarith)"
        proof = (
            f"H_twins_groups (by decide) (by decide) {small} ({less}) line1 line{same} line{line}"
        )
        yield self._over(True, "≥", line, f"= {of.more}", found, proof), found

    def _others(self, t: int) -> int | None:
        """The line that says: for each T with more than `t` errors there are at most `t` edges of g with the same ∂T, and with their L as the
        answer E happens for T.
        """
        e = self.of
        if (e.errors.errors + 1) ** e.errors.count > MANY or self.named:
            return None
        bits, edges = e.errors.detectors, range(len(self.decoder.graph.edges))
        few = {0}
        for _ in range(t):
            few |= {v ^ self._flipped(i) for v in few for i in edges}
        for choice, v in e.cases():
            same = {x >> bits for x in few if (x ^ v) % (1 << bits) == 0}
            if sum(map(bool, choice)) > t and not any(e.happens(v >> bits, a) for a in same):
                return None
        return self.add(
            f"(.others {t})",
            f"∀ T, |T| > {t}: ∃ {TWIN} ⊆ g, |{TWIN}| ≤ {t}, ∂{TWIN} = ∂T, {self._answered}",
            "H_others (by decide) (by decide +kernel)",
        )


# The text that Lean has accepted, read back


class _Source(Derivation):
    """A derivation about ``u`` with the noise of its theorem."""

    def __init__(self, of: Derivation) -> None:
        self.__dict__.update(of.__dict__)
        assert isinstance(of.of, Alike)
        self.of = of.of.source
        self.most = of.most * self.of.places.parts / of.of.share

    @property
    def errors(self) -> Places:
        """What each error flips, with its part of the probability."""
        return self.of.places


@dataclass(frozen=True)
class Step:
    """A line of a derivation, as it stands in the text for Lean.

    Attributes:
        text: What Lean prints for it.
        rule: The rule that proves it, or "" for a fact about the errors that the kernel computes.
        uses: The numbers of the lines that the rule uses.
        computed: Whether the kernel uses the rule, with the circuit and the table of errors.
        why: A few words about the rule, or "".
    """

    text: str
    rule: str
    uses: tuple[int, ...]
    computed: bool
    why: str = ""


@dataclass(frozen=True)
class Read:
    """What Lean prints: the parts of the `assertion`, what E, T and g are, and the lines. `ends` are those that give the assertion."""

    assertion: tuple[str, ...]
    about: tuple[str, ...]
    lines: tuple[Step, ...]
    ends: tuple[int, ...]


_RULES = {
    "values": "weaken",
    "sum_words": "sum",
    "minus_kept": "minus",
    "still": "sum",
    "split": "turns",
    "flow_fewest": "flow",
    "flow_circuit": "flow",
    "parts": "groups",
    "for": "flow",
    "decoder_fewest": "decoder",
    "decoder_first": "decoder",
    "decoder_answers": "decoder",
    "decoder_least": "decoder",
    "decoder_some": "decoder",
    "given": "decoder",
    "fewest": "weaken",
    "either": "weaken",
    "weaken_opposite": "weaken",
    "weaken_lighter": "weaken",
    "weaken_others": "weaken",
    "above": "weaken",
    "below": "weaken",
    "below_own": "weaken",
    "both_own": "both",
    "many": "sum",
    "alone": "sum",
    "many_places": "sum",
    "more": "sum",
    "just": "sum",
    "promise_rest": "promise",
    "promise_on": "promise",
    "promise_always": "promise",
    "promise_happens": "promise",
    "promise_decided": "promise",
    "upper": "promise",
    "twins_groups": "twins",
    "tie": "twins",
    "ties": "twins",
    "ties_outside": "twins",
    "twins_alike": "groups",
    "groups_alike": "groups",
    "lower": "groups",
    "union_ties": "union",
    "union_others": "union",
    "union_first": "union",
    "first": "union",
    "two": "union",
    "conseq_smallest": "weaken",
    "groups_least": "groups",
    "groups_few": "groups",
    "groups_most": "groups",
    "sum_many": "sum",
    "conseq_shares": "weaken",
    "shares_least": "groups",
    "shares_few": "groups",
    "shares_many": "sum",
    "shares_union": "union",
    "union_many": "union",
    "weaken_odd": "weaken",
    "sum_odd": "sum",
    "promise_odd": "promise",
    "promise_known": "promise",
    "same": "weaken",
    "exact_above": "weaken",
    "exact_below": "weaken",
    "weaken_loses": "weaken",
    "weaken_ties": "weaken",
    "sum_all": "sum",
    "promise_all": "promise",
    "ties_above": "promise",
    "ties_below": "promise",
    "all_above": "weaken",
    "all_below": "weaken",
    **dict.fromkeys(("flow_known", "flow_flips"), "flow"),
    "fewest_cycles": "weaken",
    **dict.fromkeys(("ties_cycles", "twins_cycles"), "twins"),
    **dict.fromkeys(("union_cycles", "cycles_few", "cycles_union", "cycles_least"), "union"),
    "cycles_many": "sum",
    **dict.fromkeys(("decoder_near", "class"), "decoder"),
    **dict.fromkeys(("decoder_smallest", "class_smallest"), "decoder"),
    **dict.fromkeys(("sum_answers_every", "sum_answers_some"), "sum"),
    **dict.fromkeys(("weaken_answers_every", "weaken_answers_some"), "weaken"),
    **dict.fromkeys(
        ("sum_every", "sum_some", "sum_any", "sum_often", "sum_zeros", "sum_given"), "sum"
    ),
    **dict.fromkeys(("sum_least", "sum_most"), "sum"),
    **dict.fromkeys(("weaken_every", "weaken_some", "weaken_any"), "weaken"),
    "kept_class": "decoder",
    **dict.fromkeys(("kept_often", "kept_every", "kept_some"), "sum"),
    **dict.fromkeys(("kept_weaken_every", "kept_weaken_some"), "weaken"),
    **dict.fromkeys(("weaken_least", "weaken_most"), "weaken"),
    **dict.fromkeys(("way", "way_between", "way_plan", "way_sum", "way_every"), "sum"),
    "ways_lines": "ways",
    "ways_curve": "ways",
    "mean_plan": "mean",
    **dict.fromkeys(("range_class", "range_own", "class_curve"), "decoder"),
    **dict.fromkeys(("range_every", "range_some", "pairs_every", "pairs_some"), "sum"),
    **dict.fromkeys(("range_weaken_every", "range_weaken_some"), "weaken"),
    **dict.fromkeys(("weaken_curve_every", "weaken_curve_some"), "weaken"),
    **dict.fromkeys(("numbers", "numbers_changed", "most"), "sum"),
    **dict.fromkeys(("often_low", "often_high", "given_low", "given_high"), "weaken"),
    **dict.fromkeys(("kept_range_class", "kept_range_own"), "decoder"),
    **dict.fromkeys(("digits", "top", "kept_numbers", "kept_top"), "sum"),
    "curve": "weaken",
    **dict.fromkeys(
        (
            *("kept_often_low", "kept_often_high", "kept_given_low", "kept_given_high"),
            *("kept_range_weaken_low", "kept_range_weaken_high"),
            *("few_often_low", "few_often_high", "few_given_low", "few_given_high"),
            *("few_weaken_low", "few_weaken_high"),
        ),
        "weaken",
    ),
    "decoder_sweeps": "decoder",
    **dict.fromkeys(("no_more", "smallest", "few"), "weaken"),
    "groups_just": "groups",
    "union_just": "union",
    "few_numbers": "sum",
}
"""Theorems of the files `Steps*.lean` that are the same rule for people."""
_FACTS = (
    *("opposite", "groups", "others", "places", "search", "halves", "kept_range_known"),
    "few_known",
    *("merged", "families"),
    *(
        "one",
        "groups_search",
        "rounds",
        "table",
        "effects",
        "known",
        "lighter",
        "reaches",
        "unique",
        "flipped",
        "counted",
        "search_cycles",
        "search_apart",
        "search_first",
        "words",
        "decided",
    ),
)
"""Theorems about the errors and what they flip. For people these are no rules: the kernel computes them."""
_COMPUTED = ("flow", "flow_fewest", "flow_circuit", "flow_known", "flow_flips", "for", "alone")
_WHY = {
    "words": "the kernel counts the places for each χ",
    "sum_words": "ℙ[ v = 0 ] is the mean of all (−1)^(χ·v), and each of the m places has a factor of its own",
    "minus_kept": "without the kept shots with L(T) = 0",
    "places": "no error that can happen is such an edge",
    "one": "a tree of cases that the search has found",
    "groups_search": "a list of families that the search has found",
    "effects": "the probabilities of outcomes with the same effect, added",
    "merged": "the probabilities of outcomes with the same effect, added",
    "flow_circuit": "back through the whole circuit, one round after the other",
    "independent": "at most one error happens at each place",
    "families": "a list of families that the search has found",
    "parts": "one answer for all T ∈ F",
    "rounds": "a set of all rounds is one of these in one round, and flipped results",
    "alone": "without what the other families take away",
    "for": "back through one round, for every number of rounds",
    "either": "C has at most as many errors as T",
    "fewest": "C has at most as many errors as T",
    "weaken_opposite": "|T·A| ≤ {few} if |T| > {many}",
    "twins": "the smaller one of ℙ[T] and ℙ[T·A]",
    "twins_groups": "for each ∂T, together at most ℙ[T']",
    "tie": "of T and T ⊕ z, only one gets this answer",
    "ties": "of T and T ⊕ z, only one gets this answer",
    "ties_outside": "4 errors, half of z or more",
    "twins_alike": "one answer for all T ∈ F",
    "groups_alike": "the answer is L(T) for one T ∈ F",
    "lower": "the answer is L(T) for one set of F",
    "first": "the sum over all z, but one answer for all sets of F",
    "two": "errors at different places are independent",
    "table": "the sets stand in the text in rows, one for each ∂T",
    "conseq_smallest": "a smallest C has few enough errors for an answer",
    **dict.fromkeys(
        ("groups_least", "groups_few", "groups_most", "shares_least", "shares_few"),
        "one answer for all T with the same ∂T",
    ),
    "union_many": "few errors, or more",
    "conseq_shares": "a smallest C has few enough errors for an answer",
    "counted": "for each ∂T, the largest and the smallest class of T with the same L(T)",
    "shares_union": "few errors, or more",
    "weaken_odd": "the kernel compares each T with the first smallest set for ∂T",
    "sum_odd": "each qubit has the same number of places",
    "promise_odd": "with the answer of the decoder, E is this statement about T",
    "promise_known": "the sets that are counted",
    "known": "with the first smallest set for each ∂T, which stands in the text",
    "same": "the same number",
    "reaches": "with a bit for each ∂T and L(T): what 0, 1, 2, … errors flip",
    "unique": "with a bit for each ∂T and L(T): what 0, 1, 2, … errors flip",
    "weaken_loses": "c = L(C)",
    "weaken_ties": "c = L(C) for one such C",
    "sum_all": "the kernel adds up all sets T",
    "promise_all": "with the answer of the decoder, E is this statement about T",
    "class": "the theorem asks this of D",
    "sum_every": "the kernel adds up all values of ∂T",
    "sum_some": "the kernel adds up all values of ∂T",
    "sum_any": "the kernel adds up a lower end for each value of ∂T",
    "sum_often": "the kernel adds up the errors with ∂T = 0",
    "sum_zeros": "ℙ[ ∂T = 0 ] is the mean over all χ of 𝔼[ (−1)^(χ·∂T) ], a product over the places",
    "sum_given": "the kernel adds up the errors with ∂T = 0",
    "sum_least": "the kernel adds up all values of ∂T",
    "sum_most": "the kernel adds up all values of ∂T",
    "weaken_every": "c = L(C) for one such C",
    "weaken_some": "c = L(C) for one such C",
    "kept_class": "the theorem asks this of D",
    "kept_often": "the kernel adds up the errors that flip none of these bits",
    "kept_every": "the kernel adds up all values of ∂T with these bits 0",
    "kept_some": "the kernel adds up all values of ∂T with these bits 0",
    "kept_weaken_every": "c = L(C) for one such C",
    "kept_weaken_some": "c = L(C) for one such C",
    "weaken_least": "for each s, c = L(C) for one such C",
    "weaken_most": "for each s, c = L(C) for one such C",
    "range_class": "the theorem asks this of D",
    "range_every": "for k = 0, 1, 2, … errors, the kernel counts the ways to flip each ∂T with L(T)",
    "range_some": "for k = 0, 1, 2, … errors, the kernel counts the ways to flip each ∂T with L(T), and the last term is for more errors",
    "class_curve": "the theorem asks this of D",
    "pairs_every": "the kernel looks at all pairs of errors, and nothing happens at the other places",
    "pairs_some": "the kernel looks at all pairs of errors, and three or more of them count as p³",
    **dict.fromkeys(("weaken_curve_every", "weaken_curve_some"), "c = L(C) for one such C"),
    "range_weaken_every": "c = L(C) for one such C",
    "range_weaken_some": "c = L(C) for one such C",
    "flipped": "the event is this comparison",
    "decided": "the event is this comparison",
    "numbers": "a sum over all sets χ of results. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value. The same for these results and L(T) gives Nₖ − Aₖ",
    "most": "the kernel adds up all sets χ of results at this p",
    "often_low": "the other Nₖ are at least 0",
    "often_high": "all other terms together are at most what is left at the largest p",
    "given_low": "the lower end of ℙ[ ∂T = 0, L(T) = 1 ] and the upper end of ℙ[ ∂T = 0 ]",
    "given_high": "the upper end of ℙ[ ∂T = 0, L(T) = 1 ] and the lower end of ℙ[ ∂T = 0 ]",
    "kept_range_class": "the theorem asks this of D",
    "kept_range_known": "for each of these s the kernel compares the lightest C with L(C) = 0 and with L(C) = 1, for all p′ at once",
    "digits": "a sum over all sets χ of bits. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value",
    "top": "the same sum at the largest p",
    "curve": "the first numbers Nₖ, and the largest p for all the others",
    "kept_numbers": "a sum over all sets χ of bits. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value. The same with a sign for each value of the last bits gives Aₖ",
    "kept_top": "the kernel adds up all sets χ of bits at this p",
    "kept_often_low": "the other Nₖ are at least 0",
    "kept_often_high": "all other terms together are at most what is left at the largest p",
    "kept_given_low": "the lower end of the event and the upper end of ℙ[ ∂T = 0 ] for these bits",
    "kept_given_high": "the upper end of the event and the lower end of ℙ[ ∂T = 0 ] for these bits",
    **dict.fromkeys(("kept_range_weaken_low", "kept_range_weaken_high"), "c = L(C) = a(d)"),
    "few_known": "for each of these s a set C gives the answer, and the kernel finds none with the other answer that is as light, for all p′ at once",
    "few_numbers": "the numbers Nₖ are the digits of a sum over all sets χ of bits. For Aₖ the kernel adds up all sets of at most two errors",
    "few_often_low": "the other Nₖ are at least 0",
    "few_often_high": "all other terms together are at most what is left at the largest p",
    "few_given_low": "the first numbers Aₖ, and the upper end of ℙ[ ∂T = 0 ] for these bits",
    "few_given_high": "the first numbers Aₖ, Aₖ ≤ Nₖ for all others, and the lower end of ℙ[ ∂T = 0 ] for these bits",
    "few_weaken_low": "c = L(C) = a(d) wherever a(d) ≠ ?",
    "few_weaken_high": "c = L(C) = a(d) wherever a(d) ≠ ?; all others count",
    "fewest_cycles": "C has at most as many errors as T",
    "ties_cycles": "half of z: of T and T ⊕ z, only one gets this answer; more than half: all count",
    "union_cycles": "the sum over all z",
    "cycles_few": "the sum over k",
    "cycles_union": "few errors, or more",
    "twins_cycles": "one answer for T and T ⊕ z, if half of z is in T",
    "cycles_least": "the sum over k, as T has one number of errors",
    "still": "the sum over the errors of these turns",
    "split": "one turn, and one more for each time that again = 1",
    "way": "the sum over the errors of the calls before this decision",
    **dict.fromkeys(
        ("way_between", "way_plan"),
        "the kernel adds up the errors of the calls before this decision",
    ),
    "calls": "the calls that are always there, and each other one as often as a run comes to it",
    "mean_plan": "the lower ends added, and the upper ones",
    "way_sum": "the kernel adds up the errors of the calls on this way",
    "way_every": "the kernel counts the errors of the calls on this way, once for all p",
    "ways_lines": "each run takes one of these ways",
    "ways_curve": "each run takes one of these ways",
    "noise": "the probabilities of outcomes with the same effect, added",
    "order": "each error has three checks or more, two errors share at most one, and no error meets three others at a check of theirs",
    "no_more": "the errors that happen are such a T",
    "smallest": "with a smaller M, C ⊕ M would have fewer errors than each z",
    "few": "half of a z has to be there, or c = L(T)",
    "groups_just": "the answer is L(T) for one T ∈ F",
    "union_just": "few errors, or more",
}


def _printed_by_lean(text: str, only: str = "") -> list[list[str]]:
    """The strings that Lean compares with what it prints. `only`: those of the other theorems, which this function of Lean prints."""
    guards = re.findall(r"^#guard ([^\n]*) = \[\n(.*?)\]$", text, re.MULTILINE | re.DOTALL)
    return [
        [re.sub(r"\\(.)", r"\1", x) for x in re.findall(r'"((?:[^"\\]|\\.)*)"', body)]
        for what, body in guards
        if (re.findall(r"\.(textGiven|textForFewest)\b", what) or [""])[0] == only
    ]


def for_every_other(text: str) -> list[str]:
    """The theorem about the rate for every decoder with the same promise in the text for Lean, if there is one, with the lines that it uses."""
    uses = re.findall(
        r"^/-- \*\*(H-union)\*\* .* from the lines ([\d, ]*\d+ and \d+) -/$", text, re.MULTILINE
    )
    return [
        "\n".join([*says, "", f"  by {rule} over the number of errors, lines {used}"])
        for says, (rule, used) in zip(
            _printed_by_lean(text, only="textForFewest"), uses, strict=True
        )
    ]


def exactly_so_many(text: str) -> list[str]:
    """The theorems about exactly so many errors in the text for Lean, each with the lines that it uses."""
    uses = re.findall(
        r"^/-- \*\*(H-share)\*\*, .* from the lines ([\d, ]+ and \d+) -/$", text, re.MULTILINE
    )
    able = re.search(r'^#guard assertion\.placesGiven .* = "(.*)"$', text, re.MULTILINE)
    return [
        "\n".join([*says, "", f"  {able[1] if able else ''}", f"  by {rule}, lines {used}"])
        for says, (rule, used) in zip(_printed_by_lean(text, only="textGiven"), uses, strict=True)
    ]


def rule_of(theorem: str) -> str:
    """The rule that people read for the theorem ``H_…`` of a line, or "" for a fact that the kernel computes."""
    name = theorem.removeprefix("H_")
    return "" if name in _FACTS else f"H-{_RULES.get(name, name)}"


def read_back(text: str) -> Read:
    """The derivation from the text for Lean. The strings are those that Lean compares with what it prints, and each rule is the theorem
    that stands in the proof of its line.
    """
    start = [*re.finditer(r"^  (?:\w+\.)?(?:holds|every )", text, re.MULTILINE)][-1].start()
    # behind it there can be theorems about single values of p; and a mean has no E and no T
    assertion, *about, says = _printed_by_lean(text[:start])[-3:]
    proofs = re.findall(r"^theorem line\d+ .*? :=\n(.*?)\n\n", text, re.MULTILINE | re.DOTALL)
    lines = []
    for x, proof in zip(says, proofs, strict=True):
        rule = re.match(r"\s*(?:(?:AverageCalls|RateCalls)\.)?H_(\w+)", proof)
        assert rule
        uses = tuple(map(int, re.findall(r"\(line(\d+) V(?: h| h0 h1)?\)", proof)))
        why = _WHY.get(rule[1], "")
        if rule[1] == "weaken_opposite":  # the promise is the second line that it uses
            few, many = (re.search(r"\|T\| [≤>] (\d+)", y) for y in (says[uses[1] - 1], x))
            assert few and many
            why = why.format(few=few[1], many=many[1])
        lines.append(Step(x, rule_of(rule[1]), uses, rule[1] in _COMPUTED, why))
    last = text[start:]
    ends = tuple(int(a or b) for a, b in re.findall(r"line(\d+) (?:V b|U c)|⟨line(\d+) V", last))
    if not ends:  # one line has both ends
        ends = tuple(map(int, re.findall(r"fun V h => line(\d+) V h\)", last)[-1:]))
    return Read(tuple(assertion), tuple(x for y in about for x in y), tuple(lines), ends)


# The text for Lean


class _Terms(_Tree):
    """Terms with the names of the assertion."""

    def place(self, e: Expression) -> str:
        """Also ``q[i]``."""
        if isinstance(e, Index) and isinstance(e.at, Name):
            return f".part {self.names.index(e.of.text)} {e.at}"
        return super().place(e)

    def known(self, e: Expression) -> str:
        """What is known at the beginning."""
        of = e.of if isinstance(e, Quantified) else e
        assert isinstance(of, Binary)
        left, right = map(self.term, of.parts)
        return (
            f".all {_over(e)} ({left}, {right})"
            if isinstance(e, Quantified)
            else f".is {left} {right}"
        )

    def event(self, e: Expression) -> str:
        """An event."""
        if isinstance(e, Unary):
            return f"(.not {self.event(e.of)})"
        if isinstance(e, Quantified):
            return f"(.{'all' if e.sign == '∀' else 'any'} {_over(e)} {self.event(e.of)})"
        assert isinstance(e, Binary)
        if e.sign in ("∧", "∨"):
            sign = "and" if e.sign == "∧" else "or"
            return reduce(lambda a, b: f"(.{sign} {a} {b})", map(self.event, e.parts))
        left, right = e.parts
        if Experiment._operator(None, e.parts[0]) or Experiment._operator(None, e.parts[1]):  # type: ignore[arg-type]
            return (
                f"(.{'same' if e.sign == '=' else 'differ'} {self.term(left)} {self.term(right)})"
            )
        return f"(.{'equal' if e.sign == '=' else 'unequal'} {self.bit(left)} {self.bit(right)})"


def _over(e: Quantified) -> str:
    """``"i" 0 11 fun i =>`` for ``i ∈ {0..11}``."""
    of = numbers(e.over)
    return f"{quoted(e.over.name)} {of[0]} {len(of) - 1} fun {e.over.name} =>"


def _product(word: Word) -> str:
    """An operator as a product of letters."""
    of = [f"⟨{q}, {str(p in 'XY').lower()}, {str(p in 'YZ').lower()}⟩" for q, p in letters(word)]
    return row(of)


def _numbers(of: Sequence[int]) -> str:
    return row([*map(str, of)])


def _event(e: Expression, first: int = 0) -> str:
    """An event by the numbers of its comparisons."""
    left = count(first)

    def of(e: Expression) -> str:
        if isinstance(e, Unary):
            return f"(.not {of(e.of)})"
        if isinstance(e, Quantified):
            sign = "∧" if e.sign == "∀" else "∨"
            return of(Binary(sign, tuple(instance(e.of, e.over.name, k) for k in numbers(e.over))))
        assert isinstance(e, Binary)
        if e.sign in ("∧", "∨"):
            sign = "and" if e.sign == "∧" else "or"
            return reduce(lambda a, b: f"(.{sign} {a} {b})", [*map(of, e.parts)])
        one = f"(.unequal {next(left)})"
        return one if e.sign == "≠" else f"(.not {one})"

    return of(e)


def _bare(e: Expression) -> Expression | None:
    """An operator without its signs. None if it is only a sign."""
    if isinstance(e, Unary):
        return _bare(e.of)
    if isinstance(e, Binary) and e.sign == "·":
        parts = [x for x in map(_bare, e.parts) if x is not None]
        flat = [y for x in parts for y in (x.parts if isinstance(x, Binary) else (x,))]
        return Binary("·", tuple(flat)) if len(flat) > 1 else flat[0] if flat else None
    return None if isinstance(e, (Number, Binary)) else e


def _changes(d: Derivation) -> Iterator[str]:
    """What T has to change, so that a bit of L(T) is 1: a row for each bit, or for a range of them."""

    def one(e: Expression) -> Binary | None:
        while isinstance(e, Unary):
            e = e.of
        return e if isinstance(e, Binary) and e.sign in COMPARED else None

    def row(e: Binary, at: object) -> str:
        what = f"whether {Binary('=', e.parts)}"
        if any(map(d.of._operator, e.parts)):
            what = f"the sign of {_bare(Binary('·', e.parts)) or 1}"
        return f"L(T){f'[{at}]' * (len(d.of.parts) > 1)} ≔ 1 if T changes {what}, otherwise 0"

    def rows(e: Expression, first: int) -> Iterator[str]:
        while isinstance(e, Unary):
            e = e.of
        if of := one(e):
            yield row(of, first)
        elif isinstance(e, Quantified) and numbers(e.over)[0] == first and (of := one(e.of)):
            yield f"{row(of, e.over.name)}, for each {e.over}"
        else:
            inside = plain(e) if isinstance(e, Quantified) else e
            assert isinstance(inside, Binary)
            for part in inside.parts:
                yield from rows(part, first)
                first += len([*comparisons(plain(part))])

    return rows(d.event, 0)


def _in(names: Sequence[str]) -> str:
    """When an edge is in T. If two of its errors happen, they flip nothing together."""
    if len(names) == 1:
        return f"1 if {names[0]} is in T"
    return f"1 if an odd number of {', '.join(names)} is in T"


def about(d: Derivation) -> list[str]:
    """What ``E``, ``T``, ``|T|``, ``∂T``, ``L(T)`` and ``g`` are."""
    e, bits = d.errors, d.of.reads[0]
    graph, only, tree = "these errors", "", d.of.tree
    if tree.on:
        graph = (
            f"{tree.noise} on all qubits of {', '.join(map(str, tree.every[0].program.arguments))}"
        )
        only = f"; the errors happen only on {', '.join(map(str, tree.on))}"
    rate = f"each with probability {d.of.parameter}{'' if e.parts == 1 else f'/{e.parts}'}"
    if e.shares:
        what = f"out of {d.of.own_sorts}, independent"
    elif d.of.kinds is None and d.of.sorts:
        what = f"out of {d.of.sorts}, {rate}, independent"
    elif d.of.kinds is None:
        what = f"at each of {e.count} places at most one of {e.errors}, {rate}, independent at different places"
    else:
        kinds, qubits = d.of.kinds
        names = [*map(d.of.qubit, qubits)]
        if len(kinds) == 1:
            what = f"out of {short(', ', [f'{kinds[0]}({q})' for q in names])}, {rate}, independent"
        else:
            what = f"at most one of {', '.join(kinds)} on each of {short(', ', names)}, {rate}, independent on different qubits"
    return [
        f"E ≔ {d.event}",
        f"T ≔ the errors that happen, {what}",
        "|T| ≔ the number of errors in T",
        f"∂T ≔ the bits of {bits} that T flips",
        *_changes(d),
        f"g ≔ the graph of {graph}: a vertex for each bit of {bits}, an edge for each error that flips something{only}",
        *(f"T[{i}] ≔ {_in(d.of.edge(d._flipped(i)))}, otherwise 0" for i in d.named),
    ]


def _known(e: Experiment) -> list[Expression]:
    """What is known at the beginning, as Lean prints it."""
    return all_folded([written(x, e.before) for x in e.tree.facts], e.tree.letter)


def _blocks(e: Experiment) -> list[str]:
    """The blocks that begin in the programs, as Lean prints them: ``r : Rep3, one logical qubit``.

    Raises:
        NoRule: If the event has an operator on such a block that is written letter by letter, as ``XXX(r)``.
            Lean also prints what it is for the logical qubits, and this is not here.
    """
    found = {}
    for name, of in _outputs(e).items():
        before = e.course.inputs.get(name)
        if isinstance(of, Block) and not (
            isinstance(before, Block) and before.code.name == of.code.name
        ):
            many = "one logical qubit" if of.code.k == 1 else f"{of.code.k} logical qubits"
            found[name] = f"  {name} : {of.code.name}, {many}"
    for x in chain(*(parts_of(c) for c in comparisons(e.event))):
        if isinstance(x, Apply) and re.fullmatch("[IXYZ]+", str(x.head)):
            for name in {str(n) for n in used(x)} & found.keys():
                raise NoRule(
                    f"{x} has to be an operator of the logical qubits of {name}, as X̄({name})"
                )
    return list(found.values())


def _commas(first: str, of: Sequence[str]) -> list[str]:
    """Several parts in lines of at most 100 letters, if there is a comma to end them."""
    rows = [first]
    for x in of:
        if rows == [first]:
            rows[-1] += x
        elif len(rows[-1]) + len(x) + 2 > 100:
            rows[-1] += ","
            rows.append(f"  {x}")
        else:
            rows[-1] += f", {x}"
    return rows


def _sets(e: Experiment) -> list[str]:
    """The sets of qubits of the noise, as Lean prints them below it: ``left ≔ {q[i] | i ∈ {0..35}}``."""
    registers = [
        (Name(n), v)
        for n, v in chain(_outputs(e).items(), e.before.items())
        if isinstance(v, Qubits)
    ]

    def qubit(wire: int) -> Expression:
        return next(Index(n, Number(v.index(wire))) for n, v in registers if wire in v)

    found = []
    for name in (n for n in e.noise.types if n in e.sets):
        of = Members(tuple(map(qubit, sorted(e.sets[name])))).folded("i")
        *others, last = [""] if of.over else [*map(str, of.parts)] or [""]
        rows = [f"{name} ≔ {of}"] if of.over else _commas(f"{name} ≔ {{", [*others, f"{last}}}"])
        found += [f"  {x}" for x in rows]
    return found


def says(d: Derivation) -> list[str]:
    """The parts of the assertion, as Lean prints them."""
    e, tree = d.of, d.of.tree
    head = " ".join(
        [
            f"theorem {tree.name}",
            *(f"({n} : ℝ)" for n in tree.named("ℝ")),
            *(f"({x} : 𝔹{f'^{len(own)}' * (own != (x,))})" for x, own in tree.bits.items()),
        ]
    )
    types = {n: typed.type for typed in tree.inputs for n in typed.names}
    first = map(str, tree.every[0].program.arguments)
    inputs = [f"{n} : {types[n]}" for n in [*first, *e.apart]]
    known = map(str, _known(e))
    if tree.only:
        programs = [tree.one.call, *_blocks(e), tree.one.errors, *_sets(e)]
    else:
        programs = [*(_printed(run, str) for run in tree.runs), *_blocks(e), *_sets(e)]
    return [
        head,
        ", ".join(map(str, tree.range)),
        f"{{ {', '.join([*inputs, *known])} }}",
        f"{{ {tree.says(d.event, whole=True)} }}",
        *programs,
        f"{tree.answer} ← {tree.decoder}",
    ]


def _outputs(e: Experiment) -> dict[str, Value]:
    """What the names at the end are, in the order that Lean has: ``a[0]`` and ``a[1]`` are two names.

    Raises:
        NoRule: If the event or the decoder uses all of ``a``.
    """
    looped = {x.of.text for run in e.tree.every for x in run.results if isinstance(x, Index)}
    if both := looped.intersection(map(str, chain(used(e.event), e.tree.decoder.arguments))):
        raise NoRule(
            f"the event and the decoder use only what the last program returns, not {listed(sorted(both))}"
        )
    names = dict.fromkeys(e.course.inputs)
    for run in e.tree.runs:
        body, times = ((run,), 1) if isinstance(run, Run) else (run.body, _many(run))
        for t, one in product(range(times), body):
            assert isinstance(one, Run)
            back = [f"{x.of}[{t}]" if isinstance(x, Index) else x.text for x in one.results]
            for name in map(str, one.program.arguments):
                if (
                    name not in back
                    and name in names
                    and isinstance(e.course.inputs.get(name), Qubits)
                ):
                    del names[name]
            names |= dict.fromkeys(back)
    found = dict[str, Value]()
    for name in names:
        of, _, number = name.rstrip("]").partition("[")
        value = e.course.read(Index(Name(of), Number(int(number)))) if number else e.outputs[of]
        assert value is not None
        found[name] = value
    return found


_NAMES = re.compile(r"^set_option .*\n|^import .*\n", re.MULTILINE)
_CIRCUIT = re.compile(r"^def circuit : List Part := (\[\n.*?\])\n\n", re.MULTILINE | re.DOTALL)


def _space(e: Experiment, head: str) -> str:
    """Where the program of this name and its proof are in the text for Lean."""
    return "LogicalQ.Checked" if e.tree.only else f"LogicalQ.Checked.{head}"


def _turns(e: Experiment) -> list[str]:
    """The programs of the theorem for Lean, each with its noise."""

    def result(of: Name | Index) -> str:
        if isinstance(of, Index):
            return f"⟨{quoted(of.of.text)}, some {quoted(str(of.at))}⟩"
        return f"⟨{quoted(of.text)}, none⟩"

    def place(qubit: Expression) -> str:
        assert isinstance(qubit, Index)
        return f"({quoted(str(qubit.of))}, {qubit.at})"

    def call(run: Run) -> str:
        head = str(run.program.head)
        fields = [
            f"returns := {row([*map(result, run.results)])}",
            f"calls := {quoted(head)}",
            f"takes := {row([quoted(str(a)) for a in run.program.arguments])}",
            f"program := {_space(e, head)}.program",
            *["noise := .nothing"] * (run.noise is None),
            *[f"noise := .only {row([*map(place, run.on)])}"] * bool(run.on),
        ]
        return f"{{ {', '.join(fields)} }}"

    found = []
    for run in e.tree.runs:
        if isinstance(run, Run):
            found.append(f"{{ calls := [{call(run)}] }}")
        else:
            inside = ",\n      ".join(call(x) for x in run.body if isinstance(x, Run))
            loop = f"some ({quoted(run.over[0].name)}, {_many(run)})"
            found.append(f"{{ loop := {loop}, calls := [{inside}] }}")
    return found


def _everywhere(d: Derivation) -> list[str]:
    """For noise on some of the qubits: the circuit with the noise on all of them, and the edges that the lines name."""
    if not d.of.tree.on:
        return []
    whole = _CIRCUIT.search(d.of.noise.on(d.of.everywhere).proof.lean)
    assert whole
    return [f"  whole := {whole[1]}", f"  named := {_numbers(d.named)}"]


def _last(d: Derivation, line: int) -> str:
    """A line for the values of the parameters in the range."""
    if not isinstance(d.of, Alike):
        return f"({d.used(line).replace(f'line{line}', f'(line{line} V b.1 b.2)')})"
    one = f"(line{len(d.lines) + 1} V b.1 b.2)"
    found = f"({d.used(line).replace(f'line{line}', f'(line{line} U c.1 c.2)')})"
    rate = re.findall(r"rate\d+", d.lines[line - 1].fact)[-1]  # the end that the line has
    return (
        f"({one}.last {found} (by unfold {rate}; values; rw [u_is V]; unfold u; values; try ring))"
    )


def _read(of: Sequence[Any]) -> list[str]:
    """The last steps for the range: ``a`` and ``b`` are its two ends as numbers of `Rate`. One of them can be a decimal, as in ``p ≤ 0.01``."""
    if "." not in " ".join(map(str, of)):
        return ["  revert a b", "  values", "  exact fun a b => ⟨a, b⟩"]
    return [
        "  refine ⟨by norm_num [Rate.at] at a ⊢; linarith, by norm_num [Rate.at] at b ⊢; linarith⟩"
    ]


def _alike(of: Alike, p: str, most: Fraction) -> list[str]:
    """For lines about ``u``: the errors, and what ``u`` is."""
    name, share, parts = quoted(of.parameter), of.share, of.source.places.parts
    written, u = (
        Writer({of.source.parameter: "ℝ"}).rate(of.means),
        f"(source.seen {name} {share} V)",
    )
    return [
        f"/-- What flips the same is one error: each place has one, with probability {of.parameter} = {of.means}. The lines are about these errors. -/",
        f"def found : Found := source.flips {name}",
        f"theorem even : source.even {share} = true := by decide +kernel",
        f"def u : Rate := {written}   -- {of.means}",
        f"theorem u_is (V : Values) : {u}.number {name} = u.at V := by",
        f"  rw [Found.seen_here]; show (({share} : ℕ) : ℝ) * ({p} / (({parts} : ℕ) : ℝ)) = _; unfold u; values; push_cast; ring",
        f"theorem u_range (V : Values) (h : 0 ≤ {p} ∧ {p} ≤ {_number(most)}) : 0 ≤ {u}.number {name} ∧ {u}.number {name} ≤ {_number(most * share / parts)} := by",
        "  rw [u_is]; unfold u; values; constructor <;> linarith [h.1, h.2]",
        "",
    ]


def lean(d: Derivation) -> str:
    """The whole text: the program, the decoder and the noise with their proofs, and then the theorem."""
    real, one = d.source, d.of if isinstance(d.of, Alike) else None
    e, tree, name, found = real.of, real.of.tree, d.name, "source" if one else "found"
    programs = [
        x.proof.lean.text.replace("LogicalQ.Checked", _space(e, head))
        for head, x in e.programs.items()
    ]
    texts = [*programs, d.decoder.proof.lean.text, e.noisy.proof.lean.text]
    imports = dict.fromkeys(
        line for t in texts for line in re.findall(r"^import .*$", t, re.MULTILINE)
    )
    *shown, decoder, noise = (_NAMES.sub("", t).strip() for t in texts)
    write = Writer(dict.fromkeys(tree.named("ℝ"), "ℝ"))
    outputs = _outputs(e)
    at_end = outputs | {n: v for n, v in e.after.items() if n not in e.outputs}
    before, after = (_Terms(_registers(x)) for x in (e.before, at_end))
    ends = [f"(.{SIGNS[sign]}, {write.rate(of)})" for sign, of in tree.ends]
    ranges = [
        row([write.rate(x) for x in part.parts]) for part in tree.range if isinstance(part, Binary)
    ]
    asked = [
        f"⟨{_numbers(p.operators)}, {_numbers(p.results)}, {_numbers(p.answer)}⟩" for p in e.parts
    ]
    space = "LogicalQ.Stated"
    p = f"V.number {quoted(e.parameter)}"
    lines = [
        *imports,
        *d.imports,
        *["import LogicalQ.StepsFlips"] * bool(one),
        "set_option autoImplicit false",
        "set_option Elab.async false",
        "set_option maxRecDepth 1000000",
        "",
        *(line for text in shown for line in (text, "")),
        f"namespace {name}",
        decoder,
        f"end {name}",
        "",
        noise,
        "",
        f"namespace {space}",
        "open Noise",
        f"/-!\n{tree}\n-/",
        "",
        "/-- The assertion. -/",
        f"def assertion : Experiment {e.qubits} where",
        f"  name := {quoted(tree.name)}",
        f"  numbers := {row([quoted(n) for n in tree.named('ℝ')])}",
        f"  bits := {row([quoted(x) for x, own in tree.bits.items() for _ in own])}",
        f"  range := {row(ranges)}",
        f"  apart := {row([quoted(n) for n in e.apart])}",
        f"  input := {row([*map(before.known, _known(e))])}",
        f"  event := {after.event(d.event)}",
        f"  ends := {row(ends)}",
        f"  runs := [{(',' + chr(10) + '    ').join(_turns(e))}]",
        "  noise := Noise.Checked.model",
        "  data := Noise.Checked.data",
        "  resting := Noise.Checked.resting",
        "  circuit := Noise.Checked.circuit",
        f"  decoded := {quoted(name)}",
        f"  decoder := {name}.program",
        f"  reads := {[*_registers(outputs)].index(e.reads[0])}",
        f"  answer := ({quoted(tree.answer)}, {len(e.parts)})",
        "",
        *d.data,
        "/-- What the proof uses. Lean computes it again (`checked`). -/",
        f"def {found} : Found where",
        f"  given := {real.given}",
        f"  asked := {{ bits := {row([_numbers(x) for x in e.asked])}, parts := {row(asked)}, event := {_event(d.event)} }}",
        f"  operators := {row([_product(w) for w in e.operators])}",
        f"  places := {real.places}",
        *([f"  shares := {real.shares}"] if real.errors.shares else []),
        f"  errors := {real.errors.errors}",
        f"  parts := {real.errors.parts}",
        f"  parameter := {quoted(e.parameter)}",
        f"  most := ({real.most.numerator}, {real.most.denominator})",
        f"  graph := {name}.board.graph",
        *_everywhere(d),
        "",
        *d.computed,
        f"/-- The circuit is the program, the errors flip what `{found}` says, and without errors nothing is flipped. -/",
        f"theorem checked : {found}.checked assertion = true := {d.checked}",
        "",
        *(_alike(one, p, real.most) if one else []),
    ]
    lines += [
        f"def rate{i} : Rate := {write.rate(of)}   -- {of}" for i, of in enumerate(d.rates, 1)
    ]
    lines += d.before
    lines += [f"def fact{i} : {d.facts} := {line.fact}" for i, line in enumerate(d.lines, 1)]

    def guard(what: str, of: Sequence[str]) -> list[str]:
        rows = ",\n  ".join(map(quoted, of))
        return [f"#guard {what} = [\n  {rows}]"]

    above, meanings, texts = d.shown, [*about(real), *d.meanings], [x.text for x in d.lines]
    facts = f"[{', '.join(f'fact{i}' for i in range(1, len(d.lines) + 1))}].map (·.text {d.about})"
    if one:
        above = f"source.aboutOne assertion {quoted(one.parameter)} {one.share} ({above})"
        meanings = [*about(real), f"{one.parameter} ≔ {one.means}", *d.meanings]
        facts, texts = f"{facts} ++ [source.oneText assertion]", [*texts, e.effects]
    lines += [
        "",
        "-- Lean prints the assertion, and the lines of the derivation. These are the texts that people read.",
        *guard("assertion.text", says(real)),
        *guard(above, meanings),
        *guard(facts, texts),
        "",
    ]
    u = f"V.number {quoted(d.of.parameter)}"
    small = f"(h0 : 0 ≤ {u}) (h1 : {u} ≤ {_number(d.most)})"
    for i, line in enumerate(d.lines, 1):
        proof = re.sub(r"\bline(\d+)\b", r"(line\1 V h0 h1)", line.proof)
        lines += [
            f"/-- {i}  {line.text} -/",
            f"theorem line{i} (V : Values) {small} : fact{i}.Holds {d.about} V :=\n    {proof}",
            "",
        ]
    if one:
        lines += [
            f"/-- {len(texts)}  {texts[-1]} -/",
            f"theorem line{len(texts)} (V : Values) (h0 : 0 ≤ {p}) (h1 : {p} ≤ {_number(real.most)}) : source.One assertion {quoted(one.parameter)} {one.share} V :=\n"
            "    H_noise checked even rfl h0 (h1.trans (le_of_eq (by simp [source])))",
            "",
        ]
    last = ["H_every " * d._every(d.low) + _last(d, d.low)] if d.low else []
    last += [_last(d, d.high)] if d.high else []
    members = (
        "".join(f"List.forall_mem_cons.2 ⟨{x}, " for x in last)
        + "List.forall_mem_nil _"
        + "⟩" * len(last)
    )
    inner = (
        f"let U := source.seen {quoted(one.parameter)} {one.share} V; let c := u_range V b; "
        if one
        else ""
    )
    lines += [
        f"/-- The {e.parameter} of the range -/",
        f"theorem range (V : Values) (h : assertion.InRange V) : 0 ≤ {p} ∧ {p} ≤ {_number(real.most)} := by",
        "  have h := h _ (List.mem_singleton.2 rfl)",
        "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
        "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
        *_read(tree.range),
        "",
        f"/-- {tree.name} -/",
        f"theorem {tree.name} : assertion.Holds :=",
        f"  assertion.holds {found} checked Noise.Checked.fits {name}.program_sound {name}.program_sized (fun _ => rfl)",
        f"    (fun V h => ⟨(range V h).1, (range V h).2.trans (le_of_eq (by simp [{found}]))⟩)",
        f"    fun V h => let b := range V h; {inner}{members}",
        "",
        f"#print axioms {tree.name}",
        *d.after,
        f"end {space}",
        "",
    ]
    return "\n".join(lines)
