"""The exact rate for a small code and a decoder that finds the first smallest set, such as two rounds of three qubits.

If several smallest sets have the same syndrome, then it matters which one the decoder takes. One that promises ``first`` says it, so the errors
decide whether the event happens. For few places Lean looks at all sets of errors. Often the event is a short statement about them: for a
repetition code it happens if more than half of the qubits have an odd number of errors.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import comb

from ..decoder_language import WrittenProgram
from ..language.expressions import Binary, Expression, Name, Number
from ..logicalq._noise_lean import row
from ..logicalq._noise_lean import text as quoted
from .assertion import used
from .derived import ONE, SIGNS, Derivation, _power, _times, below, values
from .ends import Polynomial, ended, plus, power, times
from .fewest import _bits, _lines, _sum, _unequal, answered, has
from .rates import _is_result
from .runs import NoRule
from .syntax import filled

MANY = 1 << 12
"""So many sets of errors are not too many for the kernel."""
NAMES = ("u", "v", "w", "r", "s")
"""Names for the probability that a qubit has an odd number of errors."""


@dataclass(frozen=True)
class Odd:
    """An event that happens if so many qubits have an odd number of errors.

    Attributes:
        parts: For each qubit its places, as the bits of a number.
        least: So many qubits.
        name, chance: The probability that a qubit has an odd number of errors, and a short name for it.
        rate: The probability of the event, with the short name.
    """

    parts: tuple[int, ...]
    least: int
    name: str
    chance: Expression
    rate: Expression


def finds_first(decoder: WrittenProgram) -> bool:
    """Whether the decoder promises the first smallest set, and an answer."""
    return {"first", "answers"} <= {p.name for p in decoder.written.promises}


def _polynomial(a: Polynomial, name: str) -> Expression:
    """``3·u² − 2·u³``"""
    found: Expression | None = None
    for k, x in enumerate(a):
        if x:
            assert x.denominator == 1
            of = _times(Number(abs(x.numerator)), _power(Name(name), k))
            if found is None:
                assert x > 0
                found = of
            else:
                found = Binary("+" if x > 0 else "−", (found, of))
    return found or Number(0)


class FirstDerivation(Derivation):
    """A derivation that uses which smallest set the decoder finds."""

    imports = ("import LogicalQ.StepsFirst",)
    facts, about = "FirstFact", "assertion found firsts"
    flow, whole = "(.fewest (.fact .flow))", "(.fewest (.fact {}))"
    of_flow = "H_flow_fewest (S := firsts.unseen) (V := V)"
    own = ("first", "answers")
    shown = "FirstSet.text assertion found firsts"
    odd: Odd | None = None

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, what the first smallest set is, and what ``e(T)`` is."""
        found = [
            "c = ⊥ if the decoder has no answer, and then E happens",
            "first smallest set C ≔ |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) for each T with ∂T = ∂C",
            f"C ≼ T ≔ at the first bit of {self.of.reads[0]} that is 1, C has the edge with the smaller number, or both have the same edge and C ≼ T without it",
            self.numbers,
        ]
        if self.odd:
            found += [
                "e(T) ≔ the qubits on which T has an odd number of errors",
                f"{self.odd.name} ≔ {self.odd.chance}",
            ]
        return tuple(found)

    @cached_property
    def numbers(self) -> str:
        """Which numbers the edges of g have. It depends on them which smallest set is the first one."""
        errors = [*zip(self.of.errors.flips, self.of._faults, strict=True)]
        results, others = (
            [v for (v,), row in errors if _is_result(row) == yes] for yes in (True, False)
        )
        if results + others != [self._flipped(i) for i in range(len(self.decoder.graph.edges))]:
            raise NoRule("the edges of g are in another order than the errors")
        first = "first the flipped results, then the errors on qubits, each " if results else ""
        return f"numbers of the edges of g ≔ {first}in the order of the program"

    @cached_property
    def flips(self) -> list[int]:
        """What each set of errors flips."""
        e = self.of
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(e.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        if 1 << e.errors.count > MANY:
            raise NoRule(f"{e.errors.count} places have too many sets of errors for a list")
        return self._all([v for (v,) in e.errors.flips])

    @staticmethod
    def _all(of: Sequence[int]) -> list[int]:
        flips = [0]
        for v in of:
            flips += [v ^ x for x in flips]
        return flips

    @cached_property
    def firsts(self) -> dict[int, tuple[int, int]]:
        """For each syndrome the first smallest set of edges of the decoder's graph, as a number, and what it flips."""
        graph, bits = self.decoder.graph, self.of.errors.detectors
        ends = [set(d) for d, _, _ in graph.edges]
        if len(ends) != self.of.errors.count:
            raise NoRule("two errors flip the same, so they are one edge of the graph")
        by = defaultdict[int, list[int]](list)
        flips = self._all([self._flipped(i) for i in range(len(ends))])
        for x, v in enumerate(flips):
            here = by[v % (1 << bits)]
            if here and x.bit_count() < here[0].bit_count():
                here.clear()
            if not here or x.bit_count() == here[0].bit_count():
                here.append(x)

        def order(s: int, x: int) -> Iterator[int]:
            """The edges of the set in the order in which a search takes them."""
            while x and s:
                d = (s & -s).bit_length() - 1
                a = next(i for i in _bits(x) if d in ends[i])
                yield a
                x ^= 1 << a
                for i in ends[a]:
                    s ^= 1 << i

        most = answered(self.decoder)
        found = {}
        for s, sets in sorted(by.items()):
            x = min(sets, key=lambda x, s=s: tuple(order(s, x)))  # type: ignore[misc]
            if x.bit_count() > most:
                raise NoRule(
                    f"{self.name} promises an answer for at most {most} errors, and {x.bit_count()} errors have a ∂T that no smaller set has"
                )
            found[s] = x, flips[x] >> bits
        return found

    @cached_property
    def happens(self) -> list[bool]:
        """For each set of errors, whether the event happens."""
        flips, bits = self.flips, self.of.errors.detectors
        return [self.of.happens(v >> bits, self.firsts[v % (1 << bits)][1]) for v in flips]

    def _counted(self, happens: Sequence[bool]) -> list[int]:
        """For how many sets with 0, 1, … errors this holds."""
        found = [0] * (self.of.errors.count + 1)
        for x, yes in enumerate(happens):
            found[x.bit_count()] += yes
        return found

    def _about_qubits(self) -> Odd | None:
        """The event as a statement about the qubits with an odd number of errors, if it is one."""
        by = defaultdict[str, int](int)
        for i, fault in enumerate(self.of._faults):
            where = fault.place.split()[1:]
            if not _is_result(fault):
                if len(where) != 1:
                    return None
                by[where[0]] |= 1 << i
        parts = tuple(by.values())
        sizes = {m.bit_count() for m in parts}
        if len(sizes) != 1:
            return None
        odd = [sum((x & m).bit_count() % 2 for m in parts) for x in range(len(self.flips))]
        least = min((k for k, yes in zip(odd, self.happens, strict=True) if yes), default=0)
        if not least or any((k >= least) != yes for k, yes in zip(odd, self.happens, strict=True)):
            return None
        (m,), p, n = sizes, Name(self.of.parameter), len(parts)
        none = Binary("−", (ONE, p))
        of = [
            _times(Number(comb(m, k)), _power(p, k), _power(none, m - k))
            for k in range(1, m + 1, 2)
        ]
        chance = _sum(*of) if len(of) > 1 else of[0]
        rate: Polynomial = (Fraction(0),)
        for k in range(least, n + 1):  # with u instead of p
            one = times(power(self.poly(p), k), power(self.poly(none), n - k))
            rate = plus(rate, one, comb(n, k))
        tree = self.of.tree
        for name, meant in tree.short.items():
            if self.poly(meant) == self.poly(chance):
                return Odd(parts, least, name, meant, _polynomial(rate, name))
        name = next(x for x in NAMES if x not in tree.names)
        return Odd(parts, least, name, chance, _polynomial(rate, name))

    @staticmethod
    def _valued(*of: Expression) -> str:
        """What the names in these numbers are."""
        names = "let_here, let_other, ne_eq, String.reduceEq, not_false_eq_true"
        return f"{values(*of)}; (try simp only [{names}])"

    @property
    def _short(self) -> tuple[str, list[str]]:
        """For Lean: the values with the short name, and the numbers in them."""
        if self.odd is None:
            return '(V.let_ "" ((Rate.num 0 0).at V))', []
        rate = self.rate(self.odd.chance)
        return f"(V.let_ {quoted(self.odd.name)} ({rate}.at V))", [rate]

    def _summed(self, many: Sequence[int], of: Expression, short: bool) -> str:
        """The sum over the sets is this number."""
        rate, n = self.rate(of), self.of.errors.count
        at, more = self._short if short else ("V", [])
        return (
            f"(by\n      show poly {n} (found.rate V) (fun k => List.getD {[*many]} k 0) {n} = {rate}.at {at}\n"
            f"      rw [rate_is]; unfold {' '.join(dict.fromkeys((rate, *more)))}; {self._valued(of)}; norm_num [poly, List.range_succ]; try ring)"
        )

    def _same(self, a: Expression, b: Expression, short: bool = True) -> str:
        """Two numbers are the same, where `a` can use the short name."""
        x, y = self.rate(a), self.rate(b)
        at, more = self._short if short else ("V", [])
        names = " ".join(dict.fromkeys((x, y, *more)))
        return f"(by show {x}.at {at} = {y}.at V; unfold {names}; {self._valued(a, b)}; try ring)"

    @cached_property
    def exact(self) -> tuple[int, Expression]:
        """The line with ``ℙ[E] = q``, and `q` without the short name."""
        name, most, counts = self.name, answered(self.decoder), self._counted(self.happens)
        first = self.add(
            ".first",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, C is the first smallest set with ∂C = s ∧ c = L(C) }}",
            f"H_decoder_first (S := firsts) (V := V) {name}.program_first",
        )
        answers = self.add(
            "(.fewest .answers)",
            f"∀ T, |T| ≤ {most}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := firsts.unseen) (V := V) {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        uses = f"line1 line{first} line{answers}"
        self.odd = odd = self._about_qubits()
        if odd is None:
            return self._known(uses, counts)
        every = self.add(
            ".odd",
            f"∀ T: {{ s = ∂T }} {name} {{ E ⇔ |e(T)| ≥ {odd.least} }}",
            f"H_weaken_odd fitting (by decide +kernel) (by decide +kernel) {uses}",
        )
        shown = odd.rate
        self.rate(odd.chance)
        count = [m.bit_count() % 2 == 1 for m in (x & odd.parts[0] for x in range(len(self.flips)))]
        more = [
            sum((x & m).bit_count() % 2 for m in odd.parts) >= odd.least
            for x in range(len(self.flips))
        ]
        tree = self.of.tree
        if tree.value is not None and {*map(str, used(tree.value))} == {odd.name}:
            shown = tree.value
        ones, twos = self._counted(count), self._counted(more)
        size = self.add(
            f"(.size {self.rate(shown)})",
            f"ℙ[ i ∈ e(T) ] = {odd.name} for each qubit i, and ℙ[ |e(T)| ≥ {odd.least} ] = {shown}",
            f"H_sum_odd (one := {ones}) (two := {twos}) fitting (by decide +kernel) (by decide +kernel) "
            f"{self._summed(ones, odd.chance, False)} {self._summed(twos, shown, True)}",
        )
        value = filled(shown, {odd.name: odd.chance})
        line = self.add(
            f"(.exact true {self.rate(shown)} {self.rate(value)})",
            f"ℙ[E] = ℙ[ |e(T)| ≥ {odd.least} ] = {shown}",
            f"H_promise_odd {self._same(shown, value)} line{every} line{size}",
        )
        return line, value

    def _known(self, uses: str, counts: Sequence[int]) -> tuple[int, Expression]:
        """The same if the event is no short statement: Lean counts the sets for which it happens."""
        n, p = self.of.errors.count, Name(self.of.parameter)
        some = ", ".join(f"{m} with |T| = {k}" for k, m in enumerate(counts) if m)
        known = self.add(
            f"(.known {counts})",
            f"for c = L(C) of the first smallest set C with ∂C = ∂T: E holds for no T{some and f' except {some}'}",
            f"H_known fitting (by decide +kernel) (by decide +kernel) (by decide +kernel) {uses}",
        )
        terms = [
            _times(Number(m), _power(p, k), _power(Binary("−", (ONE, p)), n - k))
            for k, m in enumerate(counts)
            if m
        ]
        of = _sum(*terms) if len(terms) > 1 else terms[0] if terms else Number(0)
        line = self.add(
            f"(.exact false {self.rate(of)} {self.rate(of)})",
            f"ℙ[E] = {of}",
            f"H_promise_known fitting {self._same(of, of)} {self._summed(counts, of, False)} line{known}",
        )
        return line, of

    def used(self, line: int) -> str:
        """How a rule uses a line about ``ℙ[E]``."""
        exact = self.lines[line - 1].fact.startswith("(.exact")
        return f"line{line}.2.2" if exact else super().used(line)

    def _decided(self, value: Expression) -> int:
        line, of = self.exact
        if any(plus(self.poly(value), self.poly(of), -1)):
            raise NoRule(f"the rules give ℙ[E] = {of}, and this is not {value}")
        if of == value:
            return line
        return self.add(
            self.whole.format(f"(.bound false .eq {self.rate(value)})"),
            f"ℙ[E] = {ended(value)}",
            f"H_same {self._same(of, value, short=False)} line{line}",
        )

    def _end(self, wanted: Expression, sign: int) -> int:
        """``ℙ[E] ≤ …`` or ``ℙ[E] ≥ …``"""
        line, of = self.exact
        gap = tuple(sign * x for x in plus(self.poly(wanted), self.poly(of), -1))
        a, b = (of, wanted) if sign == 1 else (wanted, of)
        how, rule = ("≤", "above") if sign == 1 else ("≥", "below")
        names = " ".join(dict.fromkeys((self.rate(a), self.rate(b))))
        proof = below(self.of, self.most, gap, f"unfold {names}; {values(a, b)}")
        if proof is None:
            raise NoRule(f"the rules give ℙ[E] = {of}, and this does not prove {how} {wanted}")
        return self.add(
            self.whole.format(f"(.bound false .{SIGNS[how]} {self.rate(wanted)})"),
            f"ℙ[E] {how} {ended(wanted)}",
            f"H_exact_{rule} ({proof}) line{line}",
        )

    def _above(self, wanted: Expression, both: bool) -> int:
        return self._end(wanted, 1)

    def _under(self, wanted: Expression, both: bool) -> int:
        return self._end(wanted, -1)

    def _every(self, line: int) -> bool:
        return False

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the errors, and the first smallest sets."""
        e, odd = self.of.errors, self.odd
        edges = [
            f"⟨1, {row([*map(str, _bits(v % (1 << e.detectors)))])}, {row([*map(str, _bits(v >> e.detectors))])}⟩"
            for (v,) in e.flips
        ]
        p = f"V.number {quoted(self.of.parameter)}"
        firsts = _lines(f"({s}, {x}, {of})" for s, (x, of) in self.firsts.items())
        found = [
            "/-- For each syndrome: the first smallest set of edges, as the bits of a number, and what it flips that the event compares. -/",
            "def firsts : FirstSet where",
            f"  graph := [\n    {_lines(edges)}]",
            f"  most := {answered(self.decoder)}",
            f"  firsts := [\n    {firsts}]",
        ]
        if odd:
            found += [
                f"  parts := {[*odd.parts]}",
                f"  least := {odd.least}",
                f"  name := {quoted(odd.name)}",
                f"  chance := {self.rate(odd.chance)}",
            ]
        return [
            *found,
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : firsts.unseen.fits found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p} := by",
            f"  show {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


__all__ = ["FirstDerivation", "Odd", "finds_first"]
