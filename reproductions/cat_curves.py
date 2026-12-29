"""The logical error rate of a program with cat states, d = 3 (arXiv:2208.05601), as one theorem for all p ≤ 0.01.

``ℙ[ … ]`` is a sum of ``N·(p/15)ᵏ·(1 − p)ⁿ⁻ᵏ`` over the number k of errors. The kernel finds the numbers N for k ≤ 8 once, and more errors are one more term of
the upper end. Each published p is then one line, and the pseudothreshold is a statement about two ranges of p.

How the numbers are found: all rounds have the same noise, and an error of a round changes only the comparison of its results with those of the round before, and
the one of the next round with its own. So the sum over all signs goes from one round to the next, as a product of matrices with 64 rows. Python finds the
numbers here in this way, and Lean does the same again (`LogicalQ/CurveRounds.lean`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import cache, cached_property, lru_cache
from math import ceil, comb, floor

from cats import LOOKUP, NEW, PROVED, RULES, table

from scalerqec.claims.call_rates import Answer, CallRate, answers
from scalerqec.claims.schemes.curved import At
from scalerqec.language.reader import RAISED
from scalerqec.logicalq import Code, Program
from scalerqec.logicalq._noise_lean import text as quoted

Ends = tuple[tuple[str, str], ...]
MOST = 8
"""The kernel counts up to so many errors."""


@dataclass(frozen=True)
class Event:
    """The logical error after some rounds, together with comparisons that find no difference.

    Attributes:
        rounds: So many rounds were measured.
        zero: ``0`` says that all results of the first round are 0, and ``r`` that round ``r`` has the same results as the one before.
        last: The round with the results that the decoder gets, or None: it gets zeros.
    """

    rounds: int
    zero: tuple[int, ...] = ()
    last: int | None = None

    @property
    def signs(self) -> int:
        """The sum is over so many signs, as a power of two."""
        return 6 * len(self.zero) + (4 if self.last is None else 7)

    @property
    def lean(self) -> str:
        last = "none" if self.last is None else f"(some {self.last})"
        tests = f"[failed {self.rounds} {last}]"
        for r in reversed(self.zero):
            tests = (
                f"zeroAt {self.rounds} {r} ++ {tests if tests.startswith('[') else f'({tests})'}"
            )
        return tests


WAYS = {
    "Shor": (
        (Event(4, (), 3), Event(4, (1,), 3), Event(4, (2,), 3), Event(4, (1, 2), 3)),
        (Event(3, (2,), 2), Event(3, (1, 2), 2)),
        (Event(2, (1,), 1),),
    ),
    "AdaptiveStrong": ((Event(3, (), 2), Event(3, (1,), 2)), (Event(2, (1,), 1),)),
    "AdaptiveWeak": (
        (Event(2), Event(2, (0,)), Event(2, (1,)), Event(2, (0, 1))),
        (Event(2, (1,), 1), Event(2, (0, 1), 1)),
        (Event(1, (0,)),),
    ),
}
"""How often a run takes each way through a program and ends with an error, by the names of the programs. Two events are the first one without the second one. Four
are the first one without the next two, and what is in both of these is counted once."""


# The numbers


def _flips(syndrome: int) -> int:
    return LOOKUP[syndrome]


@cache
def _signs() -> tuple[int, ...]:
    """The event as a sum of signs: bit 0 is Z̄, bits 1 to 3 are what the decoder gets first, and bits 4 to 6 what the checks at the end find after that."""
    event = [(v & 1) ^ _flips(v >> 1 & 7) ^ _flips(v >> 4) for v in range(128)]
    return tuple(
        sum((-1) ** (v & j).bit_count() * x for v, x in enumerate(event)) for j in range(128)
    )


class Numbers:
    """The numbers N₀, …, N₈ of events, from one round. A sum of powers of x is one whole number: its value at x = 2^digits."""

    def __init__(self, digits: int = 120) -> None:
        self.x = 1 << digits
        self.end = self.x ** (MOST + 1)
        self.places = table(1).rows
        self._power = lru_cache(None)(lambda base, k: pow(base, k, self.end))
        self.round = [[self._mean(o, a) for a in range(4096)] for o in (0, 1)]

    def _mean(self, logical: int, signs: int) -> int:
        """The mean sign of one round: a factor for each place, by how often its errors flip the sign."""
        many: dict[int, int] = {}
        for place in self.places:
            odd = sum(s for v, s in place if (v & (signs | logical << 12)).bit_count() & 1)
            many[odd] = many.get(odd, 0) + 1
        found = 1
        for odd, k in many.items():
            found = found * self._power((1 + (15 - 2 * odd) * self.x) % self.end, k) % self.end
        return found

    @cache  # noqa: B019
    def _from(self, logical: int, nodes: tuple[int | None, ...]) -> tuple[int, ...]:
        """All rounds after a comparison, for each of its 64 signs. None: this comparison is 0, so all signs count."""
        if not nodes:
            return (1,) * 64
        after, own = self._from(logical, nodes[1:]), self.round[logical]
        some = range(64) if nodes[0] is None else (nodes[0],)
        return tuple(sum(own[a | b << 6] * after[b] for b in some) % self.end for a in range(64))

    def of(self, event: Event, places: int) -> list[int]:
        """The numbers for a table with so many places. In those that are too many nothing is flipped."""
        total = 0
        for j, sign in enumerate(_signs()):
            first, then = (j >> 1 & 7) << 3, (j >> 4) << 3
            nodes: list[int | None] = []
            for r in range(event.rounds + 1):
                if event.last is None:
                    here = then
                else:
                    here = (first if r <= event.last else 0) ^ (then if r == event.rounds else 0)
                nodes.append(None if r in event.zero else here)
            start = range(64) if nodes[0] is None else (nodes[0],)
            after = self._from(j & 1, tuple(nodes[1:]))
            total += sign * sum(after[a] for a in start)
        idle = places - event.rounds * len(self.places)
        total = total * self._power(1 + 15 * self.x, idle) % self.end
        size = 1 << (7 + 6 * len(event.zero))
        found = [total // self.x**k % self.x for k in range(MOST + 1)]
        assert all(x % size == 0 for x in found)
        return [x // size for x in found]


@cache
def _numbers() -> Numbers:
    return Numbers()


# The text


def _raised(k: int) -> str:
    return "" if k == 1 else str(k).translate(RAISED)


def _pair(x: Fraction | str) -> tuple[int, int]:
    """``0.00166`` is 166 with five digits after the point."""
    if isinstance(x, Fraction):
        after = next(k for k in range(400) if (x * 10**k).denominator == 1)
        return int(x * 10**after), after
    after = -int(Decimal(x).as_tuple().exponent)
    return int(Decimal(x).scaleb(after)), max(after, 0)


def _printed(x: tuple[int, int]) -> str:
    """The same as Lean prints it: ``0.00166242`` and ``1.71936·10⁻⁵``. A large number is ``4.8·10¹⁵``."""
    digits, after = x
    ten = len(str(digits)) - 1 - after
    if 0 < digits and not -4 < ten < 6:
        front = f"{str(digits)[0]}.{str(digits)[1:]}" if digits > 9 else str(digits)
        return f"{front}·10{str(ten).translate(RAISED)}"
    return f"{Decimal(digits).scaleb(-after):f}"


@dataclass(frozen=True)
class CatCurve:
    """The logical error rate of a program for all p up to 0.01: `Z̄` after the program, the perfect checks at the end, and the corrections of `Lookup`.

    Attributes:
        name: The name of the theorem.
        program: `Shor`, `AdaptiveStrong` or `AdaptiveWeak`.
        published: The published values of p.
        beside: Two neighbouring values of p, found by a search. Up to the first one the rate is at most 2/3·p, and from the second one at least.
        digits: A line about a published p has so many digits.
    """

    name: str
    program: Program
    published: tuple[str, ...]
    beside: tuple[str, str]
    digits: int = 6

    what = "ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ]"
    decoders = "Lookup"
    top = "0.01"
    copies = None
    large = False

    @property
    def rule(self) -> str:
        return self.program.definition.name

    @property
    def ways(self) -> tuple[tuple[Event, ...], ...]:
        return WAYS[self.rule]

    @property
    def places(self) -> int:
        """The errors of all ways are written for so many places."""
        return 72 * max(e.rounds for way in self.ways for e in way)

    # The numbers

    @cached_property
    def events(self) -> list[list[list[int]]]:
        return [[_numbers().of(e, self.places) for e in way] for way in self.ways]

    @cached_property
    def parts(self) -> list[list[int]]:
        """The numbers of each way."""
        signs = {1: (1,), 2: (1, -1), 4: (1, -1, -1, 1)}
        return [
            [sum(s * x for s, x in zip(signs[len(way)], k, strict=True)) for k in zip(*way)]
            for way in self.events
        ]

    @cached_property
    def numbers(self) -> list[int]:
        """Those of the rate."""
        return [sum(k) for k in zip(*self.parts)]

    @property
    def more(self) -> int:
        """At p, more than eight errors on one way are at most so likely, times p⁹."""
        return comb(self.places, MOST + 1)

    def low(self, p: Fraction) -> Fraction:
        """The lower end."""
        terms = zip(self.numbers, range(MOST + 1))
        return sum((x * (p / 15) ** k * (1 - p) ** (self.places - k) for x, k in terms), Fraction())

    def high(self, p: Fraction) -> Fraction:
        """The upper end."""
        return self.low(p) + len(self.parts) * self.more * p ** (MOST + 1)

    # The published values

    @cached_property
    def points(self) -> dict[str, CatPoint]:
        """The theorems with numbers, by the value of p."""
        names = (f"{self.name}_{p.replace('.', '_')}" for p in self.published)
        return {p: CatPoint(name, self, Fraction(p)) for name, p in zip(names, self.published)}

    @cached_property
    def crossing(self) -> CatCrossing:
        """The pseudothreshold."""
        return CatCrossing(
            f"{self.name.removesuffix('Rate')}Pseudothreshold", self, Fraction(self.beside[0])
        )

    # The text

    def _terms(self, numbers: Sequence[int]) -> str:
        return " + ".join(
            f"{x}·(p/15){_raised(k)}·(1 − p){_raised(self.places - k)}"
            for k, x in enumerate(numbers)
            if x
        )

    def _ends(self, numbers: Sequence[int], ways: int = 1) -> Ends:
        low = self._terms(numbers)
        return ("≥", low), ("≤", f"{low} + {ways * self.more}·p{_raised(MOST + 1)}")

    @property
    def formula(self) -> str:
        """Both ends, for a page."""
        first = self._terms(self.numbers).partition(" + ")[0]
        size = len(self.parts) * self.more
        after = 2 - len(str(size))
        rest = f"{_printed((ceil(size * Fraction(10) ** after), after))}·p{_raised(MOST + 1)}"
        return f"L(p) ≤ ℙ[E] ≤ L(p) + {rest} for all p ≤ {self.top}, where L(p) = {first} + …"

    @cached_property
    def assertion(self) -> CallRate:
        """What people read."""
        from p2208_05601 import Checks

        return CallRate.of(
            self.name,
            self.program,
            Checks,
            "Lookup",
            range=[f"0 ≤ p ≤ {self.top}"],
            noise="CatGates(p, data)",
            sets=["data ≔ {q[i] | i ∈ {0..6}}"],
            known="Z̄(q) = (−1)^x",
            gives="u",
            answers=[Answer("f", ("u",), 3, 5), Answer("g", ("u", "s"), 3, 5)],
            event="Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)",
            ends=self._ends(self.numbers, len(self.parts)),
        )

    @property
    def spec(self) -> str:
        return str(self.assertion)

    def written(self, name: str, about: Sequence[str]) -> str:
        """The same text with another name and other lines about p and the ends."""
        first, _, given, _, _, *rest = self.assertion.lines
        ends = [x for x in about if x.startswith("{")]
        first = first.replace(f"theorem {self.name} ", f"theorem {name} ", 1)
        return "\n".join([first, *(x for x in about if x not in ends), given, *ends, *rest])

    @property
    def after(self) -> list[str]:
        """What follows from the theorem, as Lean prints it: a line for each published p, and those about the pseudothreshold."""
        return [*(x.line for x in self.points.values()), *self.crossing.lines]

    # The file

    def whole(self, code: Code) -> str:
        """The file for Lean with all layers."""
        return self.lean

    @cached_property
    def derived(self) -> str:
        """The first part of the file: up to the theorem for all p."""
        rule, of, n = RULES[self.rule], self.assertion, self.places
        plan, each = rule.plan, [e for way in self.ways for e in way]
        found = [x for way in self.events for x in way]
        digits = max((2**e.signs * (15 * n) ** MOST).bit_length() for e in each)
        out = [
            "import CatStates.SameRounds",
            f"import CatStates.Ways{plan.title()}",
            "import LogicalQ.CurveCrossing",
            f"/-! {self.rule}, 0 ≤ p ≤ {self.top}: `reproductions/p2208_05601.py` writes this file. -/",
            "set_option maxRecDepth 1000000",
            "set_option maxHeartbeats 0",
            "set_option linter.dupNamespace false",
            f"namespace LogicalQ.Noise.CatStates.{self.name}",
            f"open RateCalls {plan}Ways Signs",
            "",
            "/-! ## The numbers of the kernel -/",
            "/-- How often 0, 1, …, 8 errors give each event -/",
            f"def events : List Asks := [{f',{NEW}'.join(_event(e, n, x) for e, x in zip(each, found))}]",
            f"theorem counted : finds {digits} {MOST} events = true := by decide +kernel",
        ]

        def about(e: Event, tests: str, numbers: str, rows: str) -> str:
            idle = n - 72 * e.rounds
            return f"Coefficients (idle {idle} {rows}) {6 * e.rounds + 7} 15 {MOST} ({tests}) {numbers}"

        for i, (e, x) in enumerate(zip(each, found)):
            out += [
                f"theorem sum{i + 1} : {about(e, e.lean, str(x), f'(rowsOf {e.rounds})')} := found counted {i} rfl (by decide +kernel)"
            ]
        first = 1
        for i, (way, numbers) in enumerate(zip(self.ways, self.parts)):
            sums = [f"sum{first + j}" for j in range(len(way))]
            first += len(way)
            rule_ = {1: "", 2: ".minus", 4: ".neither"}[len(way)]
            how = sums[0] + rule_ + "".join(f" {x}" for x in sums[1:])
            how = f"({how} (by decide +kernel))" if rule_ else how
            out += [
                "",
                f"/-- Way {i} together with the event -/",
                f"def N{i} : List ℕ := {numbers}",
                f"theorem numbers{i} : {about(way[0], f'tests{i}', f'N{i}', f'rows{way[0].rounds}')} := .same {how} (by decide +kernel)",
            ]

        def ends(numbers: str, ways: int = 1) -> str:
            p = '(.name "p")'
            return f"[(.ge, least {n} 15 {p} {numbers}), (.le, most {n} 15 {p} {numbers} {ways * self.more} {MOST + 1})]"

        many = len(self.parts)
        out += [
            "",
            "/-- The assertion. -/",
            f"def N : List ℕ := {self.numbers}",
            f"def assertion : RateCalls 31 7 {rule.qubits} := asks {quoted(self.name)} upTo {ends('N', many)}",
            "",
            "#guard assertion.text = [",
            f"  {f',{NEW}'.join(map(quoted, of.lines))}]",
            "",
            "/-! ## The derivation -/",
        ]
        facts = [f".answers 3 {[*LOOKUP]}", *(f".way {i} {ends(f'N{i}')}" for i in range(many))]
        facts += [".rate assertion.ends"]
        says = [answers(3, LOOKUP, "Lookup")]
        says += [
            ",  ".join(of.told(x, self._ends(k))) for x, k in zip(of.ways, self.parts, strict=True)
        ]
        says += [",  ".join(of.told(of.asks, of.ends))]
        out += [f"def fact{i} : RateCalls.Fact := {x}" for i, x in enumerate(facts, 1)]
        names = ", ".join(f"fact{i}" for i in range(1, len(facts) + 1))
        out += [f"#guard [{names}].map assertion.line = ["]
        out += [f"  {f',{NEW}'.join(map(quoted, says))}]", ""]
        fact = "assertion.fact roundReads lastReads comparison startZ R V"
        out += [
            f"theorem line1 (V : Values) : {fact} fact1 :=",
            "  RateCalls.H_decoder rfl lookup_table",
            "",
        ]
        for i in range(many):
            out += [
                f"theorem line{i + 2} (V : Values) (h : assertion.InRange V) : {fact} fact{i + 2} :=",
                f"  H_way_every on{i} (line1 V) numbers{i} h.1 (upTo_right h.2).1 ((upTo_right h.2).2.trans (by norm_num))",
                "",
            ]
        lines = "".join(f"List.forall_mem_cons.2 ⟨(line{i + 2} V h), " for i in range(many))
        last = many + 2
        out += [
            f"theorem line{last} (V : Values) (h : assertion.InRange V) : {fact} fact{last} :=",
            f"  H_ways_curve fine (comparison_small (by decide)) (cs := [{', '.join(f'(N{i}, {self.more})' for i in range(many))}])",
            f"    ({lines}List.forall_mem_nil _{'⟩' * many}) rfl (by decide +kernel) (upTo_right h.2).1 (by decide)",
            "",
            "/-- **The assertion**, from the last line -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  {plan}Ways.holds (by decide +kernel) (fun V h => gates_every (upTo_right h.2).1 (upTo_right h.2).2) (by simp) (fun V h => line{last} V h)",
            "",
        ]
        return "\n".join(out)

    @cached_property
    def lean(self) -> str:
        """The file, with all layers."""
        points, cross = [*self.points.values()], self.crossing
        rows = f",{NEW}".join(
            f"⟨{_pair(_decimal(x.p))}, {x.digits[0]}, {x.digits[1]}⟩" for x in points
        )
        lines = f",{NEW}".join(quoted(x.line) for x in points)
        below, above = cross.lean
        low, high, cuts = cross.numbers
        out = [
            "/-! ## The published values of p, and the pseudothreshold -/",
            f"def published : List Point := [{rows}]",
            "#guard published.map assertion.pointText = [",
            f"  {lines}]",
            "theorem at_published : ∀ x ∈ published, (assertion.atPoint x).Holds :=",
            f"  {self.name}.points rfl rfl rfl (by decide) (by decide +kernel)",
            "",
            f"#guard assertion.overText {below} = {quoted(cross.lines[0])}",
            f"#guard assertion.overText {above} = {quoted(cross.lines[1])}",
            f"theorem {cross.name} : (assertion.over {below}).Holds ∧ (assertion.over {above}).Holds :=",
            f"  {self.name}.crossing rfl rfl rfl (by decide) {low} {high} {CUTS} {cuts} (by decide +kernel)",
            "",
            "/-- **All layers**: the code, the program that is called, the program with its counter, the checks at the end, the noise, the decoder, the assertion, and what follows from it. -/",
            f"theorem layers : Code ∧ ShorRound ∧ {self.rule} ∧ FinalChecks ∧ usual.model.Promised ∧ Lookup ∧ assertion.Holds ∧",
            f"    (∀ x ∈ published, (assertion.atPoint x).Holds) ∧ (assertion.over {below}).Holds ∧ (assertion.over {above}).Holds :=",
            f"  ⟨code, shorRound, {PROVED[self.rule]}, finalChecks, gates_promised, lookup, {self.name}, at_published, {cross.name}⟩",
            "#print axioms layers",
            f"end LogicalQ.Noise.CatStates.{self.name}",
            "",
        ]
        return "\n".join([self.derived, *out])


def _event(e: Event, places: int, numbers: Sequence[int]) -> str:
    last = "none" if e.last is None else f"(some {e.last})"
    return f"event {places} {e.rounds} {[*e.zero]} {last} {[*numbers]}"


def _decimal(x: Fraction) -> str:
    digits, after = _pair(x)
    return f"{Decimal(digits).scaleb(-after):f}"


@dataclass(frozen=True)
class CatPoint(At):
    """The rate at a published p, with numbers as its ends. It is a line in the file of the curve."""

    of: CatCurve  # type: ignore[assignment]

    @cached_property
    def digits(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Both ends, rounded outward: whole numbers, and how many digits stand after the point."""
        low, high = self.of.low(self.p), self.of.high(self.p)
        after = next(k for k in range(400) if low * 10**k >= 10 ** (self.of.digits - 1))
        return (floor(low * 10**after), after), (ceil(high * 10**after), after)

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        low, high = (Fraction(x, 10**after) for x, after in self.digits)
        return low, high

    @property
    def how(self) -> str:
        return f"at p = {_decimal(self.p)}, from the theorem for all p ≤ {self.of.top}"

    @property
    def line(self) -> str:
        """``p = 0.001: 0.00166242 ≤ ℙ[ … ] ≤ 0.00166243``"""
        low, high = map(_printed, self.digits)
        return f"p = {_decimal(self.p)}: {low} ≤ {self.of.what} ≤ {high}"

    @property
    def spec(self) -> str:
        p, _, ends = self.line.partition(": ")
        return self.of.written(self.name, [p, f"{{ {ends} }}"])


CUTS = 10**4
"""The cuts of `CatCrossing.numbers` are whole numbers divided by this."""


@dataclass(frozen=True)
class CatCrossing(At):
    """The pseudothreshold: the p for which the rate is 2/3·p. It is between two neighbouring values of p."""

    of: CatCurve  # type: ignore[assignment]

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """The two values of p."""
        low, high = map(Fraction, self.of.beside)
        return low, high

    @property
    def how(self) -> str:
        return f"up to the lower p the rate is at most 2/3·p, and from the upper one to p = {self.of.top} at least"

    @property
    def lines(self) -> list[str]:
        below, above = self.of.beside
        return [
            f"0 ≤ p ≤ {below}: {self.of.what} ≤ 2/3·p",
            f"{above} ≤ p ≤ {self.of.top}: {self.of.what} ≥ 2/3·p",
        ]

    @property
    def spec(self) -> str:
        return self.of.written(self.name, self.lines)

    @property
    def lean(self) -> tuple[str, str]:  # type: ignore[override]
        """The two ranges, with the sign and 2/3."""
        below, above = (_pair(x) for x in self.of.beside)
        return f"(0, 0) {below} .le (2, 3)", f"{above} {_pair(self.of.top)} .ge (2, 3)"

    @cached_property
    def numbers(self) -> tuple[tuple[int, int], tuple[int, int], list[int]]:
        """A number between the lower end at the second p and 2/3·p, one between 2/3·p and the upper end at the first p, and cuts: between two of them, the smallest value of each
        factor of the lower end is enough for all larger p.
        """
        of, (below, above) = self.of, self.ends
        low, high = of.low(above), of.high(below)
        assert high <= below * 2 / 3 and low >= above * 2 / 3
        after = next(k for k in range(400) if low * 10**k >= 10**7)
        cuts, end = [CUTS // (of.places - 1)], int(Fraction(of.top) * CUTS)

        def enough(a: int, b: int) -> bool:
            p, q = Fraction(a, CUTS), Fraction(b, CUTS)
            terms = zip(of.numbers, range(MOST + 1))
            least = sum(x * (p / 15) ** k * (1 - q) ** (of.places - k) for x, k in terms)
            return least >= q * 2 / 3

        while cuts[-1] < end:
            cuts.append(next(b for b in range(end, cuts[-1], -1) if enough(cuts[-1], b)))
        return (floor(low * 10**after), after), (ceil(high * 10**after), after), cuts
