"""One theorem for all small p: both ends of the rate of a memory as formulas in p, for every decoder that is close to a lightest set of edges.

A theorem of `near.py` is about one value of p, and so is every decoder in it, because its weights are for this p. Here both are free: 0 ≤ p ≤ p₀, and the
weights of a decoder are for any p′ with 0 < p′ ≤ p₀. The kernel counts once, for k = 0, 1, 2, … errors, in how many ways they flip each pattern of the detectors
that count for L. So the ends are sums of c·pᵏ·(1 − p)ⁿ⁻ᵏ, and a published value of p is one more line.

Why this works for all p′ together: ln((1 − P)/P) is ln(p₀/p′) plus a number that hardly changes. So of two sets the one with fewer edges gains if p′ gets
smaller, and what is lightest for every p′ can be read from two whole numbers for each edge.

If some places have more errors than p, as the measurements of SI1000 with 5·p, the form is `CurvedKinds`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Any, ClassVar

import numpy as np

from .form import AtP, EveryP
from .near import Near, _rate, _strings, _tenths, one_round, per_round

LOG = 1 << 16
"""The two whole numbers of an edge are about LOG·ln((1 − P)/P)."""
SPARE = 128
"""How exactly `Weighs.ranged` compares the odds of an edge for two values of p′."""
FEWER = 25
"""An edge more costs 2^FEWER in the tables, and all other differences together are less."""
FAR = 1 << 40


@dataclass(frozen=True)
class At(AtP):
    """A published value of p, with the ends that the curve has there. It is a theorem in the file of the curve."""

    of: Curved

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends for a shot, with eight digits."""
        low, high = (self.of.at(end, self.p) for end in self.of.series)
        ten = 10 ** (7 - math.floor(math.log10(low)))
        return Fraction(math.floor(low * ten), ten), Fraction(math.ceil(high * ten), ten)

    @cached_property
    def round_(self) -> tuple[Fraction, Fraction]:
        """Both ends for one round and one copy."""
        return one_round(*self.ends, self.of.rounds)

    @cached_property
    def printed(self) -> tuple[Fraction, Fraction]:
        """Both ends in the unit of the paper."""
        return self.ends if self.of.copies is None else per_round(self.round_, self.of.copies)

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        text = self.of.spec.replace(f"theorem {self.of.name} ", f"theorem {self.name} ", 1)
        text = text.replace(f"0 ≤ p ≤ {self.of.top}\n", f"p = {self.p}\n", 1)
        return text.replace(self.of._says[0], self._says, 1)

    @property
    def _says(self) -> str:
        return f"{{ {_tenths(self.low)} ≤ ℙ[ c ≠ L ] ≤ {_tenths(self.high)} }}"

    @property
    def claims(self) -> list[str]:
        """The statements for Lean."""
        out = [f"Stated.at_{self.name}.HoldsForRange Stated.assertion.range"]
        if self.of.copies is not None:
            out.append(f"Stated.InUnit{self.name}")
        return out

    @property
    def proofs(self) -> list[str]:
        """The names of the theorems."""
        return [f"Stated.{self.name}", f"Stated.unit_{self.name}"][: len(self.claims)]

    @property
    def rows(self) -> list[str]:
        """The theorem, and what Lean prints for it."""
        low, high = map(_pair, self.ends)
        of = f'(assertion.point "{self.name}" "p" ({self.p.numerator}, {self.p.denominator}) {low} {high})'
        name = f"at_{self.name}"
        lines = [
            "",
            f"def {name} := {of[1:-1]}",
            f"#guard {name}.textAt assertion.range = {_strings([f'p = {self.p}', '{ any state }', self._says])}",
            f"/-- **p = {self.p}**, from the curve -/",
            f"theorem {self.name} : {name}.HoldsForRange assertion.range := {self.of.name}{self.of._point}",
        ]
        if self.of.copies is None:
            return lines
        ends = " ".join(map(_fraction, (*self.ends, *self.printed)))
        less, more = map(_fraction, self.round_)
        return [
            *lines,
            "/-- The same in the unit of the paper -/",
            f"def InUnit{self.name} : Prop := PerRound {self.of.rounds} {self.of.copies} {ends}",
            f"theorem unit_{self.name} : InUnit{self.name} := perRound_between (less := {less}) (more := {more}) (by decide +kernel)",
        ]


@dataclass(frozen=True)
class Curved(EveryP, Near):
    """The assertion of `Near` for all p up to `top`. The value `p` is the one for which `Blossom` has its weights.

    Attributes:
        top: The largest p, and the largest p′.
        published: The published values of p, by the names of their theorems.
        terms: The kernel counts up to so many errors. More of them are a term of the upper end.
    """

    top: Fraction = Fraction(1, 200)
    published: dict[str, Fraction] = field(default_factory=dict, hash=False)
    terms: int = 6

    at_one: ClassVar[type[Any]] = At
    claim = "Stated.assertion.HoldsForRange Stated.assertion.range"

    @property
    def needs(self) -> Sequence[str]:
        """For the unit of the paper there is a module."""
        return () if self.copies is None else ("LogicalQ.PerRound",)

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        low, high = self.formulas
        return f"{low} ≤ ℙ[ c ≠ L ] ≤ {high} for all p ≤ {self.top}"

    @property
    def more(self) -> str:
        """The theorems for the published values of p."""
        return "\n".join(
            ["", "namespace LogicalQ.Stated", "open Noise"]
            + self.singles
            + ["end LogicalQ.Stated", ""]
        )

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return f"{super().decoders}, with the weights for one p′ ≤ {self.top}"

    # The two whole numbers of each edge

    @property
    def one(self) -> int:
        """The shares of the errors are whole numbers times p/one."""
        return self.unit // self.p.denominator

    @property
    def den(self) -> int:
        """The same shares for p = top are whole numbers divided by this."""
        den = self.one / self.top
        assert den.denominator == 1
        return int(den)

    @cached_property
    def full(self) -> int:
        """At each place there are at most full·p/one of errors. This is p, or more if a place has more."""
        return max(self.one, *(sum(k for _, k in row) for row in self.shares))

    @cached_property
    def between(self) -> list[tuple[int, int]]:
        """Of each edge, lo and hi: for all p′ ≤ top, LOG·ln((1 − P)/P) is between lo + μ and hi + μ, with one μ ≥ 0 for all edges."""
        out = []
        for i in range(len(self.edges)):
            some = [k for row in self.within if (k := sum(b for a, b in row if a >> i & 1))]
            once = sum(some)
            twice = (once * once - sum(k * k for k in some)) // 2
            square = (once * self.den - 2 * twice) ** 2
            z = max(0, (2 * twice * self.den**2 * SPARE + square - 1) // square - SPARE) / SPARE
            odd = math.prod(1 - Fraction(2 * k, self.den) for k in some)
            if (1 + odd) / (1 - odd) <= z:
                raise ValueError(
                    f"up to p = {self.top} an edge of the graph has no weight that is good enough: take a smaller `up_to`"
                )
            low = LOG * math.log(float((1 + odd) / (1 - odd)) - z)
            high = LOG * math.log(self.den / once + z)
            out.append((math.floor(low - 1e-6), math.ceil(high + 1e-6)))
        return out

    @property
    def _near(self) -> int:
        """`delta` in the same whole numbers"""
        return math.ceil(LOG * self.delta)

    # What the kernel counts

    @cached_property
    def side(self) -> list[int]:
        """The detectors that count for L. No edge has some of them and some of the others."""
        side = {d for at, flips, _ in self.edges if flips for d in at}
        while more := {d for at, _, _ in self.edges if side & {*at} for d in at} - side:
            side |= more
        return sorted(side)

    def _seen(self, v: int) -> int:
        """L, and then the detectors that count for it"""
        return (v >> self.graph.detectors & 1) | sum(
            (v >> d & 1) << i for i, d in enumerate(self.side, 1)
        )

    @cached_property
    def rows(self) -> list[tuple[int, dict[int, int]]]:
        """The places that flip some of these bits: the share of what flips none, and of each pattern."""
        out = []
        for row in self.shares:
            flips: dict[int, int] = {}
            for v, k in row:
                flips[self._seen(v)] = flips.get(self._seen(v), 0) + k
            none = self.full - sum(flips.values()) + flips.pop(0, 0)
            if flips:
                out.append((none, flips))
        return out

    @cached_property
    def sure(self) -> Any:
        """For each pattern of the bits, L first, whether every decoder has to give this L for these detectors."""
        index, place = np.arange(2 << len(self.side)), {d: 2 << i for i, d in enumerate(self.side)}

        def lightest(weights: list[int]) -> Any:
            table = np.full(len(index), FAR, dtype=np.int64)
            table[0] = 0
            for (at, flips, _), weight in zip(self.edges, weights):
                if {*at} <= place.keys():
                    table = np.minimum(
                        table, table[index ^ (sum(place[d] for d in at) | flips)] + weight
                    )
            return table

        few = lightest([(1 << FEWER) + hi for _, hi in self.between])
        other = lightest([lo for lo, _ in self.between])[index ^ 1]
        rest = few % (1 << FEWER)
        return (rest + self._near < other) & (few - rest <= few[index ^ 1])

    @cached_property
    def counts(self) -> tuple[list[int], list[int]]:
        """For k = 0, 1, …, `terms` errors, the weight of the patterns where every decoder is sure to give another L than the errors, and of those where it
        is not sure to give the same. One error at a place has the weight `full`.
        """
        index = np.arange(2 << len(self.side))
        # `tables` has each number up to a multiple of 2^64, and `nearly` has its first digits. Together they are the number.
        tables = np.zeros((self.terms + 1, len(index)), dtype=np.uint64)
        nearly = np.zeros(tables.shape)
        tables[0, 0] = nearly[0, 0] = 1
        for none, flips in self.rows:
            for k in range(self.terms, 0, -1):
                for table in (tables, nearly):
                    before, of = table[k - 1], table.dtype.type
                    new = before * of(none)
                    for v, share in flips.items():
                        new += before[index ^ v] * of(share)
                    table[k] += new

        def total(k: int, some: Any) -> int:
            about = int(nearly[k][some].sum())
            off = (int(tables[k][some].sum()) - about) % (1 << 64)
            return about + off - (off >> 63 << 64)

        n, all_ = len(self.rows), np.ones(len(index), dtype=bool)
        whole = [math.comb(n, k) * self.full**k for k in range(self.terms + 1)]
        if whole[-1] >> 100 or whole != [total(k, all_) for k in range(self.terms + 1)]:
            raise ValueError(f"{self.name}: the counts are too large for these tables")
        low, high = (
            [total(k, some) for k in range(self.terms + 1)]
            for some in (self.sure[index ^ 1], ~self.sure)
        )
        return low, high

    # Both ends

    @cached_property
    def series(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """The numbers c of both ends, from the first k on: c is a/10^d for a pair (a, d)."""
        if self.full > self.one:
            raise ValueError(
                "something in the circuit has an error with more than p: the form for this is CurvedKinds"
            )
        (low, high), first, n = self.counts, self.first, len(self.rows)
        lows = [Fraction(x, self.one**k) for k, x in enumerate(low)][first:]
        highs = [Fraction(x, self.one**k) for k, x in enumerate(high)][first:]
        most = self.terms + 1
        highs.append(math.comb(n, most) / (1 - self.top) ** (n - most))
        return [_digits(x, False) for x in lows], [_digits(x, True) for x in highs]

    @property
    def first(self) -> int:
        """So many errors are needed for the event."""
        return next(k for k, x in enumerate(self.counts[1]) if x)

    def at(self, end: list[tuple[int, int]], p: Fraction) -> Fraction:
        """The value of an end."""
        n = len(self.rows)
        return sum(
            (
                Fraction(a, 10**d) * p**k * (1 - p) ** (n - k)
                for k, (a, d) in enumerate(end, self.first)
            ),
            Fraction(0),
        )

    @property
    def low(self) -> Fraction:
        """The lower end."""
        raise ValueError(f"{self.name}: the ends are formulas in p")

    high = low

    # The text

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        text = super().spec.replace(f"p = {self.p}\n", f"0 ≤ p ≤ {self.top}\n", 1)
        last = text.rindex("\n")
        name = self._noise[0].replace("(p", "(p′", 1)
        return (
            text[:last]
            + f"\n  an edge weighs ln((1 − P)/P), where P is its probability under {name}, for one p′ with 0 < p′ ≤ {self.top}"
        )

    @property
    def formulas(self) -> tuple[str, str]:
        """Both ends as Lean prints them."""
        return tuple(self._formula(end) for end in self.series)  # type: ignore[return-value]

    def _formula(self, end: list[tuple[int, int]]) -> str:
        raised, n = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"), len(self.rows)
        return " + ".join(
            f"{_decimal(c)}·p{str(k).translate(raised)}·(1 − p){str(n - k).translate(raised)}"
            for k, c in enumerate(end, self.first)
        )

    @property
    def _says(self) -> tuple[str, str]:
        low, high = self.formulas
        return f"{{ a(p) ≤ ℙ[ c ≠ L ] ≤ b(p) }}\n  a(p) ≔ {low}\n  b(p) ≔ {high}", ""

    _rules = "RangeLines"
    _text = "(assertion.textForRange assertion.range)"

    @property
    def _most(self) -> Fraction:
        return self.top

    @property
    def _range(self) -> str:
        return f'[[.num 0 0, .name "p", {_rate(self.top)[1:-1]}]]'

    @property
    def _ends(self) -> str:
        return f"[(.ge, {self._series(0)}), (.le, {self._series(1)})]"

    def _series(self, which: int) -> str:
        return f'.series "p" {len(self.rows)} [{", ".join(f"({a}, {d})" for a, d in self.series[which])}] {self.first}'

    @property
    def _weight(self) -> int:
        """The kernel gives this weight to each place, if it counts errors for these ends."""
        return self.one

    @property
    def _limits(self) -> str:
        if self.top.numerator != 1:
            raise ValueError(f"{self.name}: the largest p has to be 1/b")
        return f"{self.one} {self._weight} 1 {self.top.denominator}"

    @property
    def _value(self) -> tuple[str, str]:
        top = f"{self.top.numerator} / {self.top.denominator}"
        return f'0 ≤ V.number "p" ∧ V.number "p" ≤ {top}', "⟨a, b⟩"

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        n, m = len(self.rows), self.terms
        lanes = max(43, max(math.comb(n, k) * self.full**k for k in range(m + 1)).bit_length() + 1)
        return (
            [],
            [
                f"/-- For each edge two whole numbers: for all p′ ≤ {self.top}, 2^16·ln((1 − P)/P) is between them, plus one μ ≥ 0 for all edges -/",
                f"def between : List (ℕ × ℕ) := {self.between}",
                "/-- The weight of all ways with 0, 1, 2, … errors for which every decoder has to give another value than L(T), and of those for which one can do this -/",
                f"def every : List ℕ := {self.counts[0]}",
                f"def some : List ℕ := {self.counts[1]}",
            ],
            [
                f"theorem counted : Digits.curves {lanes} {FEWER} {self._near} {m} {self.full} {self.graph.detectors} {n} {self.side} {self._graph} between shares every some = true := by decide +kernel"
            ],
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        ends = ("a(p)", "b(p)")
        lines = [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (".takes", "for one p′, ∀ s: { s = d } D { c = L(C) for a C ∈ near(s, p′) }", "H_range_class"),
            (".own", self._own[0], f"H_range_own {self._own[1]}"),
            (f".every ({self._series(0)})", f"ℙ[ L(C) ≠ L(T) for every p′ and every C ∈ near(∂T, p′) ] ≥ {ends[0]}", "H_range_every (both V h)"),
            (f".some ({self._series(1)})", f"ℙ[ L(C) ≠ L(T) for a p′ and a C ∈ near(∂T, p′) ] ≤ {ends[1]}", "H_range_some (both V h)"),
            (f".bound .ge ({self._series(0)})", f"ℙ[E] ≥ {ends[0]}", "H_range_weaken_every (by decide +kernel) rfl small (here V h) (line2 V) (line4 V h)"),
            (f".bound .le ({self._series(1)})", f"ℙ[E] ≤ {ends[1]}", "H_range_weaken_some (by decide +kernel) rfl small (here V h) (line2 V) (line5 V h)"),
        ]  # fmt: skip
        return [
            *self._priced,
            *(f"def fact{i} : RangeFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard S.textForRange assertion assertion.range = {_strings([*about, *self._about])}",
            f"#guard [{', '.join(f'fact{i}' for i in range(1, len(lines) + 1))}].map (·.text assertion found) = {_strings([text for _, text, _ in lines])}",
            "",
            *self._made,
            "/-- **What the kernel has counted**, for all these p together -/",
            "theorem both (V : Values) (h : assertion.InRange V) : fact4.Holds assertion found S assertion.range V ∧ fact5.Holds assertion found S assertion.range V :=",
            *self._both,
            "",
            *(
                x
                for i, (_, _, proof) in enumerate(lines, 1)
                for x in (
                    f"theorem line{i} (V : Values){'' if i < 3 else ' (fits : assertion.data.Fits V)' if i == 3 else ' (h : assertion.InRange V)'} : fact{i}.Holds assertion found S assertion.range V :=",
                    f"  {proof}",
                    "",
                )
            ),
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.HoldsForRange assertion.range :=",
            '  assertion.holds_range found S assertion.range rfl rfl same known shared Noise.Checked.fits fitted_most (fun V h => ⟨V.number "p", here V h⟩) (fun V fits _ => line3 V fits)',
            "    (fun V h => List.forall_mem_cons.2 ⟨line6 V h, List.forall_mem_cons.2 ⟨line7 V h, List.forall_mem_nil _⟩⟩) right",
            "",
        ]

    @property
    def _both(self) -> list[str]:
        """The proof of both lines about ℙ[ L(C) ≠ L(T) … ]."""
        return [
            f"  S.counted {len(self.rows)} counted rfl rfl fitted_most ranged rfl small rfl (by decide) (by decide) (by decide) (fun _ _ => by norm_num [S, Rate.at])",
            "    (fun V' made => ⟨here V' made.2.1, made.2.2 \"p\" (by decide)⟩) (here V h) (by decide +kernel) (by decide +kernel)",
        ]

    @property
    def _point(self) -> str:
        """How the theorem for one value of p follows from this one."""
        return ".point rfl rfl (by decide +kernel) (by decide +kernel)"

    # What a curve with a decoder has, also if only some shots count

    _ranged: ClassVar[str] = "by decide +kernel"
    """The proof of `between`"""

    @property
    def _priced(self) -> list[str]:
        """What the kernel has to know about the edges and the errors."""
        delta, one = _rate(self.delta), self.one
        a, b = self.top.numerator, self.top.denominator
        weighs = f"⟨{self._graph}, split, .near {delta}⟩"
        return [
            f"theorem ranged : Weighs.ranged {self.den} within ({LOG}) between = true := {self._ranged}",
            f"theorem fitted_most : Weighs.fits {weighs} {self.den} {self.graph.detectors} shares within = true := {self._fits}",
            "/-- What the kernel has to know about the edges and the errors. -/",
            f"def S : Priced := {{ weighs := {weighs}, δ := {delta}, names := names, L := {one}, m := {self._weight}, α := {a}, β := {b}, den := {self.den}, shares := shares }}",
        ]

    @property
    def _made(self) -> list[str]:
        """What the kernel has to know about the weights of `Blossom`, and about the value of p."""
        made = f"{self.p.numerator} / {self.p.denominator}"
        return [
            f"/-- The weights of `Blossom` are those for p′ = {self.p}. -/",
            f"noncomputable def made (V : Values) : Values := {{ V with number := fun _ => {made} }}",
            f"theorem whole (V : Values) : ({{ S with den := {self.unit} }} : Priced).Rounded assertion found (made V) ({self._unit[1]}) fine ({made}) where",
            "  fitted := ⟨within, fitted, sharp⟩",
            "  length := by decide +kernel",
            "  pos := by norm_num",
            "  dets := dets",
            f'  value := by have is : (made V).number "p" = {made} := rfl; simpa [S, names, Terms.Right] using is',
            "  low := by norm_num",
            "  high := by norm_num [S]",
            "  unit := by norm_num [S]",
            'theorem here (V : Values) (h : assertion.InRange V) : S.Value assertion V (V.number "p") where',
            "  value := by simp [S, names, Terms.Right]; rfl",
            "  low := (value V h).1",
            "  high := by have := (value V h).2; norm_num [S]; linarith",
            f"theorem small : ({self._graph}.all fun g => decide (g.obs < 2)) = true := by decide +kernel",
        ]

    @property
    def _own(self) -> tuple[str, str]:
        """The line that says that the decoder of the assertion is one of them, and its proof without the name of the rule."""
        up, down = self.tolerance
        return (
            "for one p′, ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s, p′) }",
            "(made V) (Experiment.made_at fits (by norm_num) rfl (by norm_num [Rate.at]) (by norm_num [Rate.at]))\n"
            f"    (H_decoder_near (S := {{ S with den := {self.unit} }}) lightest rfl close (whole V) (fun a h => lt_trans (by norm_num : {down} < {up}) (heavy a h)) (by norm_num [S, Rate.at, found]))",
        )

    @property
    def _about(self) -> list[str]:
        return [
            "C ≔ a set of edges; ∂C and L(C) are what its edges flip together",
            f"near(s, p′) ≔ the sets C with ∂C = s that are at most {self.delta} heavier than any other such set, with the weights for p′",
            f"p′ ≔ a value with 0 < p′ ≤ {self.top}",
        ]


def _digits(x: Fraction, up: bool, digits: int = 7) -> tuple[int, int]:
    """The number with so many digits, rounded down or up: a/10^d as (a, d)"""
    d = max(0, digits - 1 - math.floor(math.log10(x))) if x else 0
    a = math.ceil(x * 10**d) if up else math.floor(x * 10**d)
    while d and a % 10 == 0:
        a, d = a // 10, d - 1
    return a, d


def _decimal(c: tuple[int, int]) -> str:
    a, d = c
    return f"{str(a)[:-d]}.{str(a)[-d:]}" if d else str(a)


def _fraction(x: Fraction) -> str:
    return f"({x.numerator} / {x.denominator})"


def _pair(x: Fraction) -> str:
    """The number as (a, d) for a/10^d"""
    d = next(k for k in range(99) if 10**k % x.denominator == 0)
    return f"({x.numerator * 10**d // x.denominator}, {d})"
