"""One theorem for all small p about a program without a decoder: how often a shot is kept, and the rate of an event in these shots.

A theorem of `kept.py` is about one value of p. Here p is free, 0 ≤ p ≤ p₀, and both ends of both numbers are formulas in p:

    P₀·k ≤ ℙ[ d = 0 ] ≤ P₀·K        f/K ≤ ℙ[ E | d = 0 ] ≤ F/k

P₀ is the probability that no error flips a bit of d or the event, a product of factors such as (1 − 2·p/3)¹⁰. The others are polynomials without negative numbers.
A published value of p is a short theorem from this one.

Two sums over all sets of bits are enough, one for d alone and one for d with the event as one more bit. Each of them gives the first numbers Nₖ of a probability
P₀·Σ Nₖ·pᵏ, see `share.py`. Their differences belong to the shots with d = 0 and the event. All of them are at least 0 and at most those for d alone, so one
last number K is enough for both upper ends. It comes from a third sum, at the largest p.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

from ...certify import _kept, _spectrum, _spectrum_curve
from .form import AtP, EveryP
from .kept import Kept
from .near import _each, _limits, _lines, _number, _proved, _rounded, _strings, _table, _tenths
from .share import _none, sum_text

Decimal = _spectrum_curve.Decimal
DIGITS = 8


class Formulas(EveryP):
    """Both ends of both numbers for every p: P₀·k and P₀·K, f/K and F/k."""

    @property
    def curve(self) -> _spectrum_curve.Curve:
        """The sum for d alone."""
        raise NotImplementedError

    @property
    def happens(self) -> tuple[Sequence[int], Sequence[int]]:
        """The numbers that belong to the shots with d = 0 and the event, for the lower end and for the upper one."""
        raise NotImplementedError

    @cached_property
    def polynomials(self) -> tuple[tuple[Decimal, ...], ...]:
        """k, K, f and F: the numbers for the powers of p, as (n, d) for n/10^d."""
        of = self.curve
        least, most = (
            [Fraction(n, of.unit**k) for k, n in enumerate([*some, of.last])]
            for some in self.happens
        )
        low = tuple(_spectrum_curve._rounded(x, 6, False) for x in least[:-1])
        return of.low, of.high, low, tuple(_spectrum_curve._rounded(x, 6, True) for x in most)

    @property
    def often(self) -> tuple[Fraction, Fraction]:
        """There is no number here."""
        raise ValueError(f"{self.name}: the ends are formulas in p")

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        k, K, f, F = map(sum_text, self.polynomials)
        return f"({f})/({K}) ≤ {self.what} ≤ ({F})/({k}) for all p ≤ {self.top}"

    @property
    def more(self) -> str:
        """The theorems for the published values of p."""
        return "\n".join(
            ["", "namespace LogicalQ.Stated", "open Noise"]
            + self.singles
            + ["end LogicalQ.Stated", ""]
        )

    @property
    def _says(self) -> tuple[str, str]:
        """The two parts of the text that are others for a published p."""
        raise NotImplementedError

    def _printed(self, zero: str) -> str:
        """Both ends as Lean prints them, if a shot counts when `zero` holds."""
        return "\n".join(
            [
                f"{{ P₀(p)·k(p) ≤ ℙ[ {zero} ] ≤ P₀(p)·K(p),",
                f"  f(p)/K(p) ≤ {self.what} ≤ F(p)/k(p) }}",
                f"  P₀(p) ≔ {_none(self.curve)}",
                *(
                    f"  {name}(p) ≔ {sum_text(x)}"
                    for name, x in zip("kKfF", self.polynomials, strict=True)
                ),
            ]
        )

    @property
    def _numbers_of_the_ends(self) -> list[str]:
        kinds = ", ".join(map(str, self.curve.kinds))
        return [
            "/-- How many places have an error with the probability a·p/b that flips something: `(a, b, how many)` -/",
            f"abbrev kinds : List (ℕ × ℕ × ℕ) := [{kinds}]",
            "/-- The numbers of the formulas. `(n, d)` is n/10ᵈ. -/",
            *(
                f"abbrev {name} : List (ℕ × ℕ) := {[*x]}"
                for name, x in zip("kKfF", self.polynomials, strict=True)
            ),
        ]


@dataclass(frozen=True)
class KeptAt(AtP):
    """A published value of p, with the ends that the formulas have there. It is a theorem in the file of the curve."""

    of: Formulas

    @cached_property
    def often(self) -> tuple[Fraction, Fraction]:
        """Both ends of the probability that a shot is kept, rounded outward."""
        curve, (k, K, _, _) = self.of.curve, self.of.polynomials
        return _rounded((curve.at(self.p, k), curve.at(self.p, K)), DIGITS)

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends of the rate of the shots that are kept, rounded outward."""
        k, K, f, F = (_value(x, self.p) for x in self.of.polynomials)
        return _rounded((f / K, F / k), DIGITS)

    zero = "d = 0"
    """When a shot counts"""

    @property
    def _says(self) -> list[str]:
        few, many, low, high = map(_tenths, (*self.often, *self.ends))
        return [
            f"{{ {few} ≤ ℙ[ {self.zero} ] ≤ {many},",
            f"  {low} ≤ {self.what} ≤ {high} }}",
        ]

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        text = self.of.spec.replace(f"theorem {self.of.name} ", f"theorem {self.name} ", 1)
        range_, ends = self.of._says
        return text.replace(f"{range_}\n", f"p = {self.p}\n", 1).replace(
            ends, "\n".join(self._says), 1
        )

    @property
    def rows(self) -> list[str]:
        """The theorem, and what Lean prints for it."""
        few, many, low, high = (_pair(x) for x in (*self.often, *self.ends))
        p, at = f"({self.p.numerator}, {self.p.denominator})", f"at_{self.name}"
        kernel = "(by decide +kernel)"
        return [
            "",
            f'def {at} := assertion.rateAt "{self.name}" "p" {p} {few} {many} {low} {high}',
            f"#guard {at}.text = {_strings(self.spec.splitlines())}",
            f"/-- **p = {self.p}**, from the formulas -/",
            f"theorem {self.name} : {at}.Holds := Experiment.holds_rate_at {self.of.name} curve rfl rfl rfl {kernel} {kernel}",
        ]


@dataclass(frozen=True)
class Rated(Formulas, Kept):
    """The assertion of `Kept` for all p up to the value `p`, which has to be 1/n.

    Attributes:
        published: The published values of p, by the names of their theorems.
        count: So many numbers of each formula are found. All others together are its last term.
    """

    published: dict[str, Fraction] = field(default_factory=dict, hash=False)
    count: int = _spectrum_curve.NUMBERS

    at_one = KeptAt

    # The numbers

    @cached_property
    def curves(self) -> tuple[_spectrum_curve.Curve, _spectrum_curve.Curve]:
        """The sums over all sets of bits: for d alone, and for d with the event."""
        if self.p.numerator != 1:
            raise ValueError(f"{self.name}: the largest p has to be 1/n")
        unit, shares = self.shares
        rows, bits, one = tuple(map(tuple, shares)), len(self.bits), unit // self.p.denominator
        first, second = (
            _spectrum_curve.kept_curve(_kept.Table(unit, n, rows), one, self.count, exact=True)
            for n in (bits, bits + 1)
        )
        return first, second

    @cached_property
    def curve(self) -> _spectrum_curve.Curve:
        """The sum for d alone. If some errors flip only the event, its numbers are changed, so that P₀ is the one of both sums."""
        first, second = self.curves
        same = first.units == second.units
        return first if same else _spectrum_curve.with_units(first, second.units)

    @cached_property
    def happens(self) -> tuple[list[int], list[int]]:
        """The numbers that belong to the shots with d = 0 and the event, twice, because there is no decoder."""
        some = [a - b for a, b in zip(self.curve.numbers, self.curves[1].numbers, strict=True)]
        return some, some

    ends = Formulas.often

    # The text

    @property
    def _says(self) -> tuple[str, str]:
        return f"0 ≤ p ≤ {self.p}", self._printed(KeptAt.zero)

    # The file for Lean

    _text = "rateText"

    @property
    def _rules(self) -> str:
        return "CurveRate" if self.curve == self.curves[0] else "CurveUnits"

    @property
    def _ends(self) -> tuple[str, str, str]:
        return (
            f'.num 0 0, .name "p", .div (.num 1 0) (.num {self.p.denominator} 0)',
            '(.ge, .div (.sums "p" f) (.sums "p" K)), (.le, .div (.sums "p" F) (.sums "p" k))',
            '(.ge, .curve "p" kinds k), (.le, .curve "p" kinds K)',
        )

    def _sums(self) -> list[str]:
        """The three sums, for Lean."""
        of = self.curve
        out = []
        steps = []
        for name, one in zip(("steps", "more"), self.curves, strict=True):
            parts = [f"{name}{k}" for k in range(1, len(one.parts) + 1)]
            out += [
                f"def {part} : List Noise.Spectrum.Step := {_lines([_spectrum.step_text(x) for x in some])}"
                for part, some in zip(parts, one.parts, strict=True)
            ]
            steps.append(parts)
        first, second = steps
        bits = _spectrum.BITS
        return [
            "/-! The sums over all sets of bits, one place after the other: for d alone, and for d with the event as one more bit -/",
            *out,
            "-- the value for d alone at the largest p, and the digits of both",
            f"sum_tables most {_spectrum.WIDTH} {bits} {bits} {' '.join(first)}",
            *(
                f"digit_tables {name} {one.width} {one.modulus} {one.digit} {' '.join(parts)}"
                for name, one, parts in zip(("alone", "both"), self.curves, steps, strict=True)
            ),
            "/-- The places of the circuit are sorted for these sums: they are dealt to two lists, once for each number. -/",
            *(
                f"def {name} : List ℕ := {_lines([str(x) for x in one.deals])}"
                for name, one in zip(("deals", "deals'"), self.curves, strict=True)
            ),
            "/-- The unit of the shares, the largest p, and how many places have each rate -/",
            f'def curve : Curved := ⟨"p", {of.unit}, {of.largest}, kinds, {[*of.units]}, shares⟩',
            f"theorem places : Noise.Spectrum.matched (Noise.Spectrum.cut {len(self.bits)} shares) ({_joined(first)}) deals = true := by decide +kernel",
            f"theorem places' : Noise.Spectrum.matched shares ({_joined(second)}) deals' = true := by decide +kernel",
        ]

    @property
    def _derivation(self) -> list[str]:
        (alone, both), of, happens = self.curves, self.curve, self.happens[0]
        kernel = "(by decide +kernel)"
        operator, sign = self.operator, "−" if self.minus else ""
        flow = (
            f"{{ any state }} {self._both} with errors T {{ d = ∂T, {operator} = {sign}(−1)^L(T) }}"
        )
        top = _tenths(Fraction(of.top[0], 10 ** of.top[1]))
        y = f"(p/{of.unit})" if of.unit > 1 else "p"
        named = [
            f"{name}₀, {name}₁, … = {', '.join(map(str, x))}, …"
            for name, x in (("N", of.numbers), ("A", happens))
        ]

        def digits(one: _spectrum_curve.Curve, places: str, name: str) -> str:
            return f"    (Noise.Spectrum.zeros_numbers (X := {one.unit * one.largest}) (t := {_spectrum.BITS}) (b := {one.digit}) {places} {kernel} {kernel} rfl {kernel} {name} {kernel})"

        rule, changes = "H_numbers (c := curve)", ""
        if of != alone:
            rule = f"H_numbers_changed (c := curve) (kinds := {[*alone.units]}) (T := {[*alone.numbers]}) (b := {of.digit})"
            changes = f"{kernel} "
        less = [a - b for a, b in zip(of.numbers, happens, strict=True)]
        assert less == [*both.numbers]
        ends = f"(top := ({of.top[0]}, {of.top[1]})) (line3 V) (line4 V) numbers (inside V h)"
        lines = [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (".decided", "∀ T: E ⇔ L(T) = 1", "H_decided rfl rfl rfl"),
            (
                f".numbers {[*of.numbers]} {happens}",
                f"ℙ[ ∂T = 0 ] = P₀(p)·Σ Nₖ·{y}ᵏ,  ℙ[ ∂T = 0, L(T) = 1 ] = P₀(p)·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  {',  '.join(named)}",
                "\n".join(
                    [
                        f"{rule} (U := {less}) shared",
                        digits(alone, "places", "alone"),
                        digits(both, "places'", "both"),
                        f"    {kernel} {kernel} {changes}{kernel} rfl {kernel}",
                    ]
                ),
            ),
            (
                f".top (.num {of.top[0]} {of.top[1]})",
                f"ℙ[ ∂T = 0 ] ≤ {top}  for p = {self.p}",
                f"H_most (c := curve) (q := ({of.top[0]}, {of.top[1]})) shared places rfl {kernel} most {kernel}",
            ),
            *(
                (f".{fact} ({end})", f"ℙ[ {what} ] {is_} {text}", f"{rule} {ends}")
                for fact, end, what, is_, text, rule in (
                    ("often .ge", '.curve "p" kinds k', "∂T = 0", "≥", "P₀(p)·k(p)", "H_often_low"),
                    ("often .le", '.curve "p" kinds K', "∂T = 0", "≤", "P₀(p)·K(p)", "H_often_high"),
                    ("given .ge", '.div (.sums "p" f) (.sums "p" K)', "L(T) = 1 | ∂T = 0", "≥", "f(p)/K(p)", "H_given_low"),
                    ("given .le", '.div (.sums "p" F) (.sums "p" k)', "L(T) = 1 | ∂T = 0", "≤", "F(p)/k(p)", "H_given_high"),
                )
            ),
        ]  # fmt: skip
        return [
            f"theorem numbers : curve.rates {[*of.numbers]} {happens} {of.last} ({of.top[0]}, {of.top[1]}) k K f F = true := by decide +kernel",
            "theorem inside (V : Values) (h : assertion.InRange V) : 0 ≤ V.number curve.x ∧ V.number curve.x ≤ 1 / curve.P := (Experiment.inside rfl V).1 h",
            *(f"def fact{i} : RateFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard assertion.keptText = {_strings(self._about)}",
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(len(lines)))}].map (·.text assertion curve) = {_strings([text for _, text, _ in lines])}",
            "",
            *_proved([(x, " V h" in x) for _, _, x in lines], "assertion found curve"),
        ]

    def _proof(self, unit: int, shares: list[list[tuple[int, int]]]) -> list[str]:
        return [
            f"/-- For each place of an error: what its errors flip, and their shares of p/{self.curve.unit}. -/",
            f"def shares : Shares := {_table(shares)}",
            f'theorem shared : found.shared assertion [("p", 1, 1, 1)] {_limits(shares, unit, self.p)} shares = true := by decide +kernel',
            *self._sums(),
            "",
            *self._derivation,
            f"/-- **{self.name}**, for every p, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            "  assertion.holds_rates found curve rfl same known shared Noise.Checked.fits rfl rfl (fun V h => by simpa using inside V h) (fun _ _ => rfl) (by simp) (fun V _ => line2 V)",
            f"    (fun V h => {_each('line5 V h', 'line6 V h')})",
            f"    (fun V h => {_each('line7 V h', 'line8 V h')})",
        ]


def _joined(parts: Sequence[str]) -> str:
    """``steps1 ++ (steps2 ++ (steps3))``"""
    return " ++ (".join(parts) + ")" * (len(parts) - 1)


def _value(numbers: Sequence[Decimal], p: Fraction) -> Fraction:
    return sum((Fraction(n, 10**d) * p**k for k, (n, d) in enumerate(numbers)), Fraction())


def _pair(x: Fraction) -> str:
    """The number as (n, d) for n/10^d"""
    n, d = _number(x).removeprefix("(.num ").removesuffix(")").split()
    return f"({n}, {d})"
