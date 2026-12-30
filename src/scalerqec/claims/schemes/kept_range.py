"""One theorem for all small p about the shots that are kept, with a decoder for the bits that are left.

`near.py` has this for one p (`NearKept`), and `curved.py` has a curve if every shot counts. Here only the shots count whose first bits of d are 0, and p is free,
0 ≤ p ≤ p₀. Both ends of both numbers are formulas in p, as in `rated.py`:

    P₀·k ≤ ℙ[ d₀ = 0 ] ≤ P₀·K        f/K ≤ ℙ[ c ≠ L | d₀ = 0 ] ≤ F/k

Few bits are left, so there are few cases, and a decoder close to a lightest set has only one answer in almost each of them, whatever p is. Lean checks this once
for all p′ that the weights can be for. After that no decoder is needed: the event is that L and the last bits of d have one of some values. One sum over all sets of
bits gives its numbers for every p, see `_spectrum_events.py`, and one more is for d₀ alone.

If two answers are possible for some bits, there are two events, one for each end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

import numpy as np

from ...certify import _kept, _spectrum, _spectrum_curve, _spectrum_events
from .curved import FEWER, Curved
from .near import _commas, _each, _lines, _proved, _strings, _tenths
from .rated import Formulas, KeptAt, _joined, _pair

LANE = 43
"""So many bits has a lane in the check of the answers."""


@dataclass(frozen=True)
class KeptRangeAt(KeptAt):
    """A published value of p, with the ends that the formulas have there. It is a theorem in the file of the curve."""

    of: KeptRange

    @property
    def zero(self) -> str:  # type: ignore[override]
        """When a shot counts."""
        return self.of.zero

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        text = self.of.spec.replace(f"theorem {self.of.name} ", f"theorem {self.name} ", 1)
        text = text.replace(f"0 ≤ p ≤ {self.of.top}\n", f"p = {self.p}\n", 1)
        return text.replace(self.of._says[0], "\n".join(self._says), 1)

    @property
    def claims(self) -> list[str]:
        """The statement for Lean."""
        return [f"Stated.at_{self.name}.HoldsForKeptRange Stated.assertion.range"]

    @property
    def rows(self) -> list[str]:
        """The theorem, and what Lean prints for it."""
        few, many, low, high = (_pair(x) for x in (*self.often, *self.ends))
        p, at = f"({self.p.numerator}, {self.p.denominator})", f"at_{self.name}"
        kernel = "(by decide +kernel)"
        return [
            "",
            f'def {at} := assertion.keptAt S.weighs {self.of.selected} "{self.name}" "p" {p} {few} {many} {low} {high}',
            f"#guard {at}.textAtKept assertion.range = {_strings([f'p = {self.p}', '{ any state }', *self._says])}",
            f"/-- **p = {self.p}**, from the formulas -/",
            f"theorem {self.name} : {at}.HoldsForKeptRange assertion.range := {self.of.name}.point curve rfl rfl rfl {kernel} {kernel}",
        ]


@dataclass(frozen=True)
class KeptRange(Formulas, Curved):
    """The assertion of `Curved` if a shot counts only when the first bits of d are 0, and with both ends of how often this is.

    The decoder gets all of d, and its edges are light among all sets with ∂C = d: it does not know that some shots don't count.

    Attributes:
        selected: How many of the first bits have to be 0.
        count: So many numbers of each formula are found. All others together are its last term.
    """

    selected: int = field(default=0, kw_only=True)
    count: int = field(default=_spectrum_curve.NUMBERS, kw_only=True)

    at_one = KeptRangeAt
    claim = "Stated.assertion.HoldsForKeptRange Stated.assertion.range"

    @property
    def zero(self) -> str:
        """``d[0..11] = 0``"""
        most = self.selected - 1
        return f"d[0..{most}] = 0" if most else "d[0] = 0"

    @property
    def what(self) -> str:
        """What both ends are about."""
        return f"ℙ[ c ≠ L | {self.zero} ]"

    @property
    def _side(self) -> list[int]:
        return self.side

    # What every decoder answers

    @property
    def left(self) -> int:
        """So many bits of d are left for the decoder."""
        return self.graph.detectors - self.selected

    def _pattern(self, word: int, answer: int) -> int:
        """The place in `sure` of these values of the last bits, and of this L."""
        place = {d: 2 << i for i, d in enumerate(self.side)}
        some = (d for i in range(self.left) if word >> i & 1 for d in [self.selected + i])
        return answer + sum(place.get(d, 0) for d in some)

    @cached_property
    def answers(self) -> list[int | None]:
        """For each value of the last bits, what every decoder answers, or `None` if two answers are possible."""
        return [
            next((a for a in (0, 1) if self.sure[self._pattern(word, a)]), None)
            for word in range(1 << self.left)
        ]

    @cached_property
    def failing(self) -> tuple[int, int]:
        """The values of the last bits and of L for which every decoder has another answer, and those for which one can have it, as the bits of two numbers."""
        size = 1 << self.left
        return tuple(  # type: ignore[return-value]
            sum(
                1 << (word + size * flipped)
                for word, a in enumerate(self.answers)
                for flipped in (0, 1)
                if (a is None and some) or a == 1 - flipped
            )
            for some in (False, True)
        )

    # The numbers

    @cached_property
    def alone(self) -> _spectrum_curve.Curve:
        """The sum over all sets of bits for the bits that have to be 0."""
        table = _kept.Table(self.den, self.selected, tuple(map(tuple, self.shares)))
        return _spectrum_curve.kept_curve(table, self.one, self.count, exact=True)

    @cached_property
    def events(self) -> list[_spectrum_events.Event]:
        """The sums for the events: one, or two if some answers are not sure."""
        table = _kept.Table(self.den, self.graph.detectors + 1, tuple(map(tuple, self.shares)))
        return [
            _spectrum_events.event_curve(table, self.selected, some, self.count)
            for some in dict.fromkeys(self.failing)
        ]

    @cached_property
    def curve(self) -> _spectrum_curve.Curve:
        """The sum for d₀ alone. Some errors flip only the event, so its numbers are changed: P₀ is the one of all sums."""
        return _spectrum_curve.with_units(self.alone, self.events[0].units)

    @property
    def happens(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The numbers of the events, for the lower end and for the upper one."""
        return self.events[0].numbers, self.events[-1].numbers

    # The text

    @property
    def _says(self) -> tuple[str, str]:
        return self._printed(self.zero), ""

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        return f"{super().spec}\nonly the shots with {self.zero} count"

    @property
    def _only(self) -> str:
        return f" if {self.zero}"

    _rules = "KeptRange"
    _text = "(assertion.textForKeptRange assertion.range)"

    @property
    def _first_of_all(self) -> list[str]:
        return self._numbers_of_the_ends

    @property
    def _ends(self) -> str:
        return '[(.ge, .div (.sums "p" f) (.sums "p" K)), (.le, .div (.sums "p" F) (.sums "p" k))]'

    def _whose(self, weighs: str) -> str:
        return f'.keptSets {weighs} {self.selected} [(.ge, .curve "p" kinds k), (.le, .curve "p" kinds K)]'

    # The sums, for Lean

    def _names(self, kind: str, index: int = 0) -> str:
        """The second event has its own names."""
        return kind + "'" * index

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        one, of, bits = self.alone, self.curve, _spectrum.BITS
        first, out = self._steps("steps", one.parts)
        out = [
            f"/-! The sums over all sets of bits, one place after the other: for {self.zero} alone, and for L and the other bits with it -/",
            *out,
            "-- the value for the first bits alone at the largest p, and the digits of all sums",
            f"sum_tables most {_spectrum.WIDTH} {bits} {bits} {' '.join(first)}",
            f"digit_tables alone {one.width} {one.modulus} {one.digit} {' '.join(first)}",
        ]
        deals = [("deals", one.deals)]
        places = [
            f"theorem places : Noise.Spectrum.matched (Noise.Spectrum.cut {self.selected} shares) ({_joined(first)}) deals = true := by decide +kernel"
        ]
        for i, event in enumerate(self.events):
            names, text = self._steps("event" if i == 0 else "other", event.parts)
            table, sum_, dealt = (self._names(x, i) for x in ("start", "both", "dealt"))
            out += [
                *text,
                f"def {table} : ℕ := {event.start:#x}",
                f"event_tables {sum_} {event.width} {event.modulus} {event.digit} {self.left + 1} {table} {' '.join(names)}",
            ]
            deals.append((dealt, event.deals))
            places.append(
                f"theorem {self._names('placed', i)} : Noise.Spectrum.matchedFrom {[*event.names]} shares ({_joined(names)}) {dealt} = true := by decide +kernel"
            )
        return (
            [],
            [
                f"/-- For each edge two whole numbers: for all p′ ≤ {self.top}, 2^16·ln((1 − P)/P) is between them, plus one μ ≥ 0 for all edges -/",
                f"def between : List (ℕ × ℕ) := {self.between}",
            ],
            [
                *out,
                "/-- The places of the circuit are sorted for these sums: they are dealt to two lists, once for each number. -/",
                *(
                    f"def {name} : List ℕ := {_lines([str(x) for x in some])}"
                    for name, some in deals
                ),
                "/-- The unit of the shares, the largest p, and how many places have each rate -/",
                f'def curve : Curved := ⟨"p", {of.unit}, {of.largest}, kinds, {[*of.units]}, shares⟩',
                *places,
            ],
        )

    @staticmethod
    def _steps(
        name: str, parts: tuple[tuple[_spectrum.Step, ...], ...]
    ) -> tuple[list[str], list[str]]:
        """The names of the parts, and their definitions."""
        names = [f"{name}{k}" for k in range(1, len(parts) + 1)]
        return names, [
            f"def {x} : List Noise.Spectrum.Step := {_lines([_spectrum.step_text(y) for y in some])}"
            for x, some in zip(names, parts, strict=True)
        ]

    def _numbers(self, index: int) -> tuple[str, str, str]:
        """The line with the first numbers for one of the events: the fact, its text, and its proof."""
        alone, of, event, kernel = self.alone, self.curve, self.events[index], "(by decide +kernel)"
        zero, happens = f"∂T{self.zero.removeprefix('d')}", [*event.numbers]
        y = f"(p/{of.unit})" if of.unit > 1 else "p"
        named = [
            f"{name}₀, {name}₁, … = {', '.join(map(str, x))}, …"
            for name, x in (("N", of.numbers), ("A", happens))
        ]
        names, _ = self._steps("event" if index == 0 else "other", event.parts)
        table, sum_, dealt, placed = (
            self._names(x, index) for x in ("start", "both", "dealt", "placed")
        )
        proof = [
            f"H_kept_numbers (c := curve) (first := {self.selected}) (r := {self.left + 1}) (kinds := {[*alone.units]}) (T := {[*alone.numbers]}) (b := {of.digit}) shared",
            f"    (Noise.Spectrum.zeros_numbers (X := {alone.unit * alone.largest}) (t := {_spectrum.BITS}) (b := {alone.digit}) places {kernel} {kernel} rfl {kernel} alone {kernel})",
            f"    (Noise.Spectrum.picked_numbers (J' := {event.renamed}) (σ := {[*event.names]}) (τ := {[*event.back]}) (kinds := {[*event.units]}) (b := {event.digit}) (steps := {_joined(names)}) (ms := {dealt}) (A := {table})",
            f"      {kernel} {placed} {kernel} {kernel} rfl {kernel} {kernel} {sum_} {kernel})",
            f"    rfl rfl {kernel} {kernel} {kernel} {kernel} rfl",
        ]
        return (
            f".numbers {event.patterns} {[*of.numbers]} {happens}",
            f"ℙ[ {zero} ] = P₀(p)·Σ Nₖ·{y}ᵏ,  ℙ[ {zero}, {self._fails(index)} ] = P₀(p)·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  {',  '.join(named)}",
            "\n".join(proof),
        )

    def _fails(self, index: int) -> str:
        """What happens in the shots that count."""
        two = len(self.events) > 1 and index == 0
        return "a(∂T) ≠ ?, L(T) ≠ a(∂T)" if two else "L(T) ≠ a(∂T)"

    # The derivation

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        of, first, (no, yes) = self.curve, self.selected, self.failing
        kernel, zero = "(by decide +kernel)", f"∂T{self.zero.removeprefix('d')}"
        of_s, top = zero.replace("∂T", "s"), _tenths(Fraction(of.top[0], 10 ** of.top[1]))
        own, made = self._own
        sums = [self._numbers(i) for i in range(len(self.events))]
        at = 5 + len(sums)  # the line with the upper end at the largest p
        ends = [
            f"(top := ({of.top[0]}, {of.top[1]})) (line{i} V) (line{at} V) {name} (inside V h)"
            for i, name in ((5, "rates"), (at - 1, self._names("rates", len(sums) - 1)))
        ]
        f_K, F_k = '.div (.sums "p" f) (.sums "p" K)', '.div (.sums "p" F) (.sums "p" k)'
        weak = f"{kernel} rfl small (by decide) shared rfl (by simpa using inside V h) (line2 V) (line4 V)"
        some = "" if no == yes else " if a(s) ≠ ?"
        lines = [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (".takes", f"for one p′, ∀ s with {of_s}: {{ s = d }} D {{ c = L(C) for a C ∈ near(s, p′) }}", "H_kept_range_class"),
            (".own", own, f"H_kept_range_own {made}"),
            (f".known {no} {yes}", f"∀ s with {of_s}, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s){some}",
                "H_kept_range_known settled rfl (by decide) fitted_most ranged rfl small (by decide) (fun _ _ => by norm_num [S, Rate.at])\n    (fun V' made => ⟨here V' made.2.1, made.2.2 \"p\" (by decide)⟩)"),
            *sums,
            (f".top (.num {of.top[0]} {of.top[1]})", f"ℙ[ {zero} ] ≤ {top}  for p = {self.top}", f"H_kept_top (c := curve) (q := ({of.top[0]}, {of.top[1]})) shared places rfl {kernel} most {kernel}"),
            ('.often .ge (.curve "p" kinds k)', f"ℙ[ {zero} ] ≥ P₀(p)·k(p)", f"H_kept_often_low {ends[0]}"),
            ('.often .le (.curve "p" kinds K)', f"ℙ[ {zero} ] ≤ P₀(p)·K(p)", f"H_kept_often_high {ends[0]}"),
            (f".given {no} .ge ({f_K})", f"ℙ[ {self._fails(0)} | {zero} ] ≥ f(p)/K(p)", f"H_kept_given_low {ends[0]}"),
            (f".given {yes} .le ({F_k})", f"ℙ[ {self._fails(1)} | {zero} ] ≤ F(p)/k(p)", f"H_kept_given_high {ends[1]}"),
            (f".bound .ge ({f_K})", f"ℙ[ E | {zero} ] ≥ f(p)/K(p)", f"H_kept_range_weaken_low {weak} (line{at + 3} V h)"),
            (f".bound .le ({F_k})", f"ℙ[ E | {zero} ] ≤ F(p)/k(p)", f"H_kept_range_weaken_high {weak} (line{at + 4} V h)"),
        ]  # fmt: skip
        last = f"assertion found S curve assertion.range {first}"
        proved = _proved([(x, " V h" in x) for _, _, x in lines], last)
        proved[6] = proved[6].replace("(V : Values)", "(V : Values) (fits : assertion.data.Fits V)")
        return [
            *self._priced,
            *(f"def fact{i} : KeptRangeFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard S.textForKeptRange assertion found assertion.range {first} {no} {yes} = {_strings([*about, *self._about, *self._answers])}",
            f"#guard [{', '.join(f'fact{i}' for i in range(1, len(lines) + 1))}].map (·.text assertion found curve {first} {no} {yes}) = {_strings([text for _, text, _ in lines])}",
            "",
            *self._made,
            "/-- **What the kernel has looked at**, for all p′ together: in the shots that count, the answer is that of the table. -/",
            f"theorem settled : Digits.settled {LANE} {FEWER} {self._near} {self.side} {self._graph} between (mustOf {self.side} {first} {self.graph.detectors} {no} {yes}) {self._checked[0]} {self._checked[1]} = true := by decide +kernel",
            *(
                f"theorem {self._names('rates', i)} : curve.rates {[*of.numbers]} {[*event.numbers]} {of.last} ({of.top[0]}, {of.top[1]}) k K f F = true := by decide +kernel"
                for i, event in enumerate(self.events)
            ),
            "theorem inside (V : Values) (h : assertion.InRange V) : 0 ≤ V.number curve.x ∧ V.number curve.x ≤ 1 / curve.P := (Experiment.inside rfl V).1 h",
            "",
            *proved,
            *self._last(first, at + 1, at + 5),
        ]

    def _last(self, first: int, often: int, bound: int) -> list[str]:
        """The theorem, from the two lines that begin at each of these numbers."""
        return [
            f"/-- **{self.name}**, for every p, from these lines, by Born's rule -/",
            f"theorem {self.name} : {self.claim.replace('Stated.', '')} :=",
            f"  assertion.holds_kept_range found S curve assertion.range {first} rfl rfl (by decide) (by simp) same known rfl ⟨rfl, rfl⟩ shared Noise.Checked.fits fitted_most",
            "    (fun V h => by simpa [S, curve] using inside V h) (fun _ _ => rfl) (fun V fits _ => line3 V fits)",
            f"    (fun V h => {_each(f'line{often} V h', f'line{often + 1} V h')})",
            f"    (fun V h => {_each(f'line{bound} V h', f'line{bound + 1} V h')}) right",
            "",
        ]

    @cached_property
    def _checked(self) -> tuple[list[int], list[int]]:
        """What the check of the answers counts: 0 for no pattern without a sure answer."""
        must = [
            self._pattern(word, a) for word, a in enumerate(self.answers) if a is not None
        ] * 2  # each stands there for L and for the other value
        other, not_sure = self.sure[np.arange(len(self.sure)) ^ 1], ~self.sure
        return tuple(  # type: ignore[return-value]
            [int(x[0]), int(x[must].sum())] for x in (other, not_sure)
        )

    @property
    def _answers(self) -> list[str]:
        """What a(s) is, as Lean prints it."""
        words = ["".join(str(w >> i & 1) for i in range(self.left)) for w in range(1 << self.left)]
        ones, zeros, open_ = (
            [w for w, a in zip(words, self.answers, strict=True) if a == x] for x in (1, 0, None)
        )
        first, last = self.selected, self.graph.detectors - 1
        bits = f"s[{first}]" if first == last else f"s[{first}..{last}]"
        if not self.left:
            return [f"a(s) ≔ {self.answers[0] if self.answers[0] is not None else '?'}"]
        if not ones:
            out = ["a(s) ≔ 0" + (" or ?" if open_ else "")]
        else:
            out = _commas(f"a(s) ≔ 1 if {bits} is one of ", ones).split("\n")
        if open_:
            out += _commas(f"a(s) ≔ ? if {bits} is one of ", open_).split("\n")
        return out + ["a(s) ≔ 0 otherwise"] * bool(ones and zeros)
