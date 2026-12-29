"""Both ends for a code with few checks and a decoder that finds the fewest errors, if smallest sets flip something else, such as on a torus.

The decoder gives one answer for all sets of errors with the same syndrome, and it is what one of the smallest of them flips. So Lean counts for each syndrome
and each k how many sets with k errors flip what a smallest one flips. If this is the largest class, at least the sets of all other classes are lost, and if it is the
smallest one, at most. This also says how many of all sets with k errors are lost.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from math import comb

import numpy as np

from ..language.expressions import Binary, Expression, Name, Number
from ..logicalq._noise_lean import row
from ..logicalq._noise_lean import text as quoted
from .counted import CountedDerivation, Names, names
from .derived import ONE, SIGNS, Derivation, _power, _times, says
from .fewest import _bits, _lines, _sum, answered, has
from .runs import NoRule

BITS = 1 << 27
"""Lean has one number for all sets with k errors. So many bits are not too many for all of them together."""


def classes(
    columns: list[int], checks: int, logical: int, size: int
) -> tuple[list[int], list[int]]:
    """For how many sets of 0, 1, …, `size` errors a decoder of a smallest set answers something else than they flip, at least and at most.

    Args:
        columns: The bits that each error flips: first those of the checks, then the `logical` ones.
        checks: How many bits are those of checks.
        logical: How many bits are those of logical operators.
        size: The sets have at most so many errors.
    """
    at = np.arange(1 << checks + logical)
    sets = np.zeros((size + 1, len(at)), np.int64)
    sets[0, 0] = 1
    for c in columns:
        sets[1:] += sets[:-1, at ^ c]
    seen = np.zeros(1 << checks, bool)
    smallest = np.zeros((1 << logical, 1 << checks), bool)
    low, high = list[int](), list[int]()
    for each in sets.reshape(size + 1, 1 << logical, 1 << checks):
        together = each.sum(0)
        smallest |= (each > 0) & ~seen
        seen |= together > 0
        lost = np.where(smallest, together - each, -1)
        high.append(int(lost.max(0)[seen].sum()))
        low.append(int(np.where(smallest, lost, together).min(0)[seen].sum()))
    return low, high


def _among(places: Sequence[int]) -> str:
    """``{0..7}``, or ``{1, 3}``, as Lean prints it."""
    first, last = places[0], places[-1]
    if first < last and [*places] == [*range(first, last + 1)]:
        return f"{{{first}..{last}}}"
    return f"{{{', '.join(map(str, places))}}}"


class SharesDerivation(CountedDerivation):
    """A derivation in which Lean counts for each syndrome the sets with few errors."""

    imports = ("import LogicalQ.StepsGiven",)
    facts, about = "ShareFact", "assertion found counts"
    flow, whole = "(.fewest (.fact .flow))", "(.fewest (.fact {}))"
    of_flow = "H_flow_fewest (S := counts.sets.unseen) (V := V)"
    shown = "ClassCounts.text assertion found"
    meanings = ("c = ⊥ if the decoder has no answer, and then E happens",)
    size = 0
    """The sets with at most so many errors are counted."""

    @cached_property
    def names(self) -> Names:
        """Short names for what the errors flip."""
        return names(self.columns, self.of.errors.detectors, len(self.of.parts))

    @staticmethod
    def _wide(n: int, size: int) -> int:
        """So many bits are enough for each number."""
        return max(comb(n, k) + 1 for k in range(size + 1)).bit_length() + 1

    @cached_property
    def largest(self) -> int:
        """The sets with at most so many errors are not too many.

        Raises:
            NoRule: If there are too many checks.
        """
        n, bits = len(self.columns), self.names.bits + len(self.of.parts)
        most = min(n, answered(self.decoder))
        if bits > 27:
            raise NoRule(f"{bits} bits that {n} errors flip are too many for one number")
        while most and (most + 1) * self._wide(n, most) << bits > BITS:
            most -= 1
        if not most:
            raise NoRule(f"{bits} bits that {n} errors flip are too many for one number")
        return most

    @cached_property
    def lost(self) -> tuple[list[int], list[int]]:
        """For so many sets of 0, 1, … errors the event happens, at least and at most."""
        return classes([*self.names.columns], self.names.bits, len(self.of.parts), self.largest)

    def _search(self) -> None:
        why = NoRule("")
        for size in range(1, self.largest + 1):
            self.size, self.lines, self.rates = size, [], []
            self.__dict__.pop("promised", None)
            try:
                Derivation._search(self)
            except NoRule as error:
                why = error
                continue
            return
        raise why

    @cached_property
    def small(self) -> str:
        """The probability of an error is between 0 and 1."""
        return "(by rw [rate_is]; exact h0) (by rw [rate_is]; linarith)"

    @cached_property
    def promised(self) -> int:
        """The line about the answer. The next one is about the sets."""
        name, n = self.name, len(self.columns)
        fewest = self.add(
            "(.fewest .fewest)",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_fewest (S := counts.sets.unseen) (V := V) {name}.program_fewest",
        )
        answers = self.add(
            "(.fewest .answers)",
            f"∀ T, |T| ≤ {answered(self.decoder)}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := counts.sets.unseen) (V := V) {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        every = self.size == n
        smallest = self.add(
            ".smallest",
            f"∀ T{'' if every else f', |T| ≤ {self.size}'}: {{ s = ∂T }} {name} {{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }}",
            f"H_conseq_shares fitting line{fewest} line{answers} (by decide)",
        )
        some = ", ".join(
            f"{a if a == b else f'{a} to {b}'} with |T| = {k}"
            for k, (a, b) in enumerate(zip(*self.lost, strict=True))
            if b and k <= self.size
        )
        self.add(
            ".counted",
            f"if all T with one ∂T have one answer c = L(C), for a smallest C: E holds for no T{'' if every else f' with |T| ≤ {self.size}'}{some and f' except {some}'}",
            "H_counted fitting low (by decide +kernel)",
        )
        return smallest

    def _polynomial(self, many: list[int]) -> Expression:
        """``Σ mₖ·pᵏ·(1 − p)ⁿ⁻ᵏ``"""
        p, n = Name(self.of.parameter), len(self.columns)
        terms = [
            _times(Number(m), _power(p, k), _power(Binary("−", (ONE, p)), n - k))
            for k, m in enumerate(many)
            if m
        ]
        return _sum(*terms) if len(terms) > 1 else terms[0] if terms else Number(0)

    def _value(self, many: list[int], of: Expression) -> str:
        """The sum is this number."""
        rate = self.rate(of)
        return (
            f"(by\n      show poly {len(self.columns)} (found.rate V) (fun k => List.getD {many} k 0) {self.size} = {rate}.at V\n"
            f"      rw [rate_is]; unfold {rate}; values; norm_num [poly, List.range_succ]; try ring)"
        )

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        if both:
            raise NoRule(f"what {self.name} promises gives two ends, and no exact rate")
        smallest, n, t = self.promised, len(self.columns), self.size
        high = self.lost[1][: t + 1]
        of = self._polynomial(high)
        rate = self.rate(of)
        few = self.add(
            f"(.few {rate})",
            f"ℙ[ E ∧ |T| ≤ {t} ] ≤ {of}",
            f"H_shares_few fitting low {self.small} line1 line{smallest} line{smallest + 1} {self._value(high, of)}",
        )
        p = Name(self.of.parameter)
        rest = _times(Number(comb(n, t + 1)), _power(p, t + 1))
        r, whole = self.rate(rest), _sum(of, rest)
        many = self.add(
            f"(.many {r})",
            f"ℙ[ |T| > {t} ] ≤ C({n}, {t + 1})·{_power(p, t + 1)} = {rest}",
            f"H_shares_many fitting {self.small} (by\n      have c : Nat.choose {n} {t + 1} = {comb(n, t + 1)} := by decide +kernel\n"
            f"      show ((Nat.choose {n} {t + 1} : ℕ) : ℝ) * found.rate V ^ {t + 1} = {r}.at V\n      rw [c, rate_is]; unfold {r}; values; try ring)",
        )
        last = self.rate(whole)
        line = self.add(
            self.whole.format(f"(.bound false .le {last})"),
            f"ℙ[E] ≤ {whole}",
            f"H_shares_union line{few} line{many} (by unfold {rate} {r} {last}; values)",
        )
        return self._weaker(whole, wanted, line, both, 1)

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for this decoder."""
        smallest = self.promised
        low = self.lost[0][: self.size + 1]
        of = self._polynomial(low)
        line = self.add(
            self.whole.format(f"(.bound false .{SIGNS['≥']} {self.rate(of)})"),
            f"ℙ[E] ≥ {of}",
            f"H_shares_least fitting low {self.small} line1 line{smallest} line{smallest + 1} {self._value(low, of)}",
        )
        return self._weaker(of, wanted, line, both, -1)

    @property
    def shared(self) -> dict[int, tuple[int, int]]:
        """For ``|T| = k``: how many of these sets the event happens for, at least and at most, for every decoder of a smallest set.

        Nothing if errors have several kinds or probabilities, or if the event never happens.
        """
        e, tree = self.of.errors, self.of.tree
        simple = len(tree.range) == 1 and str(tree.range[0]).startswith("0 ≤ ") and self.most < 1
        if e.errors != 1 or e.parts != 1 or e.shares or tree.on or not simple:
            return {}
        both = enumerate(zip(*self.lost, strict=True))
        return {k: (a, b) for k, (a, b) in both if b and k <= self.size}

    @property
    def able(self) -> str:
        """What ``T`` is here, as Lean prints it: which places can have an error, and how likely it is."""
        p, n = self.of.parameter, len(self.columns)
        places = self.of.kinds[1] if self.of.kinds else ()
        if len(set(places)) == n:
            return f"T ⊆ {_among(places)}, each qubit with probability {p}, independent"
        return f"T: {n} places, each with probability {p}, independent"

    def stated(self, k: int) -> list[str]:
        """The theorem about exactly `k` errors, as Lean prints it."""
        (a, b), m, tree = self.shared[k], comb(len(self.columns), k), self.of.tree
        head, bounds, known, _, *programs, _ = says(self)
        asks = f"ℙ[ {self.event} | |T| = {k} ]"
        p, answer, (got,) = self.of.parameter, tree.answer, tree.decoder.arguments
        return [
            head.replace(tree.name, f"{tree.name}Given{k}", 1),
            bounds.replace("0 ≤ ", "0 < ", 1),
            known,
            f"{{ {asks} = {a}/{m} }}" if a == b else f"{{ {a}/{m} ≤ {asks} ≤ {b}/{m} }}",
            f"  the value is the same for every such {p}",
            *programs,
            f"  T ≔ the places where {tree.noise} puts an error",
            f"{answer} ← D({got}), for {self.name} and every other decoder D with",
            f"  {answer} = L(C), where C is a smallest set of errors with ∂C = {got}",
        ]

    @property
    def after(self) -> list[str]:
        """The theorems about exactly so many errors."""
        if not self.shared:
            return []
        name, own, n, smallest = self.of.tree.name, self.name, len(self.columns), self.promised
        lines = [
            "",
            f"/-- Each place has at most one kind of error, always with the rate {self.of.parameter}, and {n} places have one. -/",
            "theorem kinds : assertion.noise.oneKind found.parameter (Placed.sites (placed assertion.resting (clean (unroll assertion.circuit)))) found.places.length = true := by decide +kernel",
            "-- What T is here",
            f"#guard assertion.placesGiven found.parameter = {quoted(self.able)}",
        ]
        for k, (a, b) in self.shared.items():
            this, m = f"{name}Given{k}", comb(n, k)
            text = ",\n  ".join(map(quoted, self.stated(k)))
            lines += [
                "",
                f"def given{k} : Given := {{ name := {quoted(this)}, errors := {k}, low := {a}, high := {b}, sets := {m} }}",
                f"#guard assertion.textGiven given{k} = [\n  {text}]",
                f"/-- **H-share**, for each decoder of a smallest set, from the lines {smallest} and {smallest + 1} -/",
                f"theorem {this} : assertion.HoldsGiven given{k} :=",
                f"  assertion.holds_given found counts given{k} checked Noise.Checked.fits {own}.program_sound {own}.program_sized (fun _ => rfl) rfl (by decide +kernel) (by decide) rfl",
                "    fitting low kinds (by decide +kernel) (by decide +kernel)",
                f"    (fun V h => line{smallest} V (range V h).1 (range V h).2) (fun V h => line{smallest + 1} V (range V h).1 (range V h).2)",
                f"#print axioms {this}",
            ]
        return lines

    def used(self, line: int) -> str:
        """How a rule uses a line about ``ℙ[E]``."""
        return Derivation.used(self, line)

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the errors, and for how many sets the event happens."""
        e, short, t, n = self.of.errors, self.names, self.size, len(self.columns)
        edges = [
            f"⟨1, {row([*map(str, _bits(v % (1 << e.detectors)))])}, {row([*map(str, _bits(v >> e.detectors))])}⟩"
            for v in self.columns
        ]
        p = f"V.number {quoted(self.of.parameter)}"
        low, high = (x[: t + 1] for x in self.lost)
        return [
            "/-- The errors in the order of their places, short names for what they flip, and these in an order that is quick for the kernel. If all sets with the same",
            f"syndrome get one answer, for so many sets of 0, 1, …, {t} errors it is not what they flip: at least `low` and at most `high`. -/",
            "def counts : ClassCounts where",
            "  sets := {",
            f"    graph := [\n    {_lines(edges)}]",
            f"    most := {answered(self.decoder)}",
            f"    names := {{ bits := {short.bits}, columns := {[*short.columns]}, up := {[*short.up]}, down := {[*short.down]} }}",
            "    quick := [], each := [] }",
            f"  order := {sorted(short.columns, reverse=True)}",
            f"  size := {t}",
            f"  wide := {self._wide(n, t)}",
            f"  low := {low}",
            f"  high := {high}",
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : counts.sets.unseen.fits found = true := by decide +kernel",
            "theorem low : counts.sets.low found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p} := by",
            f"  show {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


__all__ = ["SharesDerivation", "classes"]
