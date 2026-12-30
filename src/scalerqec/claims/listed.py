"""Both ends for a small code and a decoder that finds the fewest errors, such as two rounds of three qubits.

All sets of errors up to a size stand in the text for Lean, in rows with one syndrome each. The decoder has one answer for a row, and it promises
that this is what one of the smallest sets of the row flips. So for each row it is a matter of counting for how many of its sets the event happens.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from math import comb

from ..decoder_language import WrittenProgram
from ..language.expressions import Binary, Expression, Name, Number
from ..logicalq._noise_lean import row
from ..logicalq._noise_lean import text as quoted
from .alike import alike
from .counted import CountedDerivation
from .cycles import CyclesDerivation
from .derived import ONE, SIGNS, Derivation, _power, _times
from .fewest import FewestDerivation, _bits, _lines, _sum, _unequal, answered, finds, has
from .first import FirstDerivation, finds_first
from .no_more import NoMoreDerivation, sweeps
from .rates import Experiment
from .runs import NoRule, OtherEnd
from .shares import SharesDerivation

MANY = 1 << 12
"""So many sets of errors can stand in a text."""


@dataclass(frozen=True)
class Row:
    """The sets of errors with one syndrome.

    Attributes:
        syndrome: What the decoder gets.
        fewest: How many errors the smallest ones have.
        answers: What the smallest ones flip that the event compares.
        sets: All of them, up to a size: the number of errors, what they flip that the event compares, and the set as a number, whose bits are the errors.
    """

    syndrome: int
    fewest: int
    answers: tuple[int, ...]
    sets: tuple[tuple[int, int, int], ...]

    @property
    def lean(self) -> str:
        """The row in the text for Lean."""
        sets = _lines(f"({k}, {of}, {x})" for k, of, x in self.sets)
        return f"⟨{self.syndrome}, {self.fewest}, {row([*map(str, self.answers)])}, [{sets}]⟩"


class ListedDerivation(Derivation):
    """A derivation that has all sets of errors up to a size."""

    imports = ("import LogicalQ.StepsSets",)
    facts, about = "SetFact", "assertion found listed"
    flow, whole = "(.fewest (.fact .flow))", "(.fewest (.fact {}))"
    of_flow = "H_flow_fewest (S := listed.unseen) (V := V)"
    own = FewestDerivation.own
    shown = "EverySet.text assertion found"
    meanings = ("c = ⊥ if the decoder has no answer, and then E happens",)
    size = 0
    """The sets with at most so many errors are listed."""

    def _search(self) -> None:
        n = self.of.errors.count
        if 1 << n > MANY:
            raise NoRule(f"{n} places have too many sets of errors for a list")
        why = NoRule("")
        for size in [n] if "=" in dict(self.of.tree.ends) else range(1, n + 1):
            self.size, self.lines, self.rates = size, [], []
            for name in ("rows", "promised"):
                self.__dict__.pop(name, None)
            try:
                super()._search()
                return
            except NoRule as error:
                why = error
        raise why

    @cached_property
    def rows(self) -> tuple[Row, ...]:
        """The sets of errors, by their syndromes.

        Raises:
            NoRule: If the decoder does not promise an answer for each of them.
        """
        e, most = self.of, answered(self.decoder)
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(self.of.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        flips = [0]
        for (v,) in e.errors.flips:
            flips += [v ^ x for x in flips]
        by = defaultdict[int, list[tuple[int, int, int]]](list)
        for x, v in enumerate(flips):
            if x.bit_count() <= self.size:
                of, s = divmod(v, 1 << e.errors.detectors)
                by[s].append((x.bit_count(), of, x))
        found = []
        for s, sets in sorted(by.items()):
            fewest = min(sets)[0]
            if fewest > most:
                raise NoRule(
                    f"{self.name} promises an answer for at most {most} errors, and {fewest} errors have a ∂T that no smaller set has"
                )
            answers = sorted({of for k, of, _ in sets if k == fewest})
            found.append(Row(s, fewest, tuple(answers), tuple(sorted(sets))))
        return tuple(found)

    def _counted(self, happens: bool) -> list[int]:
        """For each number of errors, for how many sets the event happens (or not) for sure, with each answer that a row can have."""
        found = [0] * (self.size + 1)
        for x in self.rows:
            for k in range(self.size + 1):
                found[k] += min(
                    sum(j == k and self.of.happens(of, a) == happens for j, of, _ in x.sets)
                    for a in x.answers
                )
        return found

    def _rate(self, many: Sequence[int]) -> Expression:
        """``Σ mₖ·pᵏ·(1 − p)ⁿ⁻ᵏ``"""
        p, n = Name(self.of.parameter), self.of.errors.count
        terms = [
            _times(Number(m), _power(p, k), _power(Binary("−", (ONE, p)), n - k))
            for k, m in enumerate(many)
            if m
        ]
        return _sum(*terms) if len(terms) > 1 else terms[0] if terms else Number(0)

    @cached_property
    def small(self) -> str:
        """The probability of an error is between 0 and 1."""
        return "(by rw [rate_is]; exact h0) (by rw [rate_is]; linarith)"

    def _value(self, many: Sequence[int], of: Expression) -> str:
        """The sum is this number."""
        rate = self.rate(of)
        return (
            f"(by\n      show poly {self.of.errors.count} (found.rate V) (fun k => List.getD {[*many]} k 0) {self.size} = {rate}.at V\n"
            f"      rw [rate_is]; unfold {rate}; values; norm_num [poly, List.range_succ]; try ring)"
        )

    @cached_property
    def promised(self) -> tuple[int, int, list[int], list[int]]:
        """The lines about the sets and about the answer, and how many sets there are at least and at most."""
        name, n = self.name, self.of.errors.count
        low = self._counted(True)
        high = [comb(n, k) - x for k, x in enumerate(self._counted(False))]
        fewest = self.add(
            "(.fewest .fewest)",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_fewest (S := listed.unseen) (V := V) {name}.program_fewest",
        )
        answers = self.add(
            "(.fewest .answers)",
            f"∀ T, |T| ≤ {answered(self.decoder)}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := listed.unseen) (V := V) {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        some = ", ".join(
            f"{a if a == b else f'{a} to {b}'} with |T| = {k}"
            for k, (a, b) in enumerate(zip(low, high, strict=True))
            if b
        )
        every = self.size == n
        few = "" if every else f" with |T| ≤ {self.size}"
        table = self.add(
            f"(.table {low} {high})",
            f"for every c = L(C) of a smallest C with ∂C = ∂T: E holds for no T{few}{some and f' except {some}'}",
            "H_table (by decide +kernel) (by decide +kernel) (by decide +kernel)",
        )
        smallest = self.add(
            ".smallest",
            f"∀ T{'' if every else f', |T| ≤ {self.size}'}: {{ s = ∂T }} {name} {{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }}",
            f"H_conseq_smallest fitting line{fewest} line{answers} line{table}",
        )
        return table, smallest, low, high

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        table, smallest, low, high = self.promised
        if both and low != high:
            raise NoRule(
                f"for some ∂T there are two smallest sets with another L, so what {self.name} promises gives two ends, and no exact rate"
            )
        of, n, t = self._rate(high), self.of.errors.count, self.size
        rate, uses = self.rate(of), f"line1 line{table} line{smallest}"
        if t == n:
            line = self.add(
                self.whole.format(f"(.bound false .le {rate})"),
                f"ℙ[E] ≤ {of}",
                f"H_groups_most fitting rfl {self.small} {uses} {self._value(high, of)}",
            )
            return self._weaker(of, wanted, line, both, 1)
        few = self.add(
            f"(.few {rate})",
            f"ℙ[ E ∧ |T| ≤ {t} ] ≤ {of}",
            f"H_groups_few fitting {self.small} {uses} {self._value(high, of)}",
        )
        p = Name(self.of.parameter)
        rest = _times(Number(comb(n, t + 1)), _power(p, t + 1))
        r, whole = self.rate(rest), _sum(of, rest)
        many = self.add(
            f"(.many {r})",
            f"ℙ[ |T| > {t} ] ≤ C({n}, {t + 1})·{_power(p, t + 1)} = {rest}",
            f"H_sum_many fitting {self.small} (by\n      have c : Nat.choose {n} {t + 1} = {comb(n, t + 1)} := by decide +kernel\n"
            f"      show ((Nat.choose {n} {t + 1} : ℕ) : ℝ) * found.rate V ^ {t + 1} = {r}.at V\n      rw [c, rate_is]; unfold {r}; values; try ring)",
        )
        last = self.rate(whole)
        line = self.add(
            self.whole.format(f"(.bound false .le {last})"),
            f"ℙ[E] ≤ {whole}",
            f"H_union_many line{few} line{many} (by unfold {rate} {r} {last}; values)",
        )
        return self._weaker(whole, wanted, line, both, 1)

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for this decoder."""
        table, smallest, low, _ = self.promised
        of = self._rate(low)
        line = self.add(
            self.whole.format(f"(.bound false .{SIGNS['≥']} {self.rate(of)})"),
            f"ℙ[E] ≥ {of}",
            f"H_groups_least fitting {self.small} line1 line{table} line{smallest} {self._value(low, of)}",
        )
        return self._weaker(of, wanted, line, both, -1)

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the errors, and their sets."""
        e = self.of.errors
        edges = [
            f"⟨1, {row([*map(str, _bits(v % (1 << e.detectors)))])}, {row([*map(str, _bits(v >> e.detectors))])}⟩"
            for (v,) in e.flips
        ]
        p = f"V.number {quoted(self.of.parameter)}"
        which = (
            "All sets of errors"
            if self.size == e.count
            else f"The sets of at most {self.size} errors"
        )
        return [
            f"/-- {which}. A row has what the decoder gets, how many errors the smallest sets have, and what these flip that the event compares. Then the sets:",
            "the number of errors, what they flip that the event compares, and the places as the bits of a number. -/",
            "def listed : EverySet where",
            f"  graph := [\n    {_lines(edges)}]",
            f"  most := {answered(self.decoder)}",
            f"  size := {self.size}",
            f"  rows := [\n    {(',' + chr(10) + '    ').join(x.lean for x in self.rows)}]",
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : listed.unseen.fits found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p} := by",
            f"  show {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


def derivation(of: Experiment, decoder: WrittenProgram, every: bool = False) -> Derivation:
    """A derivation of the theorem, with the rules for what this decoder promises.

    Args:
        of: The theorem.
        decoder: The decoder for the graph of its errors.
        every: Whether the lower end has to be one for every decoder that reads the same bits.

    Raises:
        NoRule: If there is none.
    """
    try:
        return _derivation(of, decoder, every)
    except NoRule:
        if not finds(decoder) or (one := alike(of)) is None:
            raise
    try:
        return _derivation(one, decoder, every)
    except NoRule as why:
        raise type(why)(f"with {one.parameter} ≔ {one.means}: {why}") from None


def _derivation(of: Experiment, decoder: WrittenProgram, every: bool) -> Derivation:
    """The same without an attempt to put errors together."""
    if every:
        try:
            return Derivation(of, decoder, every=True)
        except NoRule:
            if sweeps(decoder):
                return NoMoreDerivation(of, decoder)
            if not finds(decoder):
                raise
            # the lower ends of these are for every decoder
            try:
                return FewestDerivation(of, decoder)
            except NoRule as why:
                try:
                    return CyclesDerivation(of, decoder)
                except NoRule:
                    raise why from None
    if not finds(decoder):
        weights = sorted({w for _, _, w in decoder.graph.edges})
        if decoder.written.matched and len(weights) > 1:
            raise NoRule(
                f"{decoder.name} finds the lightest errors, and there is only a rule for the fewest ones. They are the same if all errors "
                f"weigh the same, but here they weigh {weights[0]} to {weights[-1]}"
            )
        return (NoMoreDerivation if sweeps(decoder) else Derivation)(of, decoder)
    small, first = 1 << of.errors.count <= MANY, finds_first(decoder)
    exact = CountedDerivation.decides(of, decoder)
    ways: list[type[Derivation]] = [FirstDerivation] if small and first else [ListedDerivation]
    if exact:
        ways = [*ways[: small and first], CountedDerivation]
    else:
        # The first and the last of them know the small sets that no check sees. The others have one answer for each ∂T, if there are not too many.
        ways += [FewestDerivation, CountedDerivation, SharesDerivation, CyclesDerivation]
    other, reasons = None, list[NoRule]()
    for way in ways:
        try:
            made = way(of, decoder)
        except NoRule as why:
            reasons.append(why)
            continue
        if not (exact and isinstance(made, FirstDerivation) and made.odd is None):
            return made
        other = made  # it is enough that the answer is that of a smallest set, not of the first one
    if other:
        return other
    if small:
        raise reasons[0]
    raise next((x for x in reasons if isinstance(x, OtherEnd)), reasons[:2][-1])


__all__ = ["ListedDerivation", "Row", "derivation"]
