"""The exact rate for a code with few checks and a decoder that finds the fewest errors, such as a color code with perfect checks.

What a set of errors flips is a number with a bit for each check that errors can flip, without those that follow from others, and for each logical
qubit. For at most 18 bits Lean knows for each of these numbers how many errors a smallest set has. If the smallest sets with one syndrome all flip the same, then the errors decide whether the
event happens. Lean counts the sets of 0, 1, 2, … errors for which it does, all 2^31 for a code with 31 qubits, and the rate is a polynomial.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..decoder_language import WrittenProgram
from ..language.expressions import Binary, Expression, Name, Number
from ..logicalq._noise_lean import row
from ..logicalq._noise_lean import text as quoted
from .derived import ONE, Derivation, _power, _times, below, values
from .ends import ended, plus
from .fewest import _bits, _lines, _sum, _unequal, answered, has
from .rates import Experiment
from .runs import NoRule, OtherEnd

BITS = 1 << 27
"""Lean has one number for all sets of errors. So many bits are not too many for it."""


@dataclass(frozen=True)
class Counted:
    """For how many sets of errors a smallest set with the same syndrome flips something else.

    Attributes:
        most: A smallest set has at most so many errors.
        each: For so many sets of 0, 1, 2, … errors, each smallest set flips something else.
        one: The same for one of the smallest sets.
    """

    most: int
    each: tuple[int, ...]
    one: tuple[int, ...]


def count(columns: list[int], detectors: int, logical: int) -> Counted:
    """Count the sets. A column has the bits that an error flips: first those that the decoder gets, then the `logical` ones."""
    n, size = len(columns), 1 << detectors + logical
    at = np.arange(size)
    sets = np.zeros((n + 1, size), np.int64)
    sets[0, 0] = 1
    for c in columns:
        sets[1:] += sets[:-1, at ^ c]
    least = np.where(sets.any(0), (sets > 0).argmax(0), n + 1).reshape(1 << logical, -1)
    smallest = least.min(0)
    others = np.full_like(least, n + 1)
    for o in range(1, 1 << logical):
        others = np.minimum(others, least[np.arange(1 << logical) ^ o])
    there = smallest <= n
    each, one = (
        tuple(int(x) for x in sets[:, (which & there).ravel()].sum(1))
        for which in (others < least, others <= least)
    )
    return Counted(int(np.max(smallest[there])), each, one)


@dataclass(frozen=True)
class Names:
    """Short names for what errors flip.

    Attributes:
        bits: So many bits for the checks. The logical qubits come after them.
        columns: What each error flips.
        up: What each bit of a short name says about the bits that the decoder gets.
        down: For each bit that the decoder gets its short name, or 0 if it follows from others.
    """

    bits: int
    columns: tuple[int, ...]
    up: tuple[int, ...]
    down: tuple[int, ...]


def names(columns: list[int], detectors: int, logical: int) -> Names:
    """Leave out the checks that no error flips, and those that follow from others."""
    kept: list[int] = []
    basis: list[
        tuple[int, int]
    ] = []  # which errors a sum of checks flips, and which of the kept checks are in the sum
    follows = []
    for i in range(detectors):
        rest, of = sum((c >> i & 1) << j for j, c in enumerate(columns)), 0
        for b, which in basis:
            if rest ^ b < rest:
                rest, of = rest ^ b, of ^ which
        if rest:
            basis.append((rest, of | 1 << len(kept)))
            basis.sort(reverse=True)
            of = 1 << len(kept)
            kept.append(i)
        follows.append(of)
    bits = len(kept)
    up = [sum((of >> j & 1) << i for i, of in enumerate(follows)) for j in range(bits)]
    down = [1 << kept.index(i) if i in kept else 0 for i in range(detectors)]
    return Names(
        bits,
        tuple(
            sum((c >> i & 1) << j for j, i in enumerate(kept)) | c >> detectors << bits
            for c in columns
        ),
        (*up, *(1 << detectors + o for o in range(logical))),
        (*down, *(1 << bits + o for o in range(logical))),
    )


class CountedDerivation(Derivation):
    """A derivation in which Lean counts all sets of errors for which a smallest set flips something else."""

    imports = ("import LogicalQ.StepsExact",)
    facts, about = "ExactFact", "assertion found sets"
    flow, whole = "(.fewest (.fact .flow))", "(.fewest (.fact {}))"
    of_flow = "H_flow_fewest (S := sets.unseen) (V := V)"
    own = ("fewest", "lightest", "answers")
    shown = "AllSets.text assertion found sets"
    meanings: tuple[str, ...] = (
        "c = ⊥ if the decoder has no answer, and then E happens",
        "C ≔ a smallest set with ∂C = ∂T: |C| ≤ |T'| for each T' with ∂T' = ∂T",
    )

    @classmethod
    def decides(cls, of: Experiment, decoder: WrittenProgram) -> bool:
        """Whether the event is a matter of the errors alone, for every decoder that finds a smallest set."""
        known = cls.__new__(cls)
        known.of, known.decoder, known.name = of, decoder, decoder.name
        try:
            return known.unique
        except NoRule:
            return False

    @cached_property
    def columns(self) -> list[int]:
        """What each error flips.

        Raises:
            NoRule: If the noise or the event is of another kind, or if there are too many bits.
        """
        e = self.of
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(e.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        columns = [v for (v,) in e.errors.flips]
        return columns

    @cached_property
    def names(self) -> Names:
        """Short names for what the errors flip.

        Raises:
            NoRule: If they are too long.
        """
        found = names(self.columns, self.of.errors.detectors, len(self.of.parts))
        n, bits = len(self.columns), found.bits + len(self.of.parts)
        if n > 60 or (n + 2) * n << bits > BITS:
            raise NoRule(f"{bits} bits that {n} errors flip are too many for one number")
        return found

    @cached_property
    def sets(self) -> Counted:
        """How many sets of errors there are.

        Raises:
            NoRule: If the decoder does not promise an answer for each of them.
        """
        found, most = (
            count([*self.names.columns], self.names.bits, len(self.of.parts)),
            answered(self.decoder),
        )
        if found.most > most:
            raise NoRule(
                f"{self.name} promises an answer for at most {most} errors, and {found.most} errors have a ∂T that no smaller set has"
            )
        return found

    @cached_property
    def unique(self) -> bool:
        """Whether all smallest sets with the same syndrome flip the same."""
        return self.sets.each == self.sets.one

    @cached_property
    def promised(self) -> int:
        """The line that says for each T when E happens."""
        name, most = self.name, self.sets.most
        fewest = self.add(
            "(.fewest .fewest)",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_fewest (S := sets.unseen) (V := V) {name}.program_fewest",
        )
        answers = self.add(
            "(.fewest .answers)",
            f"∀ T, |T| ≤ {most}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := sets.unseen) (V := V) {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        if self.unique:
            sets = self.add(
                ".alone",
                f"∀ T: |C| ≤ {most}, and L(C) is the same for each such C",
                "H_unique fitting low short (by decide +kernel)",
            )
            return self.add(
                ".loses",
                f"∀ T: {{ s = ∂T }} {name} {{ E ⇔ L(C) ≠ L(T) }}",
                f"H_weaken_loses fitting low line1 line{fewest} line{answers} line{sets}",
            )
        sets = self.add(".short", f"∀ T: |C| ≤ {most}", "H_reaches fitting low short")
        return self.add(
            ".ties",
            f"∀ T: {{ s = ∂T }} {name} {{ E }} if L(C) ≠ L(T) for each such C, and {{ ¬E }} if for none",
            f"H_weaken_ties fitting low line1 line{fewest} line{answers} line{sets}",
        )

    def _rate(self, all_: bool) -> Expression:
        """``Σ mₖ·pᵏ·(1 − p)ⁿ⁻ᵏ``"""
        p, n = Name(self.of.parameter), len(self.columns)
        terms = [
            _times(Number(m), _power(p, k), _power(Binary("−", (ONE, p)), n - k))
            for k, m in enumerate(self.sets.each if all_ else self.sets.one)
            if m
        ]
        return _sum(*terms) if len(terms) > 1 else terms[0] if terms else Number(0)

    def _size(self, all_: bool, of: Expression) -> int:
        """How likely it is that a smallest set, or each one, flips something else."""
        rate, n = self.rate(of), len(self.columns)
        many = [*(self.sets.each if all_ else self.sets.one)]
        which = "" if self.unique else " for each C" if all_ else " for a C"
        return self.add(
            f"(.size {str(all_).lower()} {rate})",
            f"ℙ[ L(C) ≠ L(T){which} ] = {of}",
            f"H_sum_all fitting low short (by decide +kernel) (by\n"
            f"      show poly {n} (found.rate V) (fun k => List.getD {many} k 0) {n} = {rate}.at V\n"
            f"      rw [rate_is]; unfold {rate}; {values(of)}; norm_num [poly, List.range_succ]; try first | (generalize 1 - V.number {quoted(self.of.parameter)} = q; ring1) | ring1)",
        )

    def _exact(self, of: Expression) -> int:
        """``ℙ[E] = …``, if all smallest sets with the same syndrome flip the same."""
        promised = self.promised
        size = self._size(False, of)
        return self.add(
            f"(.exact {self.rate(of)})",
            "ℙ[E] = ℙ[ L(C) ≠ L(T) ]",
            f"H_promise_all line{promised} line{size}",
        )

    def _decided(self, value: Expression) -> int:
        if not self.unique:
            raise OtherEnd(
                f"for some ∂T there are two smallest sets with another L, so what {self.name} promises gives two ends, and no exact rate"
            )
        of = self._rate(False)
        if any(plus(self.poly(value), self.poly(of), -1)):
            raise OtherEnd(f"the rules give ℙ[E] = {of}, and this is not {value}")
        return self._exact(value)

    def _end(self, wanted: Expression, sign: int) -> int:
        """``ℙ[E] ≤ …`` or ``ℙ[E] ≥ …``"""
        all_ = sign == -1 and not self.unique
        of = self._rate(all_)
        gap = tuple(sign * x for x in plus(self.poly(wanted), self.poly(of), -1))
        a, b = (of, wanted) if sign == 1 else (wanted, of)
        how, fact, rule = ("≤", "le", "above") if sign == 1 else ("≥", "ge", "below")
        names = " ".join(dict.fromkeys((self.rate(a), self.rate(b))))
        proof = below(self.of, self.most, gap, f"unfold {names}; {values(a, b)}")
        if proof is None:
            raise OtherEnd(
                f"the rules give ℙ[E] {how if not self.unique else '='} {of}, and this does not prove {how} {wanted}"
            )
        if self.unique:
            line = self._line or self._exact(of)
            self._line, uses = line, f"H_all_{rule} ({proof}) line{line}"
        else:
            promised = self.promised
            uses = f"H_ties_{rule} ({proof}) line{promised} line{self._size(all_, of)}"
        return self.add(
            self.whole.format(f"(.bound false .{fact} {self.rate(wanted)})"),
            f"ℙ[E] {how} {ended(wanted)}",
            uses,
        )

    _line: int | None = None
    """The line with the exact rate, if it is already there."""

    def _above(self, wanted: Expression, both: bool) -> int:
        return self._end(wanted, 1)

    def _under(self, wanted: Expression, both: bool) -> int:
        return self._end(wanted, -1)

    def _every(self, line: int) -> bool:
        return False

    def used(self, line: int) -> str:
        """How a rule uses a line about ``ℙ[E]``."""
        exact = self.lines[line - 1].fact.startswith("(.exact")
        return f"line{line}.2" if exact else super().used(line)

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the errors, and for how many sets a smallest one flips something else."""
        e, sets, short = self.of.errors, self.sets, self.names
        edges = [
            f"⟨1, {row([*map(str, _bits(v % (1 << e.detectors)))])}, {row([*map(str, _bits(v >> e.detectors))])}⟩"
            for v in self.columns
        ]
        p = f"V.number {quoted(self.of.parameter)}"
        found = [
            "/-- The errors in the order of their places, short names for what they flip, and these in an order that is quick for the kernel. For so many sets",
            "of 0, 1, 2, … errors a smallest set with the same syndrome flips something else. -/",
            "def sets : AllSets where",
            f"  graph := [\n    {_lines(edges)}]",
            f"  most := {sets.most}",
            f"  names := {{ bits := {short.bits}, columns := {[*short.columns]}, up := {[*short.up]}, down := {[*short.down]} }}",
            f"  quick := {sorted(short.columns)}",
            f"  each := {[*sets.each]}",
        ]
        if not self.unique:
            found.append(f"  one := {[*sets.one]}")
        return [
            *found,
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : sets.unseen.fits found = true := by decide +kernel",
            "theorem low : sets.low found = true := by decide +kernel",
            "theorem short : sets.short found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p} := by",
            f"  show {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


__all__ = ["Counted", "CountedDerivation", "Names", "count", "names"]
