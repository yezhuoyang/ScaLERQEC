"""Both ends for a decoder that finds the fewest errors, for codes with many qubits, if half of a smallest set has happened or more.

A set ``z`` of errors with ``∂z = 0`` and ``L(z) ≠ 0`` is seen by no decoder. The kernel of Lean lists the small ones. If the event happens for few errors ``T``, at
least half of some ``z`` is in ``T``, and the answer is ``L(T ⊕ z)``. So for each ``z`` and each number of errors the sets ``T`` can be counted by hand: of those with
half of ``z`` one of ``T`` and ``T ⊕ z`` counts, and all of those with more than half.

If some of the smallest ``z`` have no error in common, few errors have half of at most one of them. So the halves also give a lower end, for every decoder.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from math import comb

from ..language.expressions import Binary, Expression, Name, Number
from ..language.reader import RAISED
from ..logicalq._noise_lean import text as quoted
from .derived import ONE, _power, _times
from .every import EveryDerivation
from .fewest import NODES, Unseen, _sum, _unequal, answered, has
from .runs import NoRule, OtherEnd

WIDE = 100
"""In the sum of the kernel, each size of the sets has so many bits."""


def halved(n: int, h: int, k: int) -> int:
    """So many sets of `k` of `n` errors have half of a set of ``2h`` errors, and count: one of ``T`` and ``T ⊕ z``."""
    return comb(2 * h, h) // 2 * comb(n - 2 * h, k - h) if h <= k else 0


def larger(n: int, h: int, k: int) -> int:
    """So many sets of `k` of `n` errors have more than half of a set of ``2h`` errors."""
    return sum(comb(2 * h, j) * comb(n - 2 * h, k - j) for j in range(h + 1, k + 1))


class Cycles(Unseen):
    """The sets ``z`` of errors with ``∂z = 0`` and ``L(z) ≠ 0`` that the search finds, up to twice as many errors as the decoder promises an answer for."""

    @cached_property
    def by_size(self) -> tuple[int, list[int]]:
        """Half of the smallest size, and how many sets have ``2·first``, ``2·first + 2``, … errors.

        Raises:
            NoRule: If there are none, or if a size is odd, or if there is room for two of them.
        """
        found = self.many
        if not found:
            raise NoRule(f"no set of {2 * self.most} errors flips the event and no check")
        if odd := [size for size in found if size % 2]:
            raise NoRule(
                f"{odd[0]} errors flip no check, but the event, and the rule is for even sizes"
            )
        first = min(found) // 2
        if self.most >= 2 * first:
            raise NoRule(
                f"{2 * first} errors flip no check, but the event, so {self.most} errors can have more than one of these sets"
            )
        return first, [found.get(2 * h, 0) for h in range(first, max(found) // 2 + 1)]

    @cached_property
    def apart(self) -> list[int]:
        """Some of the smallest sets, no two of them with an error in common. Each is a number, and its bits are the errors."""
        first, _ = self.by_size
        used, found = 0, list[int]()
        for z in sorted(z for *_, sets in self.rows for z in sets if z.bit_count() == 2 * first):
            if not used & z:
                used |= z
                found.append(z)
        return found

    @cached_property
    def counted(self) -> tuple[list[int], list[int]]:
        """For so many sets of 0, 1, … errors the event happens, at least and at most."""
        (first, many), n = self.by_size, self.count
        sizes = range(self.most + 1)
        return (
            [len(self.apart) * halved(n, first, k) for k in sizes],
            [
                sum(m * (halved(n, h, k) + larger(n, h, k)) for h, m in enumerate(many, first))
                for k in sizes
            ],
        )

    @property
    def pieces(self) -> list[tuple[int, int, list[int]]]:
        """Groups of first errors with not too many nodes: from, to, and the numbers of sets."""
        (first, many), groups, lo = self.by_size, list[tuple[int, int, list[int]]](), 0
        while lo < self.count:
            hi, nodes = lo + 1, self.rows[lo][1]
            while hi < self.count and nodes + self.rows[hi][1] <= NODES:
                nodes += self.rows[hi][1]
                hi += 1
            here = [
                sum(found[2 * h, True] for found, *_ in self.rows[lo:hi])
                for h in range(first, first + len(many))
            ]
            groups.append((lo, hi, here))
            lo = hi
        return groups

    @property
    def search(self) -> list[str]:
        """The search in Lean. The last theorems are `listed` and `counted`: these are all sets, and the numbers for each number of errors."""
        (first, many), n, D, k = self.by_size, self.count, self.detectors, 2 * self.most - 1
        (low, high), pieces = self.counted, self.pieces

        def number(found: Iterable[int]) -> str:
            """One number for the numbers of all sizes."""
            return " + ".join(
                f"2 ^ {WIDE * i} * {m}" if i else str(m) for i, m in enumerate(found) if m or not i
            )

        joined = f"part{pieces[0][0]}"
        for lo, *_ in pieces[1:]:
            joined = f"({joined}.join part{lo} (by decide))"
        kind = f"kindAt outs {D} {first} {len(many)}"
        return [
            *self.around,
            f"def kinds (y : ℕ) : ℕ := digitAt (2 ^ {WIDE}) ({kind} y)",
            "",
            "/-! The kernel of Lean looks at the errors, not at the decoder. Each line is about the sets with their first error at one of these places. -/",
            *(
                f"theorem part{lo} : Portion near errors {n} {k} kinds {lo} {hi} ({number(here)}) := .look fits light_near dets (by decide) (by decide +kernel)"
                for lo, hi, here in pieces
            ),
            "/-- The small sets that no check sees and that flip what the event compares, and for how many sets of 0, 1, … errors the event happens at least and at most -/",
            "def small : SmallSets where",
            "  graph := errors",
            f"  most := {self.most}",
            f"  first := {first}",
            f"  many := {many}",
            f"  sets := (closedSets near errors errors.length {k}).filter fun y => {kind} y != 0",
            f"  apart := {self.apart}",
            f"  low := {low}",
            f"  high := {high}",
            f"theorem listed : Cycles errors {self.most} {first} {many} small.sets :=",
            f"  .of_search outs_eq dets table (by decide) (by decide) (by decide) (B := 2 ^ {WIDE}) light_near (by decide) (by decide +kernel) (by decide +kernel) (Eq.trans {joined} (by decide +kernel))",
        ]


class CyclesDerivation(EveryDerivation):
    """A derivation that counts, for each small set that no check sees, the errors that have half of it or more."""

    facts, about = "CycleFact", "assertion found small"
    flow, whole = "(.fewest (.fact .flow))", "(.fewest (.fact {}))"
    of_flow = "H_flow_fewest (S := small.unseen) (V := V)"
    own = ("fewest", "lightest", "answers")
    checked = "Found.checked_of (by decide +kernel) (by decide +kernel) (by decide +kernel)"
    shown = "small.text assertion found"
    size = 0
    """The sets with at most so many errors are counted."""

    @cached_property
    def flips(self) -> tuple[int, ...]:
        """What the error at each place flips.

        Raises:
            NoRule: If the noise or the event is of another kind.
        """
        e = self.of
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(e.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        return tuple(x for (x,) in e.errors.flips)

    @property
    def found(self) -> Cycles:
        """The small sets that no check sees."""
        return self._found[self.size]

    @cached_property
    def _found(self) -> dict[int, Cycles]:
        return {}

    def _search(self) -> None:
        most = min(answered(self.decoder), len(self.flips) - 1)
        why = NoRule("the decoder promises an answer for one error only")
        for size in range(2, most + 1):
            self.size, self.lines, self.rates = size, [], []
            self._found[size] = Cycles(self.flips, self.of.errors.detectors, size)
            try:
                if size < most and not self.found.many:
                    continue  # half of the smallest sets is more than that
                _ = self.found.by_size
            except NoRule as error:  # more errors are no help
                raise why if isinstance(why, OtherEnd) else error from None
            try:
                super()._search()
            except NoRule as error:
                why = error
                continue
            return
        raise why

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, and what ``z``, ``A(z)`` and ``m(h, k)`` are."""
        n = self.found.count
        return (
            "c = ⊥ if the decoder has no answer, and then E happens",
            f"z ranges over a list of sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * self.size}",
            "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
            f"m(h, k) ≔ C(2h, h)/2·C({n} − 2h, k − h) + the sum of C(2h, j)·C({n} − 2h, k − j) over all j > h",
        )

    @cached_property
    def small(self) -> str:
        """The probability of an error is between 0 and 1."""
        return "(by rw [rate_is]; exact h0) (by rw [rate_is]; linarith)"

    @cached_property
    def p(self) -> Expression:
        """The probability of an error."""
        return Name(self.of.parameter)

    @property
    def one(self) -> str:
        """``pᵏ·(1 − p)⁷²⁻ᵏ``"""
        return f"{self.p}ᵏ·(1 − {self.p}){str(self.found.count).translate(RAISED)}⁻ᵏ"

    @staticmethod
    def _numbers(many: list[int]) -> str:
        """``120 for k = 3, 20700 for k = 4``"""
        return ", ".join(f"{m} for k = {k}" for k, m in enumerate(many) if m)

    def _polynomial(self, many: list[int]) -> Expression:
        """``Σ mₖ·pᵏ·(1 − p)ⁿ⁻ᵏ``"""
        terms = [
            _times(
                Number(m),
                _power(self.p, k),
                _power(Binary("−", (ONE, self.p)), len(self.flips) - k),
            )
            for k, m in enumerate(many)
            if m
        ]
        return _sum(*terms) if len(terms) > 1 else terms[0]

    def _value(self, many: list[int], of: Expression) -> str:
        """The sum is this number."""
        rate = self.rate(of)
        return (
            f"(by\n      show poly {len(self.flips)} (found.rate V) (fun k => List.getD {many} k 0) {self.size} = {rate}.at V\n"
            f"      rw [rate_is]; unfold {rate}; values; norm_num [poly, List.range_succ]; try ring)"
        )

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        if both:
            raise NoRule(f"what {self.name} promises gives two ends, and no exact rate")
        name, found, n, t = self.name, self.found, self.found.count, self.size
        first, many = found.by_size
        sizes = [(h, m) for h, m in enumerate(many, first) if m]
        fewest = self.add(
            "(.fewest .fewest)",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_fewest (S := small.unseen) (V := V) {name}.program_fewest",
        )
        answers = self.add(
            "(.fewest .answers)",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers (S := small.unseen) (V := V) {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        cycles = self.add(
            ".cycles",
            f"each S with ∂S = 0, L(S) ≠ 0 and |S| ≤ {2 * t} is one of these z together with errors that flip nothing: {', '.join(f'{m} with |z| = {2 * h}' for h, m in sizes)}",
            "H_search_cycles listed",
        )
        either = self.add(
            ".either",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ ¬E ∨ ∃ z, A(z) }}",
            f"H_fewest_cycles fitting (by decide +kernel) line1 line{fewest} line{answers} line{cycles}",
        )
        tie = self.add(
            ".tie",
            f"{self.every_one}, for each z with |z| = 2h, for each k: ℙ[ A(z) ∧ |T| = k ] ≤ m(h, k)·{self.one}",
            f"H_ties_cycles fitting {self.small} line{cycles}",
        )
        high = found.counted[1]
        parts = " + ".join(f"{m}·m({h}, k)" for h, m in sizes)
        upper = self.add(
            ".upper",
            f"for each k ≤ {t}: ℙ[ E ∧ |T| = k ] ≤ ({parts})·{self.one}, with {self._numbers(high)}",
            f"H_union_cycles counted line{cycles} line{either} line{tie}",
        )
        of = self._polynomial(high)
        rate = self.rate(of)
        few = self.add(
            f"(.few {rate})",
            f"ℙ[ E ∧ |T| ≤ {t} ] ≤ {of}",
            f"H_cycles_few line{upper} {self._value(high, of)}",
        )
        rest = _times(Number(comb(n, t + 1)), _power(self.p, t + 1))
        r, whole = self.rate(rest), _sum(of, rest)
        more = self.add(
            f"(.many {r})",
            f"ℙ[ |T| > {t} ] ≤ C({n}, {t + 1})·{_power(self.p, t + 1)} = {rest}",
            f"H_cycles_many fitting {self.small} (by\n      have c : Nat.choose {n} {t + 1} = {comb(n, t + 1)} := by decide +kernel\n"
            f"      show ((Nat.choose {n} {t + 1} : ℕ) : ℝ) * found.rate V ^ {t + 1} = {r}.at V\n      rw [c, rate_is]; unfold {r}; values; try ring)",
        )
        last = self.rate(whole)
        line = self.add(
            self.whole.format(f"(.bound false .le {last})"),
            f"ℙ[E] ≤ {whole}",
            f"H_cycles_union line{few} line{more} (by unfold {rate} {r} {last}; values)",
        )
        return self._weaker(whole, wanted, line, both, 1)

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for every decoder."""
        found, n, t = self.found, self.found.count, self.size
        h, m, low = found.by_size[0], len(found.apart), found.counted[0]
        apart = self.add(
            ".apart",
            f"{m} of the z with |z| = {2 * h} have no error in common, so T with |T| < {2 * h} has half of at most one of them",
            "H_search_apart fitting (by decide +kernel)",
        )
        lower = self.add(
            ".lower",
            f"{self.every_one}, for each k ≤ {t}: ℙ[ E ∧ |T| = k ] ≥ {m}·C({2 * h}, {h})/2·C({n - 2 * h}, k − {h})·{self.one}, with {self._numbers(low)}",
            f"H_twins_cycles fitting (by decide +kernel) counted {self.small} line1 line{apart}",
        )
        of = self._polynomial(low)
        line = self.add(
            self.whole.format(f"(.bound true .ge {self.rate(of)})"),
            f"{self.every_one}: ℙ[E] ≥ {of}",
            f"H_cycles_least line{lower} {self._value(low, of)}",
        )
        return self._weaker(of, wanted, line, both, -1)

    @property
    def imports(self) -> tuple[str, ...]:  # type: ignore[override]
        """The rules, and those for every such decoder if there is this theorem."""
        return (f"import LogicalQ.{'ForFewest' if self.every_ends else 'StepsCycles'}",)

    @property
    def every_by(self) -> tuple[str, str, str]:
        """From the small sets that no check sees."""
        return "assertion.holds_for_cycles", "small", "fitting counted (by decide +kernel)"

    @property
    def shared_by(self) -> tuple[str, str, tuple[int, ...]]:
        """From what the decoder promises, all small sets, and those with no error in common."""
        at = {line.fact: i for i, line in enumerate(self.lines, 1)}
        used = [
            at.get(x, 0) for x in ("(.fewest .fewest)", "(.fewest .answers)", ".cycles", ".apart")
        ]
        return (
            "assertion.holds_cycles found small",
            "fitting one_kind counted (by decide +kernel)",
            (*used,),
        )

    @property
    def shared(self) -> dict[int, tuple[int, int]]:
        """For ``|T| = k``: how many of these sets the event happens for, at least and at most, for every decoder of a smallest set.

        Nothing if errors have several kinds or probabilities, or if the theorem has one end only.
        """
        if not self.one_kind or not all(self.shared_by[2]):
            return {}
        return {k: (a, b) for k, (a, b) in enumerate(zip(*self.found.counted, strict=True)) if b}

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the search, and that its errors are those of the circuit."""
        p = f"V.number {quoted(self.of.parameter)}"
        return [
            *self.found.search,
            "",
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : small.unseen.fits found = true := by decide +kernel",
            "theorem counted : small.counts found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p} := by",
            f"  show {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


__all__ = ["Cycles", "CyclesDerivation", "halved", "larger"]
