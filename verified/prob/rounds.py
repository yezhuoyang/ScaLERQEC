"""The derivation for a theorem with a loop of rounds and flipped results, with the rules of LogicalQ/StepsRounds.lean.

The kernel of Lean goes back through one round of the circuit, and it searches the graph of one round. `Search` has the names of the
theorems about this graph, and the numbers that came out; `verified/prob/bicycle_six.py` writes them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from math import comb

from scalerqec.claims.derived import Derivation
from scalerqec.claims.ends import Polynomial, plus, power, times
from scalerqec.claims.rates import Experiment
from scalerqec.claims.theorems import sum_of
from scalerqec.decoder_language import WrittenProgram
from scalerqec.language.expressions import Binary, Expression, Name, Number
from scalerqec.logicalq._noise_lean import row
from scalerqec.logicalq._noise_lean import text as quoted

CUBIC = 3
"""The groups for the lower end have sets of three errors."""


def half(size: int) -> int:
    """(2h − 1 choose h) for a set with 2h − 1 or 2h errors."""
    h = (size + 1) // 2
    return comb(2 * h - 1, h)


@dataclass(frozen=True)
class Search:
    """What the kernel has found in one round.

    Attributes:
        space: The namespace of the theorems, and `imports` the files.
        imports: The files.
        errors, checks, logical, rounds: The size of the graph, and how many rounds there are.
        degree: At most so many errors at a check.
        most: For so many errors the decoder has an answer.
        shortest: No set of errors of one round that no check sees, and that changes a logical operator, has fewer errors.
        classes: The kinds of sets that were counted, and `found` is how many there are of each kind.
        found: The numbers of the search.
        sizes: How many smallest sets with 0, 1, 2, … errors and flipped results all rounds have, at most.
        groups: How many groups of sets with three errors one round has, `threes` how many of them have three sets, and `lost` how many
            sets there are, without one for each group.
        threes, lost: See `groups`.
    """

    space: str
    imports: tuple[str, ...]
    errors: int
    checks: int
    logical: int
    rounds: int
    degree: int
    most: int
    shortest: int
    classes: tuple[tuple[int, bool], ...]
    found: tuple[int, ...]
    sizes: tuple[int, ...]
    groups: int
    threes: int
    lost: int

    @property
    def places(self) -> int:
        """At so many places an error or a flipped result can happen."""
        return self.rounds * (self.errors + self.checks)

    @cached_property
    def one(self) -> Polynomial:
        """The sum of ``(2h − 1 choose h)·p^h`` over all these smallest sets."""
        found: Polynomial = ()
        for size, many in enumerate(self.sizes):
            if many:
                found = plus(found, times((many * half(size),), power((0, 1), (size + 1) // 2)))
        return found

    @cached_property
    def first(self) -> Polynomial:
        """The same with one answer for each group."""
        smallest = next(x for x in self.sizes if x)
        less = (self.rounds * self.threes,)
        more = plus((15 * smallest,), times((18,), less))
        cubic, quartic = power((0, 1), CUBIC), power((0, 1), CUBIC + 1)
        return plus(plus(self.one, times(more, quartic)), times(less, cubic), -1)


class RoundsDerivation(Derivation):
    """A derivation that goes through one round."""

    imports = ("import LogicalQ.StepsRounds",)
    facts, about = "LayeredFact", "assertion found layered"
    flow, of_flow = "(.fact .flow)", "H_for"
    checked = "found.checked_rounds is_the_text rfl quiet rounds rfl begins goes_back gives_places"
    shown = "layered.text assertion found"

    def __init__(self, of: Experiment, decoder: WrittenProgram, search: Search) -> None:
        self.search = search
        self.imports = (*type(self).imports, *(f"import {x}" for x in search.imports))
        super().__init__(of, decoder)

    # The lines

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, and what ``z``, ``A(z)``, ``B``, ``Y`` and ``alone(Y)`` are."""
        return (
            "c = ⊥ if the decoder has no answer, and then E happens",
            f"z ranges over all sets with ∂z = 0, L(z) ≠ 0, |z| ≤ {2 * self.search.most}, and no smaller part like this",
            "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
            "B ≔ ∃ z, z' without a common place: |T ∩ z| ≥ |z|/2 ∧ |T ∩ z'| ≥ |z'|/2",
            "Y ranges over groups of sets of 3 errors in one round, with one ∂ and another L for each set of Y",
            "alone(Y) ≔ T is one set of Y (always the same one) and errors at other places, and with each set of Y in its stead, T has no set of another group",
        )

    def p(self, h: int) -> Expression:
        """``p³``"""
        return Binary("^", (Name(self.of.parameter), Number(h)))

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        assert not both
        s, name, space = self.search, self.name, self.search.space
        small, quarter = self.small
        t = s.most
        fewest = self.add(
            ".fewest",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_least {name}.program_fewest",
        )
        answers = self.add(
            ".answers",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_some {name}.program_answers (fun _ h => h)",
        )
        one = self.add(
            ".one",
            f"one round: errors on qubits flip no check, or at least 3. Sets that flip no check, and have no part like this: at most {', '.join(self._of_one())}",
            f"H_one {space}.relations {space}.counts",
        )
        total, counted = 0, []
        for size, many in enumerate(s.sizes):
            total += many
            if many:
                counted.append(f"{total} z with |z| ≤ {size}")
        every = self.add(
            ".all",
            f"all {s.rounds} rounds, with flipped results: at most {', '.join(counted)}",
            f"H_rounds (r := {s.degree}) (δ := {s.shortest}) (a := {space}.a) (c := {space}.e) {space}.graph (by decide +kernel) (by decide) {space}.sizes_right line{one}",
        )
        groups = self._groups_of_round()
        tie = self.add(
            ".tie",
            f"for every decoder, for each z: ℙ[ A(z) ] ≤ C(2h − 1, h)·{self.of.parameter}ʰ with h = ⌈|z|/2⌉",
            f"H_tie (e := assertion) {small}",
        )
        first, many_ = sum_of(s.first, self.of.parameter), sum_of(s.one, self.of.parameter)
        rate = self.rate(first)
        ties = []
        for h in range(1, t + 1):
            of = s.sizes[2 * h - 1] + s.sizes[2 * h]
            if of:
                ties.append(f"{of}·C({2 * h - 1}, {h})·{self.p(h)}")
        smallest = next(x for x in s.sizes if x)
        union = self.add(
            f"(.first {rate})",
            f"for every decoder: ℙ[ ∃ z, A(z) ] ≤ {' + '.join(ties)} + {smallest}·15·{self.p(4)} − {s.rounds * s.threes}·({self.p(3)} − 18·{self.p(4)}) = {first}",
            f"H_first {quarter} (by decide) (by decide) line{every} line{groups} line{tie} ({self._equal(rate, 'first_right', 'first', 'one')})",
        )
        rate = self.rate(many_)
        two = self.add(
            f"(.two {rate})",
            f"ℙ[B] ≤ (2·Σ C(2h − 1, h)·{self.of.parameter}ʰ)² ≤ {Binary('^', (Binary('·', (Number(2), many_)), Number(2)))}",
            f"H_two {quarter} line{every} ({self._equal(rate, 'one_right', 'one')})",
        )
        either = self.add(
            ".either",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ ¬E ∨ (∃ z, A(z)) ∨ B }}",
            f"H_either fitting low order line1 line{fewest} line{answers}",
        )
        many = comb(s.places, t + 1)
        most = Binary("·", (Number(many), self.p(t + 1)))
        rate = self.rate(most)
        rest = self.add(
            f"(.many {rate})",
            f"ℙ[ |T| > {t} ] ≤ C({s.places}, {t + 1})·{self.p(t + 1)} = {most}",
            f"H_many_places {small} (by\n      show ((Nat.choose {s.places} {t + 1} : ℕ) : ℝ) * found.rate V ^ {t + 1} = {rate}.at V\n      rw [{space}.choose9, rate_is]; unfold {rate}; values)",
        )
        end = self.rate(wanted)
        names = " ".join(self.rate(x) for x in (first, many_, most, wanted))
        return self.add(
            f"(.fact (.bound false .le {end}))",
            f"ℙ[E] ≤ {wanted}",
            f"H_upper fitting {small} line{union} line{two} line{either} line{rest} (by\n"
            f"      have h := {space}.upper_right h0 h1\n      rw [{space}.choose9] at h\n"
            f"      unfold {names}; values\n      unfold {space}.upper {space}.first {space}.one at h\n"
            "      exact h.imp (fun h => h.trans (le_of_eq (by ring))) fun h => (le_of_eq (by push_cast; ring)).trans (h.trans (le_of_eq (by ring))))",
        )

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for every decoder."""
        assert not both
        space, (small, _) = self.search.space, self.small
        groups, rate = self._groups_of_round(), self.rate(wanted)
        alone = self.add(
            f"(.alone {rate})",
            f"Σ (|Y| − 1)·ℙ[ alone(Y) ] ≥ {wanted}",
            f"H_alone {small} {space}.round {space}.lengths {space}.look (by\n"
            f"      have h := {space}.shares h0\n      rw [rate_is]\n"
            f"      have e : {rate}.at V = {space}.lower (V.number {quoted(self.of.parameter)}) := by unfold {rate} {space}.lower; values\n"
            "      rw [e]; exact h)",
        )
        return self.add(
            f"(.fact (.bound true .ge {rate}))",
            f"for every decoder: ℙ[E] ≥ {wanted}",
            f"H_lower fitting {small} line1 line{groups} line{alone}",
        )

    def _groups_of_round(self) -> int:
        s = self.search
        return self.add(
            ".groups",
            f"{s.rounds * s.groups} groups Y; Σ (|Y| − 1) = {s.rounds * s.lost}, and |Y| = 3 for {s.rounds * s.threes} of them",
            f"H_groups_search {s.space}.graph {s.space}.round {s.space}.threes {s.space}.lost",
        )

    def _of_one(self) -> Iterator[str]:
        s = self.search
        every = dict(zip(s.classes, s.found, strict=True))
        for size, flips in reversed(s.classes):
            if not flips:
                some = every.get((size, True))
                changed = "" if some is None else f" ({some} of them with L ≠ 0)"
                yield f"{every[size, False] or 'none'} with {size} errors{changed}"

    @property
    def small(self) -> tuple[str, str]:
        """The probability of an error is between 0 and 1, and between 0 and 1/4."""
        zero = "(by rw [rate_is]; exact h0)"
        return f"{zero} (by rw [rate_is]; linarith)", f"{zero} (by rw [rate_is]; exact h1)"

    def _equal(self, rate: str, theorem: str, *names: str) -> str:
        """A sum of BicycleSix/Numbers.lean is this number."""
        space = self.search.space
        inside = " ".join(f"{space}.{x}" for x in names)
        ring = "; ring" if len(names) > 1 else ""
        return f"by\n      rw [rate_is]\n      refine ({space}.{theorem} _).trans ?_\n      unfold {rate} {inside}; values{ring}"

    # The text for Lean

    @cached_property
    def turn(self) -> str:
        """What errors before and after one round flip, and the table of one round."""
        s, e = self.search, self.of
        n, m, detectors = s.errors, s.checks, e.errors.detectors
        width, first = detectors + s.logical, len(e.lines)
        flips = [x for (x,) in e.errors.flips]
        once = n + m

        def later(v: int) -> int:
            many = 1 << detectors
            return (v % many << m) % many | v >> detectors << detectors

        assert len(flips) == s.places == s.rounds * once
        assert all(flips[k] == later(flips[k - once]) for k in range(once, len(flips)))

        def pack(of: Sequence[int], first: int = 0) -> str:
            return hex(sum(v << (first + i) * width for i, v in enumerate(of)))

        before, results = flips[:n], flips[n:once]
        table = [f"⟨[({hex(v)}, .name {quoted(e.parameter)})], (1, 1)⟩" for v in flips[:once]]
        return "\n".join(
            [
                "/-- One round for the kernel: what errors before it and after it flip, and the table of its errors.  The kernel checks it (`checked`). -/",
                "def turn : Turn where",
                f"  width := {width}",
                f"  detectors := {detectors}",
                f"  qubits := {e.qubits}",
                f"  first := ⟨{first}, 0⟩",
                f"  window := {first}",
                f"  results := {m}",
                f"  shift := {m}",
                "  marks := 0",
                f"  start := ⟨{pack(before)}, 0x0, 0x0⟩",
                f"  next := ⟨{pack([*map(later, before)])}, 0x0, {pack(results, first)}⟩",
                f"  table := {row(table)}",
            ]
        )

    @property
    def data(self) -> list[str]:
        """The search in one round, the lines of a round, and those behind the loop."""
        s, space, e = self.search, self.search.space, self.of
        lines, every = self.measures, sum(len(part.lines) for part in e.noisy.lines)
        marks = [i for i, x in enumerate(lines) if x == "[]"]
        once = marks[1] - marks[0]
        first, behind = lines[:once], len(lines) - once * s.rounds
        assert first * s.rounds + lines[-behind:] == lines
        size = (every - behind) // s.rounds
        comma = ",\n    "
        return [
            "/-- One round, and what the kernel has found in its graph: `BicycleSix/` has the theorems. -/",
            "def layered : Layered where",
            f"  rounds := {s.rounds}",
            f"  errors := {s.errors}",
            f"  checks := {s.checks}",
            f"  values := {s.logical}",
            f"  col := {space}.col",
            f"  most := {s.most}",
            f"  classes := {space}.classes",
            f"  pieces := {space}.found",
            f"  sizes := {space}.sizes",
            f"  groups := {space}.groups",
            f"  threes := {s.rounds * s.threes}",
            f"  lost := {s.rounds * s.lost}",
            "",
            "/-- What the lines of one round measure, and those behind the loop. -/",
            f"def given_once : List (List ScalerCore.Clifford.Op) := [{comma.join(first)}]",
            f"def given_last : List (List ScalerCore.Clifford.Op) := [{comma.join(lines[-behind:])}]",
            "/-- The lines of one round, and those behind the loop. -/",
            f"def round_lines : List Noisy := (unroll assertion.circuit).take {size}",
            f"def last_lines : List Noisy := (unroll assertion.circuit).drop {s.rounds * size}",
            f"theorem rounds : unroll assertion.circuit = (List.replicate {s.rounds} round_lines).flatten ++ last_lines := rfl",
            "",
            self.turn,
            "",
        ]

    @property
    def places(self) -> str:
        """Those of all rounds."""
        return "single layered.list"

    @property
    def given(self) -> str:
        """What the lines measure: the same in each round."""
        return f"(List.replicate {self.search.rounds} given_once).flatten ++ given_last"

    @property
    def computed(self) -> list[str]:
        """What the kernel computes for the first line, step by step."""
        rounds, qubits = self.search.rounds, self.of.qubits
        of = "found.asked"
        return [
            "/-- The circuit is that of the text, with this noise. -/",
            "theorem is_the_text : found.same assertion = true := by decide +kernel",
            "/-- Without errors nothing is flipped. -/",
            "theorem quiet : found.quiet assertion = true := by decide +kernel",
            "def start : Start := (assertion.start []).getD []",
            "theorem begins : assertion.start [] = some start := by decide +kernel",
            "/-- **One round goes back to itself**, so all rounds do. -/",
            f"theorem goes_back : (turn.flow {of} ({qubits} + assertion.apart.length) start {rounds} given_once round_lines given_last last_lines found.operators).isSome = true := by",
            "  decide +kernel",
            "/-- The table of one round gives the places of all rounds. -/",
            f"theorem gives_places : placesOf (turn.tables {rounds}) ({of}.bits.length + {of}.parts.length) [(found.parameter, 1, 1, 1)] found.parts found.errors",
            "    found.most.1 found.most.2 found.places = true := by decide +kernel",
        ]

    @property
    def before(self) -> list[str]:
        """What stands before the lines."""
        p = quoted(self.of.parameter)
        return [
            "",
            "/-- The places of the theorem are those of `layered`. -/",
            "theorem fitting : layered.Fits found := layered.fits_iff (by decide +kernel)",
            "/-- The graph of the decoder has these errors and flipped results as its edges, in another order. -/",
            "theorem low : ∀ g ∈ found.graph, g.dets < 2 ^ layered.bits := by decide +kernel",
            "theorem order : (outputs found.graph layered.bits).Perm layered.list := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = V.number {p} := by",
            f"  show V.number {p} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


__all__ = ["RoundsDerivation", "Search", "half"]
