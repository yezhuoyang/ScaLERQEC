"""The derivation for a theorem with a loop of rounds and flipped results, with the rules of LogicalQ/StepsRounds.lean.

The kernel of Lean goes back through one round of the circuit, and it searches the graph of one round. `Search` has the names of the
theorems about this graph, and the numbers that came out; `verified/prob/bicycle_six.py` writes them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import comb

from scalerqec.claims.derived import Derivation
from scalerqec.claims.ends import Places, Polynomial, plus, power, times
from scalerqec.claims.rates import Experiment
from scalerqec.claims.theorems import sum_of
from scalerqec.decoder_language import WrittenProgram
from scalerqec.language.expressions import Binary, Expression, Name, Number
from scalerqec.language.reader import RAISED
from scalerqec.logicalq._noise_lean import Writer, row
from scalerqec.logicalq._noise_lean import text as quoted
from scalerqec.logicalq._noise_outcomes import Share

CUBIC = 3
"""The groups for the lower end have sets of three errors."""


def half(size: int) -> int:
    """(2h − 1 choose h) for a set with 2h − 1 or 2h errors."""
    h = (size + 1) // 2
    return comb(2 * h - 1, h)


def lowest(a: Sequence[int], low: int, high: int, whole: int) -> int:
    """A lower end for ``a₀ + a₁·u + a₂·u² + …`` times a power of `whole`, if ``low ≤ whole·u ≤ high``: `lowest` in LogicalQ/Polys.lean."""
    found, power_ = 0, 1
    for x in reversed(a):
        power_ *= whole
        found = x * power_ + (low if found >= 0 else high) * found
    return found


def cuts(a: Sequence[int], low: int, high: int, whole: int) -> list[int]:
    """Where to cut the range from `low` to `high`, so that `lowest` shows for each part that the polynomial is not negative."""
    if lowest(a, low, high, whole) >= 0:
        return [low, high]
    if high - low < 2:
        raise ValueError(f"the polynomial is negative at {low}/{whole}, or almost")
    middle = (low + high) // 2
    return cuts(a, low, middle, whole)[:-1] + cuts(a, middle, high, whole)


def both(a: Sequence[int], b: Sequence[int], most: Fraction) -> tuple[int, list[int], list[int]]:
    """``D, cuts, more``: up to some point `a` is not negative, and from there on to `most` it is `b`."""
    whole = most.denominator << 24
    high = int(most * whole)
    first, last = 0, high
    while last - first > 1:  # from where on is `b` not negative?
        middle = (first + last) // 2
        if lowest(b, middle, middle, whole) >= 0:
            last = middle
        else:
            first = middle
    rest = cuts(b, last, high, whole) if last < high else [high]
    return whole, cuts(a, 0, last, whole), rest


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
        kinds: How many smallest sets all rounds have, at most: ``kinds[s][a]`` of them have `a` errors on qubits, with `s` steps from the
            first round with an error to the last one.
        families: For each kind of families of sets with three errors, how many there are in one round, and the numbers of `share` in
            LogicalQ/FarGroups.lean: first the number of sets.
        shares: An error on a qubit has the probability ``shares[0]·u``, and a flipped result ``shares[1]·u``, for ``u = p/parts``.
        parts: See `shares`.
        scale: All this is for ``u ≤ 1/scale``.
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
    kinds: tuple[tuple[int, ...], ...]
    families: tuple[tuple[int, tuple[int, ...]], ...]
    shares: tuple[int, int] = (1, 1)
    parts: int = 1
    scale: int = 4

    @property
    def places(self) -> int:
        """At so many places an error or a flipped result can happen."""
        return self.rounds * (self.errors + self.checks)

    @property
    def groups(self) -> int:
        """How many families one round has."""
        return sum(many for many, _ in self.families)

    @property
    def threes(self) -> int:
        """How many families of all rounds have three sets."""
        return self.rounds * sum(many for many, (size, *_) in self.families if size == 3)

    @property
    def lost(self) -> int:
        """How many sets the families of all rounds have, without one for each family."""
        return self.rounds * sum(many * (size - 1) for many, (size, *_) in self.families)

    @property
    def alike(self) -> bool:
        """Whether an error on a qubit and a flipped result have the same probability."""
        return self.shares[0] == self.shares[1]

    # The same numbers as in LogicalQ/RoundPrices.lean

    def mixed(self, a: int, b: int, k: int) -> int:
        """So often ``u^k`` is in the sum over all choices of `k` out of `a` errors and `b` flipped results."""
        x, y = self.shares
        return sum(comb(a, i) * comb(b, k - i) * x**i * y ** (k - i) for i in range(k + 1))

    def cost(self, a: int, b: int) -> int:
        """The number before ``u^h`` in the bound for ``A(z)``, if `z` has `a` errors and `b` flipped results."""
        h = (a + b + 1) // 2
        same = b == 0 or self.alike
        return half(a + b) * self.shares[0] ** h if same else self.mixed(a, b, h)

    def top(self, a: int, s: int) -> int:
        """The largest cost for `a` errors over `s` steps, for all numbers of flipped results that are possible."""
        if not s:
            return self.cost(a, 0)
        least, found = 3 * s, 0
        for b in range(least, 2 * self.most - a + 1):
            by = self.scale ** ((a + b + 1) // 2 - (a + least + 1) // 2)
            found = max(found, -(-self.cost(a, b) // by))
        return found

    @cached_property
    def costs(self) -> tuple[int, ...]:
        """The sum of the costs of all sets with ``h = ⌈|z|/2⌉``."""
        found = [0] * (self.most + 1)
        for s, row_ in enumerate(self.kinds):
            for a, many in enumerate(row_):
                if many:
                    found[(a + 3 * s + 1) // 2] += many * self.top(a, s)
        return tuple(found)

    @property
    def tail(self) -> int:
        """So often ``u^(t + 1)`` is in the sum over all choices of ``t + 1`` places."""
        k = self.most + 1
        if self.alike:
            return comb(self.places, k) * self.shares[0] ** k
        return self.mixed(self.rounds * self.errors, self.rounds * self.checks, k)

    @cached_property
    def first(self) -> tuple[int, ...]:
        """The sum of the costs, with one answer for each family."""
        x, found = self.shares[0], [*self.costs]
        found[CUBIC] -= self.threes * x**CUBIC
        found[CUBIC + 1] += (15 * self.kinds[0][6] + 18 * self.threes) * x ** (CUBIC + 1)
        return tuple(found)

    @cached_property
    def alone(self) -> Polynomial:
        """The sum over all families for the lower end."""
        x, every = self.shares[0], (self.rounds - 1) * sum(m * k[0] for m, k in self.families)
        found: Polynomial = (Fraction(0),)
        for many, (size, a, b, c) in self.families:
            part = times(power((0, x), CUBIC), power((1, -x), 3 * size - 3))
            part = times(part, (1, -a * x, -b * x**2, -(c + every) * x**3))
            found = plus(found, part, self.rounds * many * (size - 1))
        return found

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """How many smallest sets with 0, 1, 2, … errors and flipped results there are, at most, if each step has just three of these results."""
        return tuple(
            sum(self.kinds[s][n - 3 * s] for s in range(n // 3 + 1))
            for n in range(2 * self.most + 1)
        )

    def of(self, a: Sequence[int]) -> Polynomial:
        """A polynomial in ``u = p/parts`` as one in `p`."""
        return tuple(Fraction(x, self.parts**k) for k, x in enumerate(a))

    def whole(self, a: Polynomial) -> list[int]:
        """The other way: it has to have whole numbers then."""
        found = [x * self.parts**k for k, x in enumerate(map(Fraction, a))]
        if any(x.denominator > 1 for x in found):
            raise ValueError(f"as a polynomial in p/{self.parts} this needs whole numbers")
        return [int(x) for x in found]


class RoundsDerivation(Derivation):
    """A derivation that goes through one round."""

    imports = ("import LogicalQ.StepsRounds",)
    facts, about = "LayeredFact", "assertion found layered"
    flow, of_flow = "(.fact .flow)", "H_for"
    checked = "found.checked_rounds is_the_text quiet rounds rfl begins goes_back gives_places"
    shown = "layered.text assertion found"

    def __init__(self, of: Experiment, decoder: WrittenProgram, search: Search) -> None:
        self.search = search
        self.equal: list[str] = []
        self.imports = (*type(self).imports, *(f"import {x}" for x in search.imports))
        super().__init__(of, decoder)

    @property
    def errors(self) -> Places:
        """What each error flips. An error on a qubit and a flipped result can have different probabilities."""
        return self.of.places

    # The lines

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, and what ``z``, ``A(z)``, ``B``, ``Y`` and ``alone(Y)`` are."""
        return (
            "c = ⊥ if the decoder has no answer, and then E happens",
            f"z ranges over all sets with ∂z = 0, L(z) ≠ 0, |z| ≤ {2 * self.search.most}, and no smaller part like this",
            "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
            "B ≔ ∃ z, z' without a common place: |T ∩ z| ≥ |z|/2 ∧ |T ∩ z'| ≥ |z'|/2",
            "F ranges over families of sets of 3 errors in one round, with one ∂ and another L for each set of F",
            "alone(F) ≔ T is one set of F (always the same one) and errors at other places, and with each set of F in its stead, T has no set of another family",
        )

    def base(self, share: int) -> str:
        """The probability of an error, as the base of a power: ``p`` or ``(2·p/3)``."""
        part = self.of.part(share)
        return str(part) if isinstance(part, Name) else f"({part})"

    def power(self, share: int, h: int) -> Expression:
        """``p³`` or ``(2·p/3)³``"""
        return Binary("^", (self.of.part(share), Number(h)))

    def is_poly(self, name: str, term: str, a: Sequence[int], rate: str) -> str:
        """A theorem: this polynomial in ``u = p/parts`` is this number."""
        of = f"Layers.poly {list(a)} (found.rate V)"
        self.equal += (
            [
                f"theorem {name} (V : Values) : Layers.poly {term} (found.rate V) = {rate}.at V := by",
                f"  rw [show {term} = {list(a)} by decide +kernel, rate_is]; unfold {rate}; simp only [Layers.poly]; values <;> (push_cast; try ring)",
            ]
            if term
            else [
                f"theorem {name} (V : Values) : {of} = {rate}.at V := by",
                f"  rw [rate_is]; unfold {rate}; simp only [Layers.poly]; values <;> (push_cast; try ring)",
            ]
        )
        return f"({name} V)"

    def range_of(self, whole: int, last: int) -> str:
        """``D·u`` is at most the last cut."""
        return f"(by rw [rate_is]; show (({whole} : ℕ) : ℝ) * _ ≤ (({last} : ℕ) : ℝ); push_cast; linarith)"

    small = "(small h0 h1)"

    @property
    def flow_and(self) -> None:
        """The second line, if places have their own probabilities: which outcomes are one error."""
        if self.errors.shares:
            self.add(
                ".effects",
                self.of.effects,
                "H_effects checked (List.cons_ne_nil _ _) rfl h0 (h1.trans (le_of_eq (by simp [found])))",
            )

    def _above(self, wanted: Expression, both_: bool) -> int:
        """``ℙ[E] ≤ …``"""
        assert not both_
        s, name, space = self.search, self.name, self.search.space
        t, x = s.most, s.shares[0]
        self.flow_and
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
            f"H_rounds (r := {s.degree}) (δ := {s.shortest}) (a := {space}.a) (c := {space}.e) {space}.graph (by decide +kernel) (by decide) (by decide +kernel) line{one}",
        )
        groups = self._groups_of_round()
        high, low = map(self.base, s.shares)
        tie = self.add(
            ".tie",
            f"{self.every_one}, for each z: ℙ[ A(z) ] ≤ C(2h − 1, h)·{high}ʰ with h = ⌈|z|/2⌉"
            if s.alike
            else f"{self.every_one}, for each z with a errors on qubits and b flipped results: ℙ[ A(z) ] ≤ C(2h − 1, h)·{high}ʰ if b = 0, and ≤ Σ C(a, i)·C(b, h − i)·{high}ⁱ·{low}ʰ⁻ⁱ if not, with h = ⌈|z|/2⌉",
            f"H_tie (e := assertion) {self.small}",
        )
        first, many_ = (sum_of(s.of(a), self.of.parameter) for a in (s.first, s.costs))
        rate = self.rate(first)
        ties = []
        for h in range(1, t + 1):
            of = s.sizes[2 * h - 1] + s.sizes[2 * h]
            if of * half(2 * h) * x**h == s.costs[h]:
                if of:
                    ties.append(f"{of}·C({2 * h - 1}, {h})·{self.power(x, h)}")
            else:
                ties.append(f"{s.costs[h]}·{self.power(1, h)}")
        is_first = self.is_poly("is_first", "(layered.firstOf costs)", s.first, rate)
        union = self.add(
            f"(.first {rate})",
            f"{self.every_one}: ℙ[ ∃ z, A(z) ] ≤ {' + '.join(ties)} + {s.kinds[0][6]}·15·{self.power(x, 4)} − {s.threes}·({self.power(x, 3)} − 18·{self.power(x, 4)}) = {first}",
            f"H_first (c := costs) {self.small} (by decide) (by decide +kernel) costs_right line{every} line{groups} line{tie} {is_first}",
        )
        rate_two = self.rate(many_)
        is_two = self.is_poly("is_two", "(Layers.whole costs)", s.costs, rate_two)
        inside = f"C(2h − 1, h)·{high}ʰ" if s.alike else "of these ends for A(z)"
        two = self.add(
            f"(.two {rate_two})",
            f"ℙ[B] ≤ (2·Σ {inside})² ≤ {Binary('^', (Binary('·', (Number(2), many_)), Number(2)))}",
            f"H_two (c := costs) {self.small} costs_right line{every} {is_two}",
        )
        either = self.add(
            ".either",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ ¬E ∨ (∃ z, A(z)) ∨ B }}",
            f"H_either fitting low order line1 line{fewest} line{answers}",
        )
        k = t + 1
        most = sum_of(s.of([0] * k + [s.tail]), self.of.parameter)
        rate_many = self.rate(most)
        self.equal += [
            f"theorem is_many (V : Values) : (layered.tail : ℝ) * found.rate V ^ (layered.most + 1) = {rate_many}.at V := by",
            f"  rw [show layered.tail = {s.tail} by decide +kernel, rate_is]; show _ * _ ^ {k} = _; unfold {rate_many}; values <;> (push_cast; try ring)",
        ]
        many = (
            f"C({s.places}, {k})·{self.power(x, k)}"
            if s.alike
            else f"Σ C({s.rounds * s.errors}, i)·C({s.rounds * s.checks}, {k} − i)·{high}ⁱ·{low}{str(k).translate(RAISED)}⁻ⁱ"
        )
        rest = self.add(
            f"(.many {rate_many})",
            f"ℙ[ |T| > {t} ] ≤ {many} = {most}",
            f"H_many_places {self.small} (is_many V)",
        )
        end, upper = self.rate(wanted), s.whole(self.poly(wanted))
        is_upper = self.is_poly("is_upper", "", upper, end)
        two_ = times(s.costs, s.costs)
        less = plus(plus(upper, s.first, -1), plus(two_, two_, 3), -1)
        less = plus(less, [0] * k + [s.tail], -1)
        whole, small, large = both(
            [*map(int, less)], [upper[0] - 1, *upper[1:]], self.most / s.parts
        )
        return self.add(
            f"(.fact (.bound false .le {end}))",
            f"ℙ[E] ≤ {wanted}",
            f"H_upper fitting {self.small} line{union} line{two} line{either} line{rest}\n"
            f"      (layered.upper_right (D := {whole}) (cuts := {small}) (more := {large})\n"
            f"        (by decide +kernel) {self.small} {self.range_of(whole, large[-1])} {is_first} {is_two} (is_many V) {is_upper})",
        )

    def _under(self, wanted: Expression, both_: bool) -> int:
        """``ℙ[E] ≥ …``, for every decoder."""
        assert not both_
        s, space = self.search, self.search.space
        self.flow_and
        groups, rate = self._groups_of_round(), self.rate(wanted)
        lower = s.whole(self.poly(wanted))
        is_lower = self.is_poly("is_lower", "", lower, rate)
        less = [int(x) for x in plus(s.alone, lower, -1)]
        whole, small, large = both(less, [-x for x in lower], self.most / s.parts)
        alone = self.add(
            f"(.alone {rate})",
            f"Σ (|F| − 1)·ℙ[ alone(F) ] ≥ {wanted}",
            f"H_alone {self.small} {space}.round {space}.lengths {space}.look\n"
            f"      (layered.lower_right (m := {len(s.families)}) (D := {whole}) (cuts := {small}) (more := {large})\n"
            f"        (by decide +kernel) (by decide +kernel) {self.small} {self.range_of(whole, large[-1])} {is_lower})",
        )
        return self.add(
            f"(.fact (.bound true .ge {rate}))",
            f"{self.every_one}: ℙ[E] ≥ {wanted}",
            f"H_lower fitting {self.small} line1 line{groups} line{alone}",
        )

    def _groups_of_round(self) -> int:
        s = self.search
        return self.add(
            ".groups",
            f"{s.rounds * s.groups} families F; Σ (|F| − 1) = {s.lost}, and |F| = 3 for {s.threes} of them",
            f"H_groups_search {s.space}.graph {s.space}.round (by decide +kernel) (by decide +kernel)",
        )

    def _of_one(self) -> Iterator[str]:
        s = self.search
        every = dict(zip(s.classes, s.found, strict=True))
        for size, flips in reversed(s.classes):
            if not flips:
                some = every.get((size, True))
                changed = "" if some is None else f" ({some} of them with L ≠ 0)"
                yield f"{every[size, False] or 'none'} with {size} errors{changed}"

    # The text for Lean

    @cached_property
    def turn(self) -> str:
        """What errors before and after one round flip, and the table of one round."""
        s, e = self.search, self.of
        n, m, detectors = s.errors, s.checks, self.errors.detectors
        width, first = detectors + s.logical, len(e.lines)
        write = Writer(dict.fromkeys(e.tree.named("ℝ"), "ℝ"))
        flips = [x for (x,) in self.errors.flips]
        once = n + m

        def later(v: int) -> int:
            many = 1 << detectors
            return (v % many << m) % many | v >> detectors << detectors

        assert len(flips) == s.places == s.rounds * once
        assert all(flips[k] == later(flips[k - once]) for k in range(once, len(flips)))

        def pack(of: Sequence[int], first: int = 0) -> str:
            return hex(sum(v << (first + i) * width for i, v in enumerate(of)))

        def rate(p: Share) -> str:
            of = write.rate(p.of)
            return of if p.parts == 1 else f".div {of} (.num {p.parts} 0)"

        sources = e.sources[: len(e.sources) // s.rounds]
        table = [
            f"⟨{row([f'({hex(v)}, {rate(p)})' for v, p in x.sets])}, {x.most}⟩" for x in sources
        ]
        results = [x.sets[0][0] for x in sources if x.place.startswith("result of ")]
        # what the errors X and Z flip on each qubit: 0 if the noise does not have them, and then the kernel would see that this is wrong
        words = [
            {w: v for w, (v, _) in zip(x.words, x.sets, strict=True)} for x in sources if x.words
        ]
        assert len(words) == n and len(results) >= m
        errors = [[of.get(w, 0) for of in words] for w in "XZ"]
        moved = [pack([*map(later, of)]) for of in errors]
        return "\n".join(
            [
                "/-- One round for the kernel: what errors before it and after it flip, and the table of its errors.  The kernel checks it (`checked`). -/",
                "def turn : Turn where",
                f"  width := {width}",
                f"  detectors := {detectors}",
                f"  qubits := {e.qubits}",
                f"  first := ⟨{first}, 0⟩",
                f"  window := {first}",
                f"  results := {len(results)}",
                f"  shift := {m}",
                "  marks := 0",
                f"  start := ⟨{pack(errors[0])}, {pack(errors[1])}, 0x0⟩",
                f"  next := ⟨{moved[0]}, {moved[1]}, {pack(results, first)}⟩",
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
            f"  kinds := {row([row([*map(str, x)]) for x in s.kinds])}",
            f"  groups := {space}.groups",
            f"  threes := {s.threes}",
            f"  lost := {s.lost}",
            f"  shares := {s.shares}",
            f"  scale := {s.scale}",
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
    def shares(self) -> str:
        """The parts of the probability at each of them."""
        return "layered.partsOf"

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
            f"theorem gives_places : found.placed (turn.tables {rounds}) = true := by decide +kernel",
        ]

    @property
    def before(self) -> list[str]:
        """What stands before the lines."""
        p, s = f"V.number {quoted(self.of.parameter)}", self.search
        return [
            "",
            "/-- The places of the theorem are those of `layered`. -/",
            "theorem fitting : layered.Fits found := layered.fits_iff (by decide +kernel)",
            "/-- The graph of the decoder has these errors and flipped results as its edges, in another order. -/",
            "theorem low : ∀ g ∈ found.graph, g.dets < 2 ^ layered.bits := by decide +kernel",
            "theorem order : (outputs found.graph layered.bits).Perm layered.list := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = {p}{f' / {s.parts}' * (s.parts > 1)} := by",
            f"  show {p} / (({s.parts} : ℕ) : ℝ) = _; push_cast; ring",
            f"theorem small {{V : Values}} (h0 : 0 ≤ {p}) (h1 : {p} ≤ {self.most}) : layered.Small found V where",
            "  zero := by rw [rate_is]; linarith",
            f"  most := by rw [rate_is]; show (({s.scale} : ℕ) : ℝ) * _ ≤ 1; push_cast; linarith",
            "  room := by decide",
            "/-- For each number `h` of errors: the sum of the numbers before `u^h` in the ends for `A(z)`, with `u` for the parameter in `rate_is`. -/",
            f"def costs : List ℕ := {list(s.costs)}",
            "theorem costs_right : (List.range (layered.most + 1)).map layered.price = costs := by decide +kernel",
            *self.equal,
            "",
        ]


__all__ = ["RoundsDerivation", "Search", "half"]
