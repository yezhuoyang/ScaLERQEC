"""An upper end for a decoder that finds the fewest errors, for codes with many qubits.

A set ``z`` of errors with ``∂z = 0`` and ``L(z) ≠ 0`` is seen by no decoder. If the errors that happen are few, then a decoder with the promise
`fewest` can only return something else than what they flip if at least half of such a ``z`` has happened. So these sets are what a derivation needs,
up to a size. `Unseen` finds them here, and the kernel of Lean counts them again.

Half of the smallest such ``z`` has the syndrome of the other half. No decoder can answer both, so these halves give an end for every decoder, and with
the promise `fewest` the first term of the upper end is the same one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import combinations
from math import comb

from ..corrects import Corrects
from ..decoder_language import WrittenProgram
from ..language.expressions import Binary, Expression, Name, Number
from ..logicalq._noise_lean import row
from ..logicalq._noise_lean import text as quoted
from .derived import ONE, _power, _times
from .given import GivenDerivation
from .runs import NoRule, OtherEnd

NODES = 2500
"""One theorem is about so many nodes of the search, for the memory of the kernel."""
MANY = 2_000_000
"""So many nodes are too many for Lean."""
WIDE = 150


def _lines(items: Iterable[str]) -> str:
    """The items of a list, in lines that are not too long."""
    done, now = [], ""
    for x in items:
        if now and len(now) + len(x) + 4 > WIDE:
            done.append(now)
            now = ""
        now += (", " if now else "") + x
    return ",\n  ".join([*done, now])


def _unequal(e: Expression) -> bool:
    """Whether an event says that one of some comparisons is unequal."""
    return isinstance(e, Binary) and (
        e.sign == "≠" or e.sign == "∨" and all(map(_unequal, e.parts))
    )


def _bits(of: int) -> list[int]:
    return [i for i in range(of.bit_length()) if of >> i & 1]


@dataclass(frozen=True)
class Unseen:
    """The sets ``z`` of errors with ``∂z = 0`` and ``|z| ≤ 2·most``.

    Attributes:
        flips: What each error flips: the first bits are the `detectors`, and the others what the event compares.
        detectors: How many bits the decoder gets.
        most: For so many errors the decoder promises an answer.
    """

    flips: tuple[int, ...]
    detectors: int
    most: int

    @property
    def count(self) -> int:
        """How many errors can happen."""
        return len(self.flips)

    @cached_property
    def ends(self) -> list[list[int]]:
        """The detectors of each error."""
        return [_bits(v % (1 << self.detectors)) for v in self.flips]

    @cached_property
    def near(self) -> list[list[int]]:
        """The errors at each detector."""
        return [[q for q, e in enumerate(self.ends) if d in e] for d in range(self.detectors)]

    @cached_property
    def states(self) -> list[int]:
        """Each error as a state of the search: its own bit, and behind the errors its detectors."""
        n, many = self.count, 1 << self.detectors
        return [(1 << q) + (v % many << n) for q, v in enumerate(self.flips)]

    @cached_property
    def degree(self) -> int:
        """The largest number of detectors of an error."""
        return max(map(len, self.ends))

    def _flips(self, errors: Iterable[int]) -> int:
        """What these errors flip together."""
        found = 0
        for q in errors:
            found ^= self.flips[q]
        return found

    def _from(self, first: int) -> tuple[Counter[tuple[int, bool]], int, list[int]]:
        """The sets with this first error, by their size and by whether they flip something that is compared, the nodes of the search, and those
        that flip something. Each set is a number: its bits are the errors.
        """
        n, w, found, nodes = self.count, self.degree, Counter[tuple[int, bool]](), 0
        sets: list[int] = []

        def go(left: int, state: int, seen: int) -> None:
            nonlocal nodes
            nodes += 1
            if state >> n == 0:
                flips = self._flips(_bits(state)) != 0
                found[state.bit_count(), flips] += 1
                if flips:
                    sets.append(state)
                return
            for q in self.near[state.bit_length() - 1 - n] if left else ():
                if seen >> q & 1:
                    continue
                seen |= 1 << q
                after = state ^ self.states[q]
                if (after >> n).bit_count() <= w * (left - 1):
                    go(left - 1, after, seen)

        go(2 * self.most - 1, self.states[first], (2 << first) - 1)
        return found, nodes, sets

    @cached_property
    def rows(self) -> list[tuple[Counter[tuple[int, bool]], int, list[int]]]:
        """What `_from` finds for each first error.

        Raises:
            NoRule: If there are too many of them.
        """
        found, nodes = [], 0
        for first in range(self.count):
            found.append(self._from(first))
            nodes += found[-1][1]
            if nodes > MANY:
                raise NoRule(
                    f"there are too many sets of {2 * self.most} errors that no check sees"
                )
        return found

    @cached_property
    def many(self) -> dict[int, int]:
        """How many sets there are of each size that flip something that is compared."""
        total = sum((found for found, *_ in self.rows), Counter[tuple[int, bool]]())
        return {size: total[size, True] for size, flips in sorted(total) if flips}

    @cached_property
    def sizes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The two sizes, each with the number of its sets.

        Raises:
            NoRule: If there are not two sizes, both even, or if there is a set that is too small.
        """
        found = [*self.many.items()]
        if found and found[0][0] <= self.most:
            raise NoRule(
                f"{found[0][0]} errors flip no check, but the event, so {self.most} errors can be too many for every decoder"
            )
        if len(found) != 2 or any(size % 2 for size, _ in found):
            raise NoRule(
                f"the sets of errors that no check sees, but the event, have the sizes {', '.join(map(str, self.many)) or 'of no set'}: the rule is for two even sizes"
            )
        if self.harmless <= self.most and 2 * self.most >= self.harmless + found[0][0]:
            raise NoRule(
                f"{self.harmless} errors flip nothing, and {found[0][0]} flip only the event: the rule is for sets that do not fall apart into two of these"
            )
        return found[0], found[1]

    @cached_property
    def harmless(self) -> int:
        """The size of the smallest sets that flip nothing, such as a check of a toric code, or one more than half of all errors.

        A set can fall apart into parts that no check sees. If each part has more than half of the errors, this is no question. If smaller
        parts flip nothing, there has to be no room for one of them and one that flips something.
        """
        total = sum((found for found, *_ in self.rows), Counter[tuple[int, bool]]())
        return min((size for size, flips in total if not flips and size), default=self.most + 1)

    @property
    def smaller(self) -> Unseen:
        """The same for fewer errors, if there are more than two sizes."""
        sizes = [*self.many]
        return self if len(sizes) < 3 else replace(self, most=(sizes[2] - 1) // 2)

    @property
    def parts(self) -> list[tuple[int, int, int, int]]:
        """Groups of first errors with not too many nodes: from, to, and the two numbers of sets."""
        sizes, groups, lo = [size for size, _ in self.sizes], [], 0
        while lo < self.count:
            hi, nodes = lo + 1, self.rows[lo][1]
            while hi < self.count and nodes + self.rows[hi][1] <= NODES:
                nodes += self.rows[hi][1]
                hi += 1
            a, b = (sum(found[size, True] for found, *_ in self.rows[lo:hi]) for size in sizes)
            groups.append((lo, hi, a, b))
            lo = hi
        return groups

    @cached_property
    def given(self) -> list[list[int]]:
        """The errors of each of the smallest sets, in the order of their numbers."""
        size = self.sizes[0][0]
        return [
            _bits(z)
            for z in sorted(z for *_, sets in self.rows for z in sets if z.bit_count() == size)
        ]

    @cached_property
    def groups(self) -> list[tuple[int, list[tuple[int, int]]]]:
        """All halves of the smallest sets in groups with one syndrome, in the order of the syndromes. For each half: what it flips that is
        compared, and its number.

        Raises:
            NoRule: If two halves in a group flip the same.
        """
        found: dict[int, dict[int, int]] = {}
        for z in self.given:
            for half in combinations(z, len(z) // 2):
                flips, x = self._flips(half), sum(1 << q for q in half)
                group = found.setdefault(flips % (1 << self.detectors), {})
                if group.setdefault(flips >> self.detectors, x) != x:
                    raise NoRule(
                        "two sets of errors with the same syndrome flip the same, and the rule for groups is for different ones"
                    )
        return [(s, sorted(group.items())) for s, group in sorted(found.items())]

    @property
    def lost(self) -> int:
        """For so many of these halves the event happens at least, with every decoder."""
        return sum(len(group) - 1 for _, group in self.groups)

    def _tree_of_flips(self, lo: int, hi: int) -> str:
        """What the errors from ``lo`` to ``hi − 1`` flip, to look for a place."""
        if hi - lo == 1:
            return f".one {self.flips[lo]}"
        middle = (lo + hi) // 2
        left, right = self._tree_of_flips(lo, middle), self._tree_of_flips(middle, hi)
        return f".two {middle - lo} ({left}) ({right})"

    def _alike(self, lo: int, hi: int) -> str:
        """The groups from ``lo`` to ``hi − 1``, to look for a syndrome."""
        if lo == hi:
            return ".none"
        middle = (lo + hi) // 2
        s, group = self.groups[middle]
        errors = row([f"({o}, {x})" for o, x in group])
        return f".node ({self._alike(lo, middle)}) {s} {errors} ({self._alike(middle + 1, hi)})"

    def _row(self, d: int, errors: Sequence[int]) -> str:
        if not errors:
            return ".done"
        q, *rest = errors
        others = row([str(1 << self.count + j) for j in self.ends[q] if j != d])
        return (
            f".more {1 << q} {self.states[q]} {len(self.ends[q])} {others} ({self._row(d, rest)})"
        )

    def _tree(self, lo: int, hi: int) -> str:
        """To find the last detector that is lit, one of ``lo``, …, ``hi``."""
        if lo == hi:
            return f".row row{lo}"
        middle = (lo + hi + 1) // 2
        left, right = self._tree(lo, middle - 1), self._tree(middle, hi)
        return f".at {1 << self.count + middle} ({left}) ({right})"

    def _kinds(self, size1: int, size2: int) -> tuple[str, str, str]:
        """How Lean names the kind of a set, the premise that no set is missed, and the rule. See `harmless`."""
        half, D, least = self.most + 1, self.detectors, self.harmless
        if least >= half:
            return f"kindOf outs {D} {half} {size1 // 2} {size2 // 2}", "(by decide)", "small"
        of = f"kindIn outs {D} {least} {size1} {size1 // 2} {size2 // 2}"
        return of, "(by decide) (by decide)", "small_in"

    @property
    def around(self) -> list[str]:
        """The errors in Lean, and for each bit that the decoder gets the errors that flip it."""
        n, D = self.count, self.detectors
        edges = [
            f"⟨1, {row([*map(str, e)])}, {row([*map(str, _bits(v >> D))])}⟩"
            for e, v in zip(self.ends, self.flips, strict=True)
        ]
        return [
            "/-- The errors in the order of their places: the bits that the decoder gets, and what the event compares. -/",
            f"def errors : DecoderProof.Graph := [\n  {_lines(edges)}]",
            f"def outs : List ℕ := [\n  {_lines([*map(str, self.flips)])}]",
            f"theorem outs_eq : outs = outputs errors {D} := by decide +kernel",
            f"theorem dets : ∀ e ∈ errors, e.dets < 2 ^ {D} := by decide +kernel",
            "",
            "/-! For each bit that the decoder gets the errors that flip it: the error as a bit, as a state of the search, how many bits it flips, and the other ones. -/",
            *(f"def row{d} : Around := {self._row(d, near)}" for d, near in enumerate(self.near)),
            f"def turns : Noise.Turns := {self._tree(0, D - 1)}",
            f"def near : List (List ℕ) := {row([f'row{d}' for d in range(D)])}.map Around.marks",
            f"theorem table : Near near errors errors.length {D} = true := by decide +kernel",
            f"theorem fits : turns.fits near {n} {D} 0 {D} = true := by decide +kernel",
            f"theorem light_near : light near {n} {D} {self.degree} {max(map(len, self.near))} = true := by decide +kernel",
        ]

    def lean(self, halves: bool) -> list[str]:
        """The search in Lean. The last theorem is `small`: these are all sets, and they are counted. With `halves` the smallest ones stand in the text."""
        n, k = self.count, 2 * self.most - 1
        (size1, a), (size2, b) = self.sizes
        kinds, room, how = self._kinds(size1, size2)
        of = f"(closedSets near errors errors.length {k}).filter fun y => {kinds} y == {{}}"
        small = f"counted.{how} outs_eq dets table (by decide) {room}"
        if halves:
            small = f"({small}).given (by decide +kernel) (by decide +kernel) (by decide) (by decide) (by decide +kernel)"
        joined = f"part{self.parts[0][0]}"
        for lo, *_ in self.parts[1:]:
            joined = f"({joined}.join part{lo} (by decide))"
        return [
            *self.around,
            f"def kinds (y : ℕ) : ℕ := Noise.digit (2 ^ 100) ({kinds} y)",
            "",
            "/-! The kernel of Lean looks at the errors, not at the decoder. Each line is about the sets with their first error at one of these places. -/",
            *(
                f"theorem part{lo} : Portion near errors {n} {k} kinds {lo} {hi} ({x} + 2 ^ 100 * {y}) := .look fits light_near dets (by decide) (by decide +kernel)"
                for lo, hi, x, y in self.parts
            ),
            f"theorem counted : Tally ({kinds}) (closedSets near errors errors.length {k}) {a} {b} :=",
            f"  .of_sum (Eq.trans {joined} (by decide +kernel)) light_near (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)",
            *(self._halves() if halves else []),
            "def unseen : Unseen where",
            "  graph := errors",
            f"  most := {self.most}",
            f"  half₁ := {size1 // 2}",
            f"  many₁ := {a}",
            f"  half₂ := {size2 // 2}",
            f"  many₂ := {b}",
            f"  sets₁ := {'given.map bitsOf' if halves else of.format(1)}",
            f"  sets₂ := {of.format(2)}",
            *["  given := given", "  table := table_of_halves"] * halves,
            f"theorem small : Small errors (2 * {self.most}) {size1 // 2} {size2 // 2} {a} {b} unseen.sets₁ unseen.sets₂ :=",
            f"  {small}",
        ]

    def _halves(self) -> list[str]:
        """The smallest sets, and their halves."""
        sets = [
            row([f"({q}, {self.flips[q] % (1 << self.detectors)})" for q in z]) for z in self.given
        ]
        return [
            "",
            "/-- The smallest sets: the places of the errors, and what the decoder gets of each of them. -/",
            f"def given : List (List (ℕ × ℕ)) := [\n  {_lines(sets)}]",
            "/-- Their halves, by the syndrome: what each half flips that the event compares, and its places as the bits of a number. -/",
            f"def table_of_halves : Alike :=\n  {self._alike(0, len(self.groups))}",
            f"def flips : Flips :=\n  {self._tree_of_flips(0, self.count)}",
        ]


def _sum(*of: Expression) -> Expression:
    """The terms of some sums, as one sum."""
    return Binary(
        "+",
        tuple(
            x for e in of for x in (e.parts if isinstance(e, Binary) and e.sign == "+" else (e,))
        ),
    )


class FewestDerivation(GivenDerivation):
    """A derivation that uses that no set with this syndrome has fewer errors than the one of the answer."""

    facts, about = "FewestFact", "assertion found unseen"
    flow, of_flow, whole = "(.fact .flow)", "H_flow_fewest", "(.fact {})"
    own: tuple[str, ...] = ("fewest", "lightest", "answers")
    checked = "Found.checked_of (by decide +kernel) (by decide +kernel) (by decide +kernel)"

    shown = "unseen.text assertion found"

    halves = False
    """Whether it uses the groups of halves."""

    @property
    def imports(self) -> tuple[str, ...]:  # type: ignore[override]
        """The theorem about exactly `k` errors stands in a file of its own."""
        return (f"import LogicalQ.{'StepsHalves' if self.shared else 'StepsFewest'}",)

    @property
    def meanings(self) -> tuple[str, ...]:  # type: ignore[override]
        """What no answer means, and what ``z``, ``A(z)`` and ``F`` are."""
        found = self.unseen
        return (
            "c = ⊥ if the decoder has no answer, and then E happens",
            f"z ranges over all sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * found.most}",
            "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
            *[
                f"F ranges over families of errors T with |T| = {found.sizes[0][0] // 2}, one ∂T, and another L(T) for each T ∈ F"
            ]
            * self.halves,
        )

    @cached_property
    def unseen(self) -> Unseen:
        """The sets of errors that no check sees."""
        e = self.of
        if e.tree.on:
            raise NoRule(f"noise on some of the qubits has no rule for what {self.name} promises")
        if e.errors.errors != 1 or e.errors.parts != 1:
            raise NoRule("the rule is for one error at each place")
        if not _unequal(e.event):
            raise NoRule("the event is not that one or another logical qubit has the other sign")
        flips = tuple(x for (x,) in e.errors.flips)
        found = Unseen(flips, e.errors.detectors, min(answered(self.decoder), e.errors.count - 1))
        return found.smaller

    @cached_property
    def small(self) -> str:
        """The probability of an error is between 0 and 1."""
        return "(by rw [rate_is]; exact h0) (by rw [rate_is]; linarith)"

    @cached_property
    def p(self) -> Expression:
        """The probability of an error."""
        return Name(self.of.parameter)

    def _sets(self) -> int:
        """All small sets."""
        (size1, a), (size2, b) = self.unseen.sizes
        return self.add(
            ".unseen",
            f"each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * self.unseen.most} is one of {a} sets of {size1} errors or of {b} sets of {size2} errors",
            "H_search small",
        )

    def _groups_of_halves(self) -> int:
        """The halves of the smallest sets, in their groups."""
        found, self.halves = self.unseen, True
        size, many = found.sizes[0][0], sum(len(group) for _, group in found.groups)
        return self.add(
            ".alike",
            f"each half of a z with |z| = {size} is in one of {len(found.groups)} families F; Σ |F| = {many}, Σ (|F| − 1) = {found.lost}",
            "H_halves (F := flips) rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)",
        )

    def _first(self) -> tuple[Expression, str, str]:
        """``(|F| − 1)·p^h·(1 − p)^(n − h)`` for all groups, its text, and a proof that it is this number."""
        found = self.unseen
        h, n = found.sizes[0][0] // 2, found.count
        one = _times(_power(self.p, h), _power(Binary("−", (ONE, self.p)), n - h))
        of = _times(
            Number(found.lost), _power(self.p, h), _power(Binary("−", (ONE, self.p)), n - h)
        )
        rate = self.rate(of)
        value = (
            f"by\n      have c : unseen.lost = {found.lost} := by decide +kernel\n"
            f"      show ((unseen.lost : ℕ) : ℝ) * (found.rate V ^ {h} * (1 - found.rate V) ^ {n - h}) = {rate}.at V\n"
            f"      rw [c, rate_is, ← mul_assoc]; unfold {rate}; values"
        )
        return of, f"Σ (|F| − 1)·{one} = {of}", value

    @property
    def shared_by(self) -> tuple[str, str, tuple[int, ...]]:
        """From what the decoder promises, all small sets, and their halves."""
        at = {line.fact: i for i, line in enumerate(self.lines, 1)}
        used = [at.get(x, 0) for x in (".fewest", ".answers", ".unseen", ".alike")]
        return (
            "assertion.holds_first found unseen",
            "fitting one_kind (by decide +kernel)",
            (*used,),
        )

    @property
    def shared(self) -> dict[int, tuple[int, int]]:
        """For the halves of the smallest sets: of each family all but one, for every decoder of a smallest set.

        Nothing if errors have several kinds or probabilities, or if the derivation does not say what the decoder promises.
        """
        if not self.one_kind or not all(self.shared_by[2]):
            return {}
        return {self.unseen.sizes[0][0] // 2: (self.unseen.lost,) * 2}

    def _under(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≥ …``, for every decoder."""
        self._sets()
        alike = self._groups_of_halves()
        of, text, value = self._first()
        line = self.add(
            f"(.low {self.rate(of)})",
            f"{self.every_one}: ℙ[E] ≥ {text}",
            f"H_twins_alike fitting (by decide +kernel) {self.small} line1 line{alike} ({value})",
        )
        return self._weaker(of, wanted, line, both, -1)

    def _above(self, wanted: Expression, both: bool) -> int:
        """``ℙ[E] ≤ …``"""
        if both:
            raise OtherEnd(f"what {self.name} promises gives an upper end, and no exact rate")
        why, lines, rates = NoRule(""), len(self.lines), len(self.rates)
        ways: tuple[Callable[[], tuple[Expression, int]], ...] = (self._ties, self._same_first)
        for way in ways:
            try:
                whole, line = way()
                return self._weaker(whole, wanted, line, both, 1)
            except NoRule as error:
                why, self.halves = error, False
            del self.lines[lines:], self.rates[rates:]
        raise why

    def _promises(self) -> tuple[int, int]:
        """What the decoder promises: the fewest errors, and an answer."""
        name, t = self.name, self.unseen.most
        fewest = self.add(
            ".fewest",
            f"{{ any s }} {name} {{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
            f"H_decoder_fewest {name}.program_fewest",
        )
        answers = self.add(
            ".answers",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {name} {{ c ≠ ⊥ }}",
            f"H_decoder_answers {name}.{has(self.decoder)} (fun _ h => h.trans (by decide))",
        )
        return fewest, answers

    def _tie(self, second: bool, sets: int) -> tuple[int, Expression]:
        """``ℙ[ A(z) ] ≤ …`` for the sets of one size."""
        size, _ = self.unseen.sizes[second]
        h = size // 2
        of = _times(Number(comb(size - 1, h)), _power(self.p, h))
        rate = self.rate(of)
        line = self.add(
            f"(.tie {str(second).lower()} {rate})",
            f"{self.every_one}, for each z with |z| = {size}: ℙ[ A(z) ] ≤ C({size - 1}, {h})·{_power(self.p, h)} = {of}",
            f"H_ties fitting {self.small} line{sets} ({self._chance(rate, size - 1, h)})",
        )
        return line, of

    def _union(
        self,
        front: str,
        event: str,
        rule: str,
        uses: tuple[int, ...],
        of: tuple[Expression, Expression],
    ) -> tuple[int, str, Expression]:
        """The probabilities of all these events, added."""
        (_, a), (_, b) = self.unseen.sizes
        parts = [self.poly(_times(Number(many), x)) for many, x in zip((a, b), of, strict=True)]
        if len(parts[0]) == len(parts[1]):
            total = _times(
                Number(int(parts[0][-1] + parts[1][-1])), _power(self.p, len(parts[0]) - 1)
            )
        else:
            total = Binary(
                "+", tuple(_times(Number(int(x[-1])), _power(self.p, len(x) - 1)) for x in parts)
            )
        q1, q2, q = (self.rate(x) for x in (*of, total))
        line = self.add(
            f"({front} {q1} {q2} {q})",
            f"{self.every_one}: ℙ[ {event} ] ≤ {a}·{of[0]} + {b}·{of[1]} = {total}",
            f"{rule} {' '.join(f'line{i}' for i in uses)} (by\n      show (({a} : ℕ) : ℝ) * {q1}.at V + (({b} : ℕ) : ℝ) * {q2}.at V = {q}.at V\n      unfold {q1} {q2} {q}; values; ring)",
        )
        return line, q, total

    def _rest(self, fewest: int, answers: int, sets: int) -> tuple[int, Expression]:
        """The event without a ``z`` needs many errors."""
        t, n = self.unseen.most, self.unseen.count
        either = self.add(
            ".either",
            f"∀ T, |T| ≤ {t}: {{ s = ∂T }} {self.name} {{ ¬E ∨ ∃ z, A(z) }}",
            f"H_fewest fitting (by decide +kernel) line1 line{fewest} line{answers} line{sets}",
        )
        most = _times(Number(comb(n, t + 1)), _power(self.p, t + 1))
        r = self.rate(most)
        many = self.add(
            f"(.many {r})",
            f"ℙ[ |T| > {t} ] ≤ C({n}, {t + 1})·{_power(self.p, t + 1)} = {most}",
            f"H_many fitting {self.small} ({self._chance(r, n, t + 1)})",
        )
        rest = self.add(
            f"(.rest {r})",
            f"ℙ[ E ∧ ¬∃ z, A(z) ] ≤ ℙ[ |T| > {t} ] ≤ {most}",
            f"H_promise_rest line{either} line{many}",
        )
        return rest, most

    def _ties(self) -> tuple[Expression, int]:
        """All ``z`` in the same way."""
        fewest, answers = self._promises()
        sets = self._sets()
        (tie1, of1), (tie2, of2) = (self._tie(second, sets) for second in (False, True))
        union, q, total = self._union(
            ".ties", "∃ z, A(z)", "H_union_ties", (sets, tie1, tie2), (of1, of2)
        )
        rest, most = self._rest(fewest, answers, sets)
        whole = _sum(total, most)
        r, last = self.rate(most), self.rate(whole)
        line = self.add(
            f"(.fact (.bound false .le {last}))",
            f"ℙ[E] ≤ {whole}",
            f"H_union line{union} line{rest} (by unfold {q} {r} {last}; values)",
        )
        return whole, line

    def _same_first(self) -> tuple[Expression, int]:
        """The halves of the smallest ``z`` for themselves: the first term is that of the lower end."""
        found, p = self.unseen, self.p
        fewest, answers = self._promises()
        sets, alike = self._sets(), self._groups_of_halves()
        of, text, value = self._first()
        one = self.rate(of)
        first = self.add(
            f"(.first {one})",
            f"ℙ[ E ∧ ∃ F, T ∈ F ] ≤ {text}",
            f"H_groups_alike fitting (by decide +kernel) (by decide) {self.small} line1 line{fewest} line{answers} line{sets} line{alike} ({value})",
        )
        size, h, n = found.sizes[0][0], found.sizes[0][0] // 2, found.count
        many = comb(size - 1, h) * (n - size) + comb(size, h + 1)
        out = _times(Number(many), _power(p, h + 1))
        rate = self.rate(out)
        outside = self.add(
            f"(.outside {rate})",
            f"{self.every_one}, for each z with |z| = {size}: ℙ[ A(z) ∧ ¬∃ F, T ∈ F ] ≤ (C({size - 1}, {h})·{n - size} + C({size}, {h + 1}))·{_power(p, h + 1)} = {out}",
            f"H_ties_outside fitting {self.small} line{sets} line{alike} (by\n      have c : ({many} : ℝ) = (Nat.choose {size - 1} {h} : ℕ) * (({n} - {size} : ℕ) : ℝ) + (Nat.choose {size} {h + 1} : ℕ) := by norm_num [Nat.choose]\n"
            f"      show ((Nat.choose {size - 1} {h} : ℕ) * (({n} - {size} : ℕ) : ℝ) + (Nat.choose {size} {h + 1} : ℕ)) * found.rate V ^ {h + 1} = {rate}.at V\n      rw [← c, rate_is]; unfold {rate}; values)",
        )
        tie, of2 = self._tie(True, sets)
        others, q, total = self._union(
            ".others",
            "(∃ z, A(z)) ∧ ¬∃ F, T ∈ F",
            "H_union_others",
            (sets, outside, tie),
            (out, of2),
        )
        rest, most = self._rest(fewest, answers, sets)
        whole = _sum(of, total, most)
        r, last = self.rate(most), self.rate(whole)
        line = self.add(
            f"(.fact (.bound false .le {last}))",
            f"ℙ[E] ≤ {whole}",
            f"H_union_first line{first} line{others} line{rest} (by unfold {one} {q} {r} {last}; values; rw [add_assoc])",
        )
        return whole, line

    def _chance(self, rate: str, n: int, k: int) -> str:
        """``C(n, k)·pᵏ`` is this number."""
        return (
            f"by\n      have c : Nat.choose {n} {k} = {comb(n, k)} := by decide +kernel\n"
            f"      show ((Nat.choose {n} {k} : ℕ) : ℝ) * found.rate V ^ {k} = {rate}.at V\n      rw [c, rate_is]; unfold {rate}; values"
        )

    @property
    def before(self) -> list[str]:
        """What stands before the lines: the search, and that its errors are those of the circuit."""
        return [
            *self.unseen.lean(self.halves),
            "",
            "/-- The places have these errors, and the graph of the decoder has the same ones in another order. -/",
            "theorem fitting : unseen.fits found = true := by decide +kernel",
            f"theorem rate_is (V : Values) : found.rate V = V.number {quoted(self.of.parameter)} := by",
            f"  show V.number {quoted(self.of.parameter)} / ((1 : ℕ) : ℝ) = _; rw [Nat.cast_one, div_one]",
            "",
        ]


def finds(decoder: WrittenProgram) -> bool:
    """Whether the decoder promises a set with the fewest errors, and an answer: for :func:`~scalerqec.decoders.blossom` if all
    errors of its graph weigh the same.
    """
    promises = {p.name for p in decoder.written.promises}
    some = {"fewest", "first"} & promises and "answers" in promises
    return bool(some) or decoder.written.alike(decoder.graph) is not None


def has(decoder: WrittenProgram) -> str:
    """The name of the theorem in Lean that says when the decoder has an answer."""
    return "program_few" if decoder.written.matched else "program_answers"


def answered(decoder: WrittenProgram) -> int:
    """For how many errors the decoder promises an answer, whatever they are.

    Raises:
        NoRule: If there is no such number for its graph.
    """
    if (alike := decoder.written.alike(decoder.graph)) is not None:
        return alike[1]
    for promise in decoder.written.promises:
        if promise.name == "answers":
            found = Corrects(promise, decoder.written.graph_name).most(decoder.graph)
            if found is not None:
                return found
    raise NoRule(
        f"{decoder.name} promises no answer for all sets of errors up to a size, for this graph"
    )


__all__ = ["FewestDerivation", "Unseen", "answered", "finds", "has"]
