"""One theorem for all small p about the shots that are kept, if many bits are left for the decoder.

`kept_range.py` asks for the answer to each value of the last bits of d. With 12 or 24 of them this is too much. But then only a few values matter: those that one or two errors give.
The numbers of these errors are counted exactly, and all others only from above:

    f = A₁·p + A₂·p²        F = A₁·p + A₂·p² + N₃·p³ + … + K·pᵐ

Here the Nₖ belong to all shots that count, so 0 ≤ Aₖ ≤ Nₖ. They come from the sum over all sets of the first bits, see `share.py`.

For each of the few values Lean looks at the graph: some edges give an answer, and every set that gives the other one is heavier by more than `delta` and has no fewer edges, whatever p′ is. So
every decoder close to a lightest set has this answer. No decoder runs. If this is not so for some value, it counts in the upper end only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, partial

from ...certify import _few, _kept, _spectrum, _spectrum_curve
from .kept_range import KeptRange
from .near import _lines, _proved, _strings, _tenths
from .rated import _joined
from .share import LOWERED

Decimal = _spectrum_curve.Decimal


@dataclass(frozen=True)
class KeptFew(KeptRange):
    """The assertion of `KeptRange`. The ends come from the shots with one and two errors.

    Attributes:
        count: So many numbers Nₖ are found. Fewer of them need less memory, and then the upper end is not as close.
        halved: How often the table of the answers is cut into halves. Lean checks each of these parts alone, so it needs less memory at once.
    """

    count: int = field(default=_spectrum_curve.NUMBERS, kw_only=True)
    halved: int = field(default=0, kw_only=True)

    # What is known about the answers

    @cached_property
    def few(self) -> _few.Few:
        """The errors one by one and in pairs."""
        return _few.Few(_few.merged(self.shares), self.selected)

    @cached_property
    def _edges(self) -> _few.Edges:
        """The graph with its two whole numbers for each edge."""
        some = self.graph.detectors
        masks = tuple(sum(1 << d for d in at) | flips << some for at, flips, _ in self.edges)
        return _few.Edges(masks, tuple(self.between), self._near, some, self.selected)

    @cached_property
    def known(self) -> dict[int, tuple[int, tuple[int, ...]]]:
        """For the last bits of d what every decoder answers, and the edges that show it."""
        last = (1 << self.left) - 1
        words = sorted({v >> self.selected & last for v in self.few.values})
        found = {word: self._edges.sure(word << self.selected) for word in words}
        return {word: x for word, x in found.items() if x is not None}

    @cached_property
    def search(self) -> _few.Edges:
        """The same graph with the bits in the order that is best for Lean."""
        return self._edges.ordered({w << self.selected: x for w, x in self.known.items()})

    def _missed(self, unknown: bool, v: int) -> bool:
        """Whether every decoder, or one of them if `unknown`, has another answer than `v` says."""
        word = v >> self.selected & (1 << self.left) - 1
        if word not in self.known:
            return unknown
        return self.known[word][0] != v >> self.graph.detectors

    # The numbers

    @cached_property
    def curve(self) -> _spectrum_curve.Curve:
        """The sum for d₀ alone, with the P₀ of all bits."""
        every = _kept.Table(self.den, self.graph.detectors + 1, tuple(map(tuple, self.shares)))
        return _spectrum_curve.with_units(self.alone, _spectrum_curve._units(every, exact=True))

    @cached_property
    def happens(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The numbers of the two events for no, one and two errors: for the lower end, and for the upper one."""
        least, most = (
            (0, *self.few.numbers(partial(self._missed, unknown))) for unknown in (False, True)
        )
        if not any(least):
            raise ValueError(
                "the answer is L for every one and every two errors, so the lower end would be 0"
            )
        return least, most

    @cached_property
    def polynomials(self) -> tuple[tuple[Decimal, ...], ...]:
        """k, K, f and F: the numbers for the powers of p, as (n, d) for n/10^d."""
        of = self.curve
        least, most = self.happens
        every = [*of.numbers, of.last]
        ends = []
        for some, up in ((least, False), ((*most, *every[len(most) :]), True)):
            values = [Fraction(n, of.unit**k) for k, n in enumerate(some)]
            ends.append(tuple(_spectrum_curve._rounded(x, 6, up) for x in values))
        return of.low, of.high, *ends

    # The file for Lean

    _rules = "KeptFew"

    @property
    def _also(self) -> list[str]:
        return super()._also + ["LogicalQ.RangedOnce"] + ["LogicalQ.SpectrumWide"] * self.alone.wide

    @property
    def _many(self) -> bool:
        """These circuits always have many places of errors."""
        return self.large

    @property
    def _ranged(self) -> str:  # type: ignore[override]
        """The proof of `between`, where the kernel looks only at the errors of each edge."""
        return f"Weighs.ranged_once {(len(self.between) - 1).bit_length()} (by decide +kernel)"

    @property
    def _answers(self) -> list[str]:
        """How many answers are known, as Lean prints it."""
        first, last = self.selected, self.graph.detectors - 1
        bits = f"s[{first}]" if first == last else f"s[{first}..{last}]"
        ones = sum(a for a, _ in self.known.values())
        return [
            f"a(s) ≔ 1 for {ones} values of {bits}, 0 for {len(self.known) - ones} others, and ? for the rest"
        ]

    @cached_property
    def _table(self) -> tuple[list[str], str, str]:
        """The table of the answers for Lean: its parts if there are several, the whole tree, and the proof about it from the proofs about its parts."""
        entries = [(word, a + 2 * self.search.code(some)) for word, (a, some) in self.known.items()]
        if not self.halved:
            return [], _few.tree(entries), "(by decide +kernel)"
        trees: list[str] = []

        def cut(some: list[tuple[int, int]], halved: int) -> tuple[str, str]:
            if not halved:
                trees.append(_few.tree(some))
                return f"answers{len(trees) - 1}", f"settled{len(trees) - 1}"
            k = len(some) // 2
            (left, one), (right, two) = cut(some[:k], halved - 1), cut(some[k + 1 :], halved - 1)
            tree = f"(.node {left} {some[k][0]} {some[k][1]} {right})"
            return tree, f"(FewTimes.entries_node {one} (by decide +kernel) {two})"

        return trees, *cut(entries, self.halved)

    def _settled(self, fuel: int) -> list[str]:
        """What the kernel checks about the answers, part by part if there are several."""
        first, search = self.selected, self.search
        trees, _, proof = self._table
        whole = f"theorem settled : FewTimes.answersK {self.graph.detectors} {first} {search.first} {search.least} {fuel} {search.near} {search.gap} S.weighs.graph between rows answers = true := "
        if not trees:
            return [f"{whole}{proof[1:-1]}"]
        behind = self.graph.detectors + 1 - search.first
        return [
            *(
                f"theorem settled{i} : FewTimes.entriesK {self.graph.detectors} {first} {search.first} {behind} {search.least} {fuel} {search.near} {search.gap} rows answers{i} = true := by decide +kernel"
                for i in range(len(trees))
            ),
            f"{whole}FewTimes.answers_parts (by decide +kernel) {proof}",
        ]

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        one, of, bits = self.alone, self.curve, _spectrum.BITS
        first, out = self._steps("steps", one.parts)
        trees, whole, _ = self._table
        rows = [f"[{', '.join(f'({w}, {m})' for w, m in row)}]" for row in self.search.rows]
        return (
            [],
            [
                f"/-- For each edge two whole numbers: for all p′ ≤ {self.top}, 2^16·ln((1 − P)/P) is between them, plus one μ ≥ 0 for all edges -/",
                f"def between : List (ℕ × ℕ) := {self.between}",
                f"/-- For each bit the edges that flip it: the first of their numbers, and what they flip. The bits are d[{self.search.first}..], L, and then the first ones of d. -/",
                f"def rows : List LerProof.Syndromes.Kind := {_lines(rows)}",
                "/-- a(s) for the values of the last bits that one or two errors give: the last digit in base 2 is the answer, and the others name edges that give it. -/",
                *(f"def answers{i} : Tree := {tree}" for i, tree in enumerate(trees)),
                f"def answers : Tree := {whole}",
            ],
            [
                f"/-! The sum over all sets of the first {self.selected} bits, one place after the other -/",
                *out,
                "-- the value at the largest p, and the digits",
                f"sum_tables most {_spectrum.WIDTH} {bits} {bits} {' '.join(first)}",
                f"{'wide_' * one.wide}digit_tables alone {one.width} {one.modulus} {one.digit} {' '.join(first)}",
                "/-- The places of the circuit are sorted for this sum: they are dealt to two lists, once for each number. -/",
                f"def deals : List ℕ := {_lines([str(x) for x in one.deals])}",
                "/-- The errors are sorted by their first bits in the same way. -/",
                f"def sorted : List ℕ := {_lines([str(x) for x in self.few.deals])}",
                "/-- The unit of the shares, the largest p, and how many places have each rate -/",
                f'def curve : Curved := ⟨"p", {of.unit}, {of.largest}, kinds, {[*of.units]}, shares⟩',
                f"theorem places : Noise.Spectrum.matched (Noise.Spectrum.cut {self.selected} shares) ({_joined(first)}) deals = true := by decide +kernel",
                *(
                    f"/-- **By the kernel**: one and two errors in the event {self._fails(i)} -/\n"
                    f"theorem {self._names('counted', i)} : FewTimes.eventK {self.selected} {self.graph.detectors} answers {str(bool(i)).lower()} curve.units sorted curve.shares {some[1]} {some[2]} = true := by decide +kernel"
                    for i, some in enumerate(self.happens)
                ),
            ],
        )

    def _fails(self, index: int) -> str:
        return "L(T) ≠ a(∂T)" if index else "a(∂T) ≠ ?, L(T) ≠ a(∂T)"

    def _numbers(self, index: int) -> tuple[str, str, str]:
        alone, of, some = self.alone, self.curve, self.happens[index]
        zero, kernel = f"∂T{self.zero.removeprefix('d')}", "(by decide +kernel)"
        y = f"(p/{of.unit})" if of.unit > 1 else "p"
        named = [
            f"{', '.join(name + str(k).translate(LOWERED) for k in range(len(x)))} = {', '.join(map(str, x))}"
            for name, x in (("N", of.numbers), ("A", some))
        ]
        proof = [
            f"H_few_numbers (c := curve) (first := {self.selected}) (D := {self.graph.detectors}) (kinds := {[*alone.units]}) (T := {[*alone.numbers]}) (b := {of.digit}) (ms := sorted) shared",
            f"    (Noise.Spectrum.zeros_numbers (X := {alone.unit * alone.largest}) (t := {_spectrum.BITS}) (b := {alone.digit}) places {kernel} {kernel} rfl {kernel} alone {kernel})",
            f"    rfl {kernel} {kernel} {kernel} {kernel} rfl {self._names('counted', index)}",
        ]
        return (
            f".numbers {str(bool(index)).lower()} {[*of.numbers]} {[*some]}",
            f"ℙ[ {zero} ] = P₀(p)·Σ Nₖ·{y}ᵏ,  ℙ[ {zero}, {self._fails(index)} ] = P₀(p)·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  {',  '.join(named)}",
            "\n".join(proof),
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        of, first, search = self.curve, self.selected, self.search
        kernel, zero = "(by decide +kernel)", f"∂T{self.zero.removeprefix('d')}"
        of_s, top = zero.replace("∂T", "s"), _tenths(Fraction(of.top[0], 10 ** of.top[1]))
        own, made = self._own
        most = max((search.bound(some) for _, some in self.known.values()), default=1)
        fuel = -(-most // search.least)
        f_K, F_k = '.div (.sums "p" f) (.sums "p" K)', '.div (.sums "p" F) (.sums "p" k)'
        low, high = (
            f"(top := ({of.top[0]}, {of.top[1]})) (line{i} V) (line7 V) {rates} (inside V h)"
            for i, rates in ((5, "rates"), (6, "rates'"))
        )
        weak = f"{kernel} rfl small (by decide) shared rfl (by simpa using inside V h) (line2 V) (line4 V)"
        every = f"(S := S) (c := curve) (like := assertion.range) (first := {first}) (V := V)"
        lines = [
            (".of .flow", flow, "H_flow_known (V := V) known shared"),
            (".of .takes", f"for one p′, ∀ s with {of_s}: {{ s = d }} D {{ c = L(C) for a C ∈ near(s, p′) }}", f"H_kept_range_class {every}"),
            (".of .own", own, f"H_kept_range_own {every} {made}"),
            (".known", f"∀ s with {of_s}, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s) if a(s) ≠ ?",
                "H_few_known settled rfl fitted_most ranged rfl small (by decide) (fun _ _ => by norm_num [S, Rate.at])\n    (fun V' made => ⟨here V' made.2.1, made.2.2 \"p\" (by decide)⟩)"),
            self._numbers(0),
            self._numbers(1),
            (f".of (.top (.num {of.top[0]} {of.top[1]}))", f"ℙ[ {zero} ] ≤ {top}  for p = {self.top}", f"H_kept_top {every} (q := ({of.top[0]}, {of.top[1]})) shared places rfl {kernel} most {kernel}"),
            ('.of (.often .ge (.curve "p" kinds k))', f"ℙ[ {zero} ] ≥ P₀(p)·k(p)", f"H_few_often_low {low}"),
            ('.of (.often .le (.curve "p" kinds K))', f"ℙ[ {zero} ] ≤ P₀(p)·K(p)", f"H_few_often_high {low}"),
            (f".given false .ge ({f_K})", f"ℙ[ {self._fails(0)} | {zero} ] ≥ f(p)/K(p)", f"H_few_given_low {low}"),
            (f".given true .le ({F_k})", f"ℙ[ {self._fails(1)} | {zero} ] ≤ F(p)/k(p)", f"H_few_given_high {high}"),
            (f".of (.bound .ge ({f_K}))", f"ℙ[ E | {zero} ] ≥ f(p)/K(p)", f"H_few_weaken_low {weak} (line10 V h)"),
            (f".of (.bound .le ({F_k}))", f"ℙ[ E | {zero} ] ≤ F(p)/k(p)", f"H_few_weaken_high {weak} (line11 V h)"),
        ]  # fmt: skip
        last = f"assertion found S curve assertion.range {first} answers"
        proved = _proved([(x, " V h" in x) for _, _, x in lines], last)
        proved[6] = proved[6].replace("(V : Values)", "(V : Values) (fits : assertion.data.Fits V)")
        return [
            *self._priced,
            *(f"def fact{i} : KeptFewFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard S.textForKeptFew assertion found assertion.range {first} answers = {_strings([*about, *self._about, *self._answers])}",
            f"#guard [{', '.join(f'fact{i}' for i in range(1, len(lines) + 1))}].map (·.text assertion found curve {first}) = {_strings([text for _, text, _ in lines])}",
            "",
            *self._made,
            "/-- **What the kernel has looked at**, for all p′ together: some edges give the answer of the table, and no set that gives the other one is about as light. This is about the graph alone. -/",
            *self._settled(fuel),
            *(
                f"theorem {self._names('rates', i)} : curve.fewRates {[*of.numbers]} {[*some]} {of.last} ({of.top[0]}, {of.top[1]}) k K f F = true := by decide +kernel"
                for i, some in enumerate(self.happens)
            ),
            "theorem inside (V : Values) (h : assertion.InRange V) : 0 ≤ V.number curve.x ∧ V.number curve.x ≤ 1 / curve.P := (Experiment.inside rfl V).1 h",
            "",
            *proved,
            *self._last(first, 8, 12),
        ]
