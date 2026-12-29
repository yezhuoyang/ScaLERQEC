"""One theorem for all p ≤ p₀, for a memory with noise at every operation: both ends of its rate, from the cases with two errors at most.

The assertion is that of `near.py`, but p is a name in it, and both ends are functions of p: (1 − M·p)·a·p² ≤ ℙ[ c ≠ L ] ≤ b·p² + c·p³. It is about every decoder whose edges are
at most δ heavier than a lightest set, for the weights ln((1 − P)/P) at this p. No decoder with fixed weights is one of them for every p, so the assertion names none.

Lean looks at all pairs of errors once, for the weights at p₀. With less noise every edge gets heavier by almost the same amount. So a set of edges that is lighter at p₀ than all sets
that give another answer, and has no more edges than they have, stays lighter. The published values of p follow from this theorem without another look at the pairs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property

import stim

from .curved import _fraction
from .few import _lightest, _rows
from .near import (
    _ERRORS,
    Near,
    _about,
    _edge,
    _lines,
    _number,
    _rate,
    _strings,
    _table,
    _tenths,
    one_round,
    per_round,
)

Kind = list[tuple[int, int]]
Entry = tuple[int, int, int]
UNIT = 1000
"""A factor of two in the odds of an edge has this weight."""
FEWEST = 4
"""Two errors are often fatal only if so many edges can flip the observable alone."""
PAIRS = 4_000
"""Lean looks at so many pairs in one computation. There is no room for a much longer one."""


@dataclass(frozen=True)
class Pairs:
    """What the kernel needs, and the numbers in both ends. A share is a multiple of p/L.

    Attributes:
        order: The detectors that count for the observable. The first one is bit 1, and the observable is bit 0.
        prices: For each edge two numbers for its weight, 0 if it does not count.
        lists: What the edges flip, with the higher number, with the lower one, and with 1.
        seen: What the errors of each place flip of these bits, and their shares.
        entries: The errors that flip the same as one: its share, what it flips, and the number of some edges that flip this.
        other: The sum of the pairs for which every close set gives another value.
        some: The sum of those for which one of them does, or where this is open.
        parts: Where a computation of Lean ends: before this entry, with these sums `some` and `other`.
    """

    order: list[int]
    prices: list[tuple[int, int]]
    lists: tuple[Kind, Kind, Kind]
    seen: list[Kind]
    entries: list[Entry]
    other: int
    some: int
    parts: list[tuple[int, int, int]] = field(default_factory=list)

    @cached_property
    def tables(self) -> tuple[list[Kind], list[Kind], list[Kind]]:
        """For each bit the edges that flip it, the lightest ones first."""
        bits = range(len(self.order) + 1)
        one, two, three = (
            [sorted(e for e in kind if e[1] >> b & 1) for b in bits] for kind in self.lists
        )
        return one, two, three

    @property
    def total(self) -> int:
        """The sum of all shares."""
        return sum(k for kind in self.seen for _, k in kind)


@dataclass(frozen=True)
class RangedAt:
    """A published value of p, with the ends that the curve has there. It is a theorem in the file of the curve.

    Attributes:
        name: The name of the theorem.
        of: The theorem for all p.
        p: This value.
    """

    name: str
    of: Ranged
    p: Fraction

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends, with seven digits."""
        low, high = self.of.ends(self.p)
        ten = 10 ** (6 - math.floor(math.log10(low)))
        return Fraction(math.floor(low * ten), ten), Fraction(math.ceil(high * ten), ten)

    @cached_property
    def round_(self) -> tuple[Fraction, Fraction]:
        """Both ends for one round and one copy."""
        return one_round(*self.ends, self.of.rounds)

    @cached_property
    def printed(self) -> tuple[Fraction, Fraction]:
        """Both ends in the unit of the paper."""
        return self.ends if self.of.copies is None else per_round(self.round_, self.of.copies)

    @property
    def low(self) -> Fraction:
        """The lower end for a shot."""
        return self.ends[0]

    @property
    def high(self) -> Fraction:
        """The upper end for a shot."""
        return self.ends[1]

    @property
    def what(self) -> str:
        """What both ends of `printed` are about, in the unit of the paper."""
        return self.of.what

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return self.of.decoders

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        return self.of._spec(self.name, f"p = {self.p}", self._says)

    @property
    def _says(self) -> str:
        return f"{{ {_tenths(self.low)} ≤ ℙ[ c ≠ L ] ≤ {_tenths(self.high)} }}"

    @property
    def says(self) -> list[str]:
        """The statements for Lean, and next to each one the name of its theorem."""
        out = [f"Stated.at{self.name}.HoldsForNear Stated.S.weighs Stated.S.δ"]
        if self.of.copies is not None:
            out.append(f"Stated.InUnit{self.name}")
        return out

    @property
    def names(self) -> list[str]:
        """The names of the theorems."""
        return [f"Stated.{self.name}", f"Stated.unit_{self.name}"][: len(self.says)]

    @property
    def lean(self) -> list[str]:
        """The theorem, with numbers as ends. It follows from the one for every p."""
        name, p = self.name, self.p
        x, value = _rate(p), f"{p.numerator} / {p.denominator}"
        given = f'[[{x}, .name "p", {x}]]'
        ends = f"[(.ge, {_number(self.low)}), (.le, {_number(self.high)})]"
        lines = [
            "",
            f'def at{name} : Experiment {self.of._qubits} := {{ assertion with range := {given}, ends := {ends}, name := "{name}" }}',
            f"#guard at{name}.textForNear {_rate(self.of.delta)} = {_strings(self.spec.splitlines())}",
            f'theorem value{name} (V : Values) (h : at{name}.InRange V) : V.number "p" = {value} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => le_antisymm b a",
            f"/-- **{name}**: one value of p -/",
            f"theorem {name} : at{name}.HoldsForNear S.weighs S.δ :=",
            f"  {self.of.name}.at _ _ _ (by decide +kernel) (fun V h r hr => by",
            "    obtain rfl := List.mem_singleton.1 hr",
            f"    have := value{name} V h",
            "    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]",
            "    values",
            "    rw [this]; norm_num)",
            "  fun V h => by",
            f"    have := value{name} V h",
            "    refine List.forall_mem_cons.2 ⟨⟨_, .head _, .inl ⟨rfl, rfl, ?_⟩⟩, List.forall_mem_cons.2 ⟨⟨_, .tail _ (.head _), .inr ⟨rfl, rfl, ?_⟩⟩, List.forall_mem_nil _⟩⟩ <;>",
            "      (values; simp only [decimal, this]; norm_num)",
        ]
        if self.of.copies is None:
            return lines
        less, more = map(_fraction, self.round_)
        both = " ".join(map(_fraction, (*self.ends, *self.printed)))
        return [
            *lines,
            "/-- The same in the unit of the paper -/",
            f"def InUnit{name} : Prop := PerRound {self.of.rounds} {self.of.copies} {both}",
            f"theorem unit_{name} : InUnit{name} := perRound_between (less := {less}) (more := {more}) (by decide +kernel)",
        ]


@dataclass(frozen=True)
class Ranged(Near):
    """The assertion for every value from `least` to `p`, which is the end of the range.

    Attributes:
        least: Where the range begins. For p = 0 there are no weights.
        published: The published values of p, by the names of their theorems.
        parts: Every share is a multiple of p divided by this number.
    """

    least: Fraction = Fraction(1, 10**9)
    published: dict[str, Fraction] = field(default_factory=dict, hash=False)
    parts: int = 15

    large = True
    claim = "Stated.assertion.HoldsForNear Stated.S.weighs Stated.S.δ"

    @cached_property
    def points(self) -> dict[Fraction, RangedAt]:
        """The theorems with numbers, by the value of p."""
        return {p: RangedAt(name, self, p) for name, p in self.published.items()}

    @property
    def top(self) -> Fraction:
        """The largest p."""
        return self.p

    @cached_property
    def shares(self) -> list[Kind]:
        """For each place of an error what its errors flip, with their shares of p/parts."""
        rows = [[(v, r * self.parts / self.p) for v, r in row] for row in self._errors.shares]
        if any(k.denominator > 1 for row in rows for _, k in row):
            raise ValueError(f"p/{self.parts} is no common unit of the shares")
        return [[(v, int(k)) for v, k in row] for row in rows]

    @cached_property
    def split(self) -> list[list[int]]:
        """Which edges an error is."""
        return [list(row) for row in self._errors.split]

    @cached_property
    def edges(self) -> list[tuple[list[int], int, int]]:
        """The edges as Stim lists them. Their weights are other numbers for every p."""
        return [(list(at), flips, 0) for at, flips in self._errors.ends]

    @property
    def unseen(self) -> list[tuple[list[int], int, int]]:
        """The edges that flip no detector."""
        return [e for e in self.edges if not e[0]]

    @cached_property
    def pairs(self) -> Pairs:
        """The search."""
        order = self._side
        bit = {d: 2 << j for j, d in enumerate(order)}
        detectors = len(self.bits[0])

        def seen(v: int) -> int:
            return sum(b for d, b in bit.items() if v >> d & 1) | v >> detectors & 1

        numbers = [0] * len(self.edges)
        for row in self.within:
            for edges, k in row:
                for i in range(len(numbers)):
                    numbers[i] += k * (edges >> i & 1)
        prices, kinds = [], []
        for (at, flips, _), k in zip(self.edges, numbers, strict=True):
            e = sum(bit.get(d, 0) for d in at) | flips
            low = high = 0
            if e:
                q = k * self.p / self.parts
                low = _power(1 / q - 1, up=False)
                high = _power(1 / (q * (1 - q)), up=True)
                kinds.append((low, high, e))
            prices.append((low, high))
        lists = (
            [(256 * high + 1, e) for _, high, e in kinds],
            [(low, e) for low, _, e in kinds],
            [(1, e) for *_, e in kinds],
        )
        found = Pairs(order, prices, lists, [_squeezed(r, seen) for r in self.shares if any(seen(v) for v, _ in r)], [], 0, 0)  # fmt: skip
        if _cut(Fraction(found.total, self.parts), 1, up=True) * self.p >= 1:
            raise ValueError(f"with p = {self.p} there are too many errors, so take a smaller p")
        above, below, ones = found.tables
        fewest = _lightest(ones, 1, FEWEST + 1)
        if fewest > FEWEST:
            raise ValueError(
                f"{FEWEST} edges are not enough to flip L and no detector, so it is for smaller patches"
            )
        near = self.tolerance[0]
        known: dict[int, str] = {}

        def judge(v: int) -> str:
            if v not in known:
                known[v] = "open"
                for x, name in ((v, "same"), (v ^ 1, "other")):
                    weight, many = divmod(_lightest(above, x, 1 << 30), 256)
                    if _lightest(below, x ^ 1, weight + near) > weight + near and (
                        not many or _lightest(ones, x ^ 1, many - 1) == many
                    ):
                        known[v] = name
                        break
            return known[v]

        flipped: dict[int, int] = {}
        for v, k in reversed([x for row in found.seen for x in row]):
            flipped[v] = flipped.get(v, 0) + k
        if judge(0) != "same" or any(judge(v) != "same" for v in flipped):
            raise ValueError(f"{self.name}: one error alone is not settled")
        items, other, some = [*flipped.items()], 0, 0
        parts, todo = [(0, 0, 0)], PAIRS
        for i, (v, a) in enumerate(items):
            if (todo := todo - (len(items) - i)) < 0:
                parts.append((i, some, other))
                todo = PAIRS
            for w, b in items[i + 1 :]:
                verdict = judge(v ^ w)
                other += a * b * (verdict == "other")
                some += a * b * (verdict != "same")
        entries = [(k, v, _lightest(above, v, 1 << 30)) for v, k in items]
        return Pairs(
            order,
            prices,
            lists,
            found.seen,
            entries,
            other,
            some,
            [*parts, (len(items), some, other)],
        )

    @property
    def _side(self) -> list[int]:
        side = {d for at, flips, _ in self.edges if flips for d in at}
        while more := {d for at, _, _ in self.edges if side & {*at} for d in at} - side:
            side |= more
        last = {d: max(self.bits[0][d]) for d in side}
        return sorted(side, key=lambda d: (last[d], d))

    @property
    def tolerance(self) -> tuple[int, int]:
        """`delta` in the unit of the weights here."""
        near = math.ceil(self.delta * UNIT * 10**12 / 693147180559)
        return near, near

    @cached_property
    def numbers(self) -> tuple[Fraction, Fraction, Fraction, Fraction]:
        """M, a, b and c in (1 − M·p)·a·p² ≤ ℙ[ c ≠ L ] ≤ b·p² + c·p³, with few digits."""
        found, n = self.pairs, self.parts
        return (
            _cut(Fraction(found.total, n), 1, up=True),
            _cut(Fraction(found.other, n**2), 1, up=False),
            _cut(Fraction(found.some, n**2), 1, up=True),
            _cut(Fraction(found.total**3, 6 * n**3), 0, up=True),
        )

    def ends(self, p: Fraction) -> tuple[Fraction, Fraction]:
        """Both ends at this value of p."""
        many, a, b, c = self.numbers
        return (1 - many * p) * a * p**2, b * p**2 + c * p**3

    @property
    def low(self) -> Fraction:
        """The lower end for the largest p."""
        return self.ends(self.p)[0]

    @property
    def high(self) -> Fraction:
        """The upper end for the largest p."""
        return self.ends(self.p)[1]

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return f"every one whose set of edges is at most {self.delta} heavier than a lightest one"

    @property
    def formulas(self) -> tuple[str, str]:
        """Both ends as people read them."""
        many, a, b, c = map(_plain, self.numbers)
        return f"(1 − {many}·p)·{a}·p²", f"{b}·p² + {c}·p³"

    @property
    def _says(self) -> tuple[str, str]:
        return "{ " + " ≤ ℙ[ c ≠ L ] ≤ ".join(self.formulas) + " }", ""

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        return self._spec(self.name, f"{self.least} ≤ p ≤ {self.p}", self._says[0])

    def _spec(self, name: str, values: str, event: str) -> str:
        """The text for this range and these ends."""
        lines = super().spec.splitlines()
        lines[0], lines[1], lines[3] = f"theorem {name} (p : ℝ)", values, event
        i = next(i for i, x in enumerate(lines) if x.startswith("c ← D(d)"))
        lines[i] = "c ← D(d), for every decoder D with"
        return "\n".join(lines)

    # The file for Lean

    @cached_property
    def _found(self) -> list[str]:
        """What the kernel checks about the pairs."""
        found = self.pairs
        above, below, _ = found.lists
        size, mp, mm = len(self.bits[0]), min(w for w, _ in above), min(w for w, _ in below)
        near = self.tolerance[0]
        high = 1 + 2 * max(w for *_, w in found.entries)
        top = high // 256 + near + 1
        fuel = max(-(-high // mp), -(-top // mm))
        kinds = "List LerProof.Syndromes.Kind"
        judge = f"(Few.judges table1 table2 table3 {fuel} {near} {high} {top})"
        end = f"{self.p.denominator * self.parts}"
        rows = [
            f"({_edge(*e)}, {low}, {high})"
            for e, (low, high) in zip(self.edges, found.prices, strict=True)
        ]
        kernel = "by decide +kernel"
        return [
            "/-- The detectors that count for L -/",
            f"def side : List ℕ := {found.order}",
            f"/-- The edges. Each one that counts has two numbers for {UNIT}·log₂ of its odds (1 − P)/P at the end of the range, one below and one above. -/",
            f"def edges : List Few.Row := {_lines(rows)}",
            f"theorem same_edges : edges.map (·.1) = graph := {kernel}",
            f"theorem sided : Few.sided side edges = true := {kernel}",
            "/-- What the edges flip that counts, with the higher number, with the lower one, and with 1 -/",
            *(
                f"def light{i} : LerProof.Syndromes.Kind := {kind}"
                for i, kind in enumerate(found.lists, 1)
            ),
            *(
                f"theorem light_is{i} : Few.side side {f} edges = light{i} := {kernel}"
                for i, f in enumerate(("Few.counted", "(·.1)", "(fun _ => 1)"), 1)
            ),
            "/-- For each bit the edges that flip it -/",
            *(
                f"def table{i} : {kinds} := {_rows(table)}"
                for i, table in enumerate(found.tables, 1)
            ),
            *(
                f"theorem listed{i} : Few.listed {least} light{i} table{i} = true := {kernel}"
                for i, least in enumerate((mp, mm, 1), 1)
            ),
            "/-- What the errors of each place flip that counts -/",
            f"def seen : Shares := {_table(found.seen)}",
            f"theorem squeezed : Few.squeezed (fun v => LerProof.Syndromes.look side (v % 2 ^ {size}) (v / 2 ^ {size})) shares = seen := {kernel}",
            f"theorem fair : (shares.all fun r => Nat.ble (Curves.rate r * {self.p.numerator}) {end}) = true := {kernel}",
            f"theorem strict : (seen.all fun r => Nat.blt (Curves.rate r * {self.p.numerator}) {end}) = true := {kernel}",
            "/-- The errors that flip the same as one: its share, what it flips, and the number of some edges that flip this -/",
            f"def entries : List Few.Entry := {found.entries}",
            f"theorem tally : seen.flatten.foldr (fun x l => Few.put x.1 x.2 l) [] = Few.flat entries := {kernel}",
            f"theorem total : (seen.map Curves.rate).sum = {found.total} := {kernel}",
            f"theorem closed : Few.closed seen entries = true := {kernel}",
            f"theorem nothing : {judge} 0 1 true false false = true := {kernel}",
            f"theorem singles : Few.allSame {judge} entries = true := {kernel}",
            *_summed(found, judge),
            f"def within : Shares := {_table(self.within)}",
            f"theorem fitted : Weighs.fits ⟨graph, split, .near {_rate(self.delta)}⟩ {end} {size} shares within = true := Weighs.fits_of {size + 1} ({kernel})",
            f"theorem prices : Few.prices side {UNIT} {self.p.numerator} {end} within 0 edges = true := {kernel}",
            "/-- What the kernel has to know about the edges and the errors -/",
            f'def S : Ranged := {{ weighs := ⟨graph, split, .near {_rate(self.delta)}⟩, δ := {_rate(self.delta)}, names := names, value := .name "p", L := {self.parts}, '
            f"m := {self._much}, α := {self.p.numerator}, β := {self.p.denominator}, shares := shares }}",
            "def K : TwoErrors where",
            f"  sel := side\n  unit := {UNIT}\n  κ := {near}\n  den := {end}\n  within := within\n  rows := edges",
            "  lists := (light1, light2, light3)\n  tables := (table1, table2, table3)",
            f"  mp := {mp}\n  mm := {mm}\n  fuel := {fuel}\n  high := {high}\n  top := {top}",
            f"  seen := seen\n  entries := entries\n  total := {found.total}\n  low := {found.other}\n  most := {found.some}",
            f"theorem checked : K.Checked S {size} where",
            "  fits := fitted\n  range := by decide\n  unit := by decide\n  rows := same_edges\n  short := by decide +kernel\n  sided := sided\n  prices := prices",
            "  above := light_is1\n  below := light_is2\n  ones := light_is3\n  table₁ := listed1\n  table₂ := listed2\n  table₃ := listed3\n  high := by decide\n  top := by decide",
            "  seen := squeezed\n  fair := fair\n  strict := strict\n  tally := tally\n  nothing := nothing\n  singles := singles\n  closed := closed\n  total := total\n  pairs := summed",
        ]

    @property
    def _much(self) -> int:
        """The largest share of a place."""
        return max(sum(k for _, k in row) for row in self.shares)

    @property
    def _both(self) -> tuple[str, str]:
        """Both ends for Lean."""
        many, a, b, c = map(_number, self.numbers)
        p, two, three = '(.name "p")', "(.num 2 0)", "(.num 3 0)"
        return (
            f"(.mul (.mul (.sub (.num 1 0) (.mul {many} {p})) {a}) (.pow {p} {two}))",
            f"(.add (.mul {b} (.pow {p} {two})) (.mul {c} (.pow {p} {three})))",
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        """The lines of the derivation, as Lean prints them, each with its proof, and then the theorem for every p."""
        (low, high), (low_text, high_text) = self._both, self.formulas
        small, large = _rate(self.least), _rate(self.p)
        sums = "checked (inside V h) (room V) rfl"
        weak = "(by decide +kernel) rfl small (inside V h) fair (H_class_curve)"
        lines = [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (".takes", "∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }", "H_class_curve"),
            (f".every {low}", f"ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ {low_text}",
             f"H_pairs_every {sums} (by have := value V h; simp only [K, S]; values; simp only [decimal]; exact curve_low (by linarith) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by linarith))"),
            (f".some {high}", f"ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ {high_text}",
             f"H_pairs_some {sums} (by have := value V h; simp only [K, S]; values; simp only [decimal]; exact curve_high (by linarith) (by norm_num) (by norm_num) (by norm_num))"),
            (f".bound .ge {low}", f"ℙ[E] ≥ {low_text}", f"H_weaken_curve_every {weak} (line3 V h)"),
            (f".bound .le {high}", f"ℙ[E] ≤ {high_text}", f"H_weaken_curve_some {weak} (line4 V h)"),
        ]  # fmt: skip
        names = ", ".join(f"fact{i}" for i in range(1, len(lines) + 1))
        text = [text for _, text, _ in lines]
        proofs = []
        for i, (*_, proof) in enumerate(lines, 1):
            h = " (h : assertion.InRange V)" * (i > 2)
            proofs += [
                f"theorem line{i} (V : Values){h} : fact{i}.Holds assertion found S V :=",
                f"  {proof}",
                "",
            ]
        return [
            *(f"def fact{i} : RangedFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard S.text assertion = {_strings(_about(self, about))}",
            f"#guard [{names}].map (·.text assertion found) = {_strings(text)}",
            f'theorem value (V : Values) (h : assertion.InRange V) : 1 / {self.least.denominator} ≤ V.number "p" ∧ V.number "p" ≤ {self.p.numerator} / {self.p.denominator} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => ⟨a, b⟩",
            "theorem inside (V : Values) (h : assertion.InRange V) : S.Inside assertion V where",
            "  names := by simp [S, names, Terms.Right, Rate.at, assertion]; rfl",
            '  pos := by have := (value V h).1; show 0 < V.number "p"; linarith',
            '  le := by have := (value V h).2; show V.number "p" ≤ _; simpa [S] using this',
            "  pos' := by decide",
            "  δ₀ := by simp only [S]; values; norm_num",
            "theorem room (V : Values) : S.δ.at (assertion.noise.values V) * K.unit ≤ K.κ * (693147180559 / 1000000000000) := by simp only [S, K]; values; norm_num",
            "theorem decimal (V : Values) (k d : ℕ) : (Rate.num k d).at V = k / 10 ^ d := rfl",
            "theorem small : (graph.all fun g => decide (g.obs < 2)) = true := by decide +kernel",
            "",
            *proofs,
            f"/-- **{self.name}**, from these lines, by Born's rule: every p from {small} to {large} -/",
            f"theorem {self.name} : assertion.HoldsForNear S.weighs S.δ :=",
            "  assertion.holds_ranged found S same known shared Noise.Checked.fits fitted (by decide) reaches inside",
            "    (fun V h => List.forall_mem_cons.2 ⟨line5 V h, List.forall_mem_cons.2 ⟨line6 V h, List.forall_mem_nil _⟩⟩) right",
            *(line for one in self.points.values() for line in one.lean),
            "",
        ]

    @property
    def _qubits(self) -> int:
        return len(self.noisy(self.plain).resting)

    @property
    def lean(self) -> str:
        """The file: the memory, the noise, and the theorems. There is no decoder in it."""
        bare = stim.Circuit(
            "\n".join(
                str(op)
                for op in self.plain
                if op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
            )
        )
        texts = [self._memory, str(self.noisy(bare).proof.lean)]
        imports = dict.fromkeys(
            x for text in texts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        memory, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in texts
        )
        others, reached = self.forest
        results, logical = self.bits
        size = len(results)
        start = [
            *imports,
            "import LogicalQ.RangedLines",
            "import LogicalQ.WeighsFast",
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            memory,
            "",
            noise,
            "",
            "namespace LogicalQ.Stated",
            "open Noise",
            "/-- The edges. A weight is no part of them here, because it is another number for every p. -/",
            f"def graph : DecoderProof.Graph := {_lines([_edge(*e) for e in self.edges])}",
            "/-- Which edges an error is. -/",
            f"def split : List (List ℕ) := {self.split}",
            "/-- The assertion. -/",
            f"def assertion : Experiment {self._qubits} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[{_rate(self.least)}, .name "p", {_rate(self.p)}]]',
            "  input := []",
            "  event := .unequal (.is (.all 3)) (.is (.all 0))",
            f"  ends := [(.ge, {self._both[0]}), (.le, {self._both[1]})]",
            f'  runs := [{{ calls := [{{ returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], '
            f"program := .memory LogicalQ.Checked.memory {self.rounds} }}] }}]",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            f"  reads := {self.reads}",
            '  answer := ("c", 1)',
            "",
            "/-- What the proof uses. -/",
            "def found : Found where",
            "  given := (clean (unroll Noise.Checked.circuit)).map fun _ => []",
            f"  asked := {{ bits := {results}, parts := [⟨[], {logical}, [0]⟩], event := .unequal 0 }}",
            "  operators := []",
            "  places := []",
            "  errors := 1",
            "  parts := 1",
            '  parameter := "p"',
            f"  most := ({self.p.numerator}, {self.p.denominator})",
            "  graph := graph",
            "",
            "-- This text is the one that people read.",
            f"#guard assertion.textForNear {_rate(self.delta)} = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            f"/-- For each place of an error: what its errors flip, and their shares of p/{self.parts}. -/",
            f"def shares : Shares := {_table(self.shares)}",
            'def names : Terms := [("p", 1, 1, 1)]',
            f"theorem shared : found.shared assertion names {self.parts} {self._much} {self.p.numerator} {self.p.denominator} shares = true := by decide +kernel",
            "/-- The edges in another order: each of the first ones brings a new detector -/",
            f"def forest : DecoderProof.Graph := {_lines([_edge(*e) for e in others])}",
            "theorem order' : graph.Perm forest := by decide +kernel",
            f"theorem reaches : ∀ s < 2 ^ {size}, ∃ T, graph.syndrome T = s := reached (forest := {reached}) order' (by decide +kernel)",
            "theorem right : assertion.Right := Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel)",
            *self._found,
            *self._derived(
                f"{{ any state }} L, s, e ← {self.title}(0) with errors T {{ d = ∂T, L(T) = L }}",
                ["E ≔ c ≠ L", *_ERRORS, "L(T) ≔ 1 if T changes whether c = L, otherwise 0"],
            ),
            *(f"#print axioms {name}" for name in (self.name, *self.published)),
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(start)


def _squeezed(row: Kind, seen: Callable[[int], int]) -> Kind:
    """The errors of one place by what they flip that counts, in the order of `Few.squeeze`."""
    out: dict[int, int] = {}
    for v, k in reversed(row):
        if e := seen(v):
            out[e] = out.get(e, 0) + k
    return [*out.items()]


def _power(x: Fraction, up: bool) -> int:
    """``UNIT·log₂(x)``, rounded: the largest k with 2^k ≤ x^UNIT, or the smallest one with 2^k ≥ x^UNIT."""
    above, below = x.numerator**UNIT, x.denominator**UNIT
    k = above.bit_length() - below.bit_length() - 1
    while below << (k + 1) <= above:
        k += 1
    return k + (up and below << k < above)


def _cut(x: Fraction, digits: int, up: bool) -> Fraction:
    ten = 10**digits
    return Fraction(math.ceil(x * ten) if up else math.floor(x * ten), ten)


def _plain(x: Fraction) -> str:
    """The number as Lean prints it"""
    return str(x) if x.denominator == 1 else _tenths(x)


def _summed(found: Pairs, judge: str) -> list[str]:
    """All pairs of errors, one part after the other."""
    lines, proof, rest = ["/-- All pairs of errors -/"], "", "entries"
    steps = [*zip(found.parts, found.parts[1:], strict=False)]
    for i, ((a, x, y), (b, some, other)) in enumerate(steps, 1):
        last = i == len(steps)
        what = f"Few.{'allPairs' if last else 'firstPairs'} {judge}"
        ok = f"(fun x y => Bool.rec false (Nat.ble {other} y) (Nat.ble x {some}))"
        of = f"{rest} {ok}" if last else f"{ok} {b - a} {rest}"
        lines.append(f"theorem summed{i} : {what} {of} {x} {y} = true := by decide +kernel")
        proof += f".all summed{i}" if last else f".part {b - a} summed{i} ("
        rest = f"({rest}.drop {b - a})"
    proof += ")" * (len(steps) - 1)
    return [
        *lines,
        f"theorem summed : Few.Summed {judge} entries 0 0 {found.some} {found.other} := {proof}",
    ]
