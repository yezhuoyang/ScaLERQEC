"""The rate of a memory for every decoder that is close to a lightest set of edges, as a file for Lean.

The assertion has the memory as a program in LogicalQ, its noise at one value of p, and both ends of ℙ[ c ≠ L ]. The decoder that it names is Blossom,
and the ends are true for every other one, too, whose edges are at most δ heavier than a lightest set of edges with the same detectors. An edge with
the probability P weighs ln((1 − P)/P). So a decoder that rounds these weights in its own way is not excluded.

Python finds the numbers in this file: what each error flips, the weights, and the sum over all patterns of detectors. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np
import stim

from ... import decoders
from ...certify import _masks, _model, _strip, _syndromes
from ...decoder_lean import CircuitProof
from ...decoder_names import Graph, weight_of
from ...language.expressions import Number
from ...logicalq import Noise, Trial
from ...logicalq._noise_on import NoisyCircuit
from ..edges import Edges, edges_of
from ..ends import ended
from .form import HOLDS, MEMORY, Form

SCALE = 1 << 20
_SCALE = "2 ^ 20"
"""The weights in the sum are whole numbers, round(SCALE·ln((1 − P)/P))."""

Shares = list[list[tuple[int, int]]]
"""For each place of an error: what its errors flip or which edges they are, as bits, and their shares."""
MOST = 20
"""A theorem with more detectors than this is checked in parts."""
MANY = 1500
"""With more places of errors than this, the tables have the places of the bits of each set, and two lists of errors are sorted before they are compared."""
USUAL = 64
"""So many detectors may fire in the usual program of `Blossom`. For more of them it gets a larger limit."""
Edge = tuple[list[int], int, int]
"""The detectors of an edge, its observables as bits, and its weight."""


UNIT = """
namespace LogicalQ.Paper
/-- **The unit of the paper**: it prints 1 − ((1 + (1 − 2·P)^(1/«rounds»))/2)^«copies» for the probability P of a failure in «all» rounds, the rate at which «any» fails
in «part». The formula is increasing, so both ends of P give both ends of this number. -/
def InUnit : Prop := ∀ P : ℝ, «low» ≤ P → P ≤ «high» →
  «a» ≤ 1 - ((1 + (1 - 2 * P) ^ (1 / «rounds» : ℝ)) / 2) ^ «copies» ∧ 1 - ((1 + (1 - 2 * P) ^ (1 / «rounds» : ℝ)) / 2) ^ «copies» ≤ «b»
theorem unit : InUnit := fun P low high => by
  have pos : (0 : ℝ) ≤ 1 - 2 * P := by linarith [(by norm_num : («high» : ℝ) ≤ 1 / 2)]
  obtain ⟨t, t₀, root, is⟩ : ∃ t : ℝ, 0 ≤ t ∧ t ^ «rounds» = 1 - 2 * P ∧ (1 - 2 * P) ^ (1 / «rounds» : ℝ) = t :=
    ⟨_, Real.rpow_nonneg pos _, by rw [← Real.rpow_natCast, ← Real.rpow_mul pos]; norm_num, rfl⟩
  rw [is]
  have small : t ≤ 1 - 2 * «less» := le_of_pow_le_pow_left₀ (n := «rounds») (by norm_num) (by norm_num) (root.trans_le (by norm_num; linarith))
  have large : 1 - 2 * «more» ≤ t := le_of_pow_le_pow_left₀ (n := «rounds») (by norm_num) t₀ (le_of_le_of_eq (by norm_num; linarith) root.symm)
  have up := pow_le_pow_left₀ (by linarith) (by linarith : (1 + t) / 2 ≤ 1 - «less») «copies»
  have down := pow_le_pow_left₀ (by norm_num) (by linarith : 1 - «more» ≤ (1 + t) / 2) «copies»
  norm_num at up down ⊢
  constructor <;> linarith
end LogicalQ.Paper
"""


def _unit(of: Near) -> str:
    """The theorem about the unit of the paper."""
    text = UNIT
    values: dict[str, Fraction | int] = {
        "low": of.low,
        "high": of.high,
        "a": of.printed[0],
        "b": of.printed[1],
        "less": of.round_[0],
        "more": of.round_[1],
        "rounds": of.pieces,
        "copies": of.copies or 1,
        "all": of.rounds,
    }
    for name, value in values.items():
        text = text.replace(f"«{name}»", _fraction(value))
    any_ = f"any of {of.copies} copies" if of.copies != 1 else "the memory"
    part = f"{of.rounds // of.cells} of them" if of.cells else "one round"
    return text.replace("«any»", any_).replace("«part»", part)


def _fraction(x: Fraction | int) -> str:
    return str(x) if x == int(x) else f"({x})".replace("/", " / ")


@dataclass(frozen=True)
class Near(Form):
    """An assertion about a memory with two or more rounds, for every decoder that is at most `delta` heavier than a lightest set of edges.

    Attributes:
        name: The name of the theorem.
        trial: The memory, a trial of `memory_program`.
        noise: Its noise. The value of p is in it.
        p: The same value.
        rounds: How many rounds the memory has.
        unit: The shares of the errors are whole numbers divided by this.
        delta: How much heavier than a lightest set the edges of a decoder may be.
        copies: If the paper does not print P = ℙ[ c ≠ L ] but 1 − ((1 + (1 − 2·P)^(1/rounds))/2)^copies, the rate at which any of so many copies fails
            in one round. The formula is the paper's, and it assumes that rounds and copies are independent.
        cells: If the paper gives the rate for some rounds together, so many of these parts has the memory: 3 for nine rounds, if the rate is for three of them.
            It takes the place of the rounds in the formula.
        scale: The weights of `Blossom` are round(scale·ln((1 − P)/P)), and the sum has the same ones. If it is not given, Blossom has its usual
            weights, and the sum has finer ones. For more than 20 detectors the usual ones are too coarse, and to compare the two takes too long.
    """

    name: str
    trial: Trial
    noise: Noise
    p: Fraction
    rounds: int
    unit: int
    delta: Fraction = Fraction(1, 100)
    copies: int | None = None
    scale: int | None = None
    cells: int = field(default=0, kw_only=True)

    @property
    def pieces(self) -> int:
        """How many equal parts the memory has, if the unit of the paper is the rate of one of them."""
        return self.cells or self.rounds

    @property
    def large(self) -> bool:
        """Whether Lean checks the file in parts, see `parts.py`. One run would need too much memory."""
        return self.graph.detectors > MOST

    @property
    def _many(self) -> bool:
        return self.large and len(self.shares) > MANY

    @property
    def title(self) -> str:
        """``Memory(3, 3, 2)``: the program with its numbers."""
        program = self.trial.program
        return f"{program.definition.name}({', '.join(map(str, program.numbers.values()))})"

    @cached_property
    def plain(self) -> stim.Circuit:
        """The memory without noise."""
        return self.trial.circuit().flattened()

    def noisy(self, circuit: stim.Circuit) -> NoisyCircuit:
        """This circuit with the noise. A rule ``at round`` is about the qubits of the code, before each round."""
        return self.noise.on(self._marked(circuit) if "round" in self.noise.marks else circuit)

    def _marked(self, circuit: stim.Circuit) -> stim.Circuit:
        """The circuit with a mark where each round of the program begins: before it prepares its first ancillas."""
        code, out, begins, ready = [q for q, _ in self._block], stim.Circuit(), 0, True
        for op in circuit:
            prepares = op.name in ("R", "RX", "RY")
            qubits = [t.value for t in op.targets_copy()] if prepares else []
            ready |= op.name.startswith("M")
            if ready and (ancillas := [q for q in qubits if q not in code]):
                if own := [q for q in qubits if q in code]:
                    out.append(op.name, own)
                out.append("I_ERROR", code, tag="round")
                out.append(op.name, ancillas)
                begins, ready = begins + 1, False
            else:
                out.append(op)
        if begins != self.rounds:
            raise ValueError(f"{self.name}: {begins} of {self.rounds} rounds begin with ancillas")
        return out

    @cached_property
    def graph(self) -> Graph:
        """The edges, with the whole numbers that `Blossom` has as weights."""
        return Graph.of(self._model, *([self.scale] if self.scale else []))

    @property
    def _model(self) -> stim.DetectorErrorModel:
        """What `Blossom` gets. Stim adds up small probabilities of errors that flip the same, and `edges_of` has the exact value."""
        if self.scale:
            return self._errors.model()
        return self.noised.detector_error_model(decompose_errors=True)

    @property
    def _unit(self) -> tuple[int, str]:
        """The weights in the sum are round(unit·ln((1 − P)/P)). Here is this unit, and what it is in Lean."""
        return (self.scale, str(self.scale)) if self.scale else (SCALE, _SCALE)

    @cached_property
    def unseen(self) -> list[Edge]:
        """The errors that flip L and no detector, together as an edge without ends. The graph of `Blossom` does not have it, because it is in no lightest set."""
        scale = [self.scale] if self.scale else []
        return [
            ([], flips, weight_of(float(p), *scale))
            for (at, flips), p in zip(self._errors.ends, self._errors.chances, strict=True)
            if not at
        ]

    @cached_property
    def edges(self) -> list[Edge]:
        """The edges: detectors, what they flip, and their weights."""
        return self.unseen + [
            (list(at), int(flips), int(weight)) for at, flips, weight in self.graph.edges
        ]

    link = MEMORY

    @property
    def needs(self) -> Sequence[str]:
        """For the unit of the paper the file needs real powers."""
        return () if self.copies is None else ("Mathlib.Analysis.SpecialFunctions.Pow.Real",)

    @property
    def more(self) -> str:
        """The theorem about the unit of the paper."""
        return "" if self.copies is None else _unit(self)

    @property
    def claims(self) -> list[str]:
        """Both ends of ℙ[ c ≠ L ], and the same in the unit of the paper."""
        return [HOLDS, "InUnit"][: 1 + (self.copies is not None)]

    @property
    def proofs(self) -> list[str]:
        """The names of the proofs."""
        return [f"Stated.{self.name}", "unit"][: len(self.claims)]

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        low, high = map(float, self.printed)
        return f"{low:.7e} ≤ {self.what} ≤ {high:.7e}"

    """What the theorem says, in Lean."""

    @property
    def _graph(self) -> str:
        """The name of these edges in Lean."""
        return "graph" if self.unseen else "Blossom.board.graph"

    @cached_property
    def _errors(self) -> Edges:
        return edges_of(self.noisy(self.plain))

    @cached_property
    def shares(self) -> Shares:
        """What the errors of each place flip: the detectors, and then L."""
        rows = [[(v, r * self.unit) for v, r in row] for row in self._errors.shares]
        if any(k.denominator > 1 for row in rows for _, k in row):
            raise ValueError(f"1/{self.unit} is no common unit of the shares")
        return [[(v, int(k)) for v, k in row] for row in rows]

    @cached_property
    def _moved(self) -> list[int]:
        """The number that each edge of `_errors` has in `edges`."""
        place = {(tuple(at), o): i for i, (at, o, _) in enumerate(self.edges)}
        assert set(place) == set(self._errors.ends)
        return [place[end] for end in self._errors.ends]

    @cached_property
    def split(self) -> list[list[int]]:
        """Which edges each of these errors is, as Stim divides them if only this place has noise."""
        return [
            [sum(1 << j for i, j in enumerate(self._moved) if chosen >> i & 1) for chosen in row]
            for row in self._errors.split
        ]

    @cached_property
    def within(self) -> Shares:
        """For each place the edges of its errors, and their shares."""
        return [
            [(chosen, k) for chosen, (_, k) in zip(a, row)]
            for a, row in zip(self.split, self.shares)
        ]

    @cached_property
    def fine(self) -> list[int]:
        """unit·ln((1 − P)/P) for each edge, rounded, where P is the probability that an odd number of errors is this edge."""
        weight = dict(zip(self._moved, self._errors.weights(self._unit[0])))
        fine = [weight[i] for i in range(len(self.edges))]
        if self.scale and fine != [w for _, _, w in self.edges]:
            raise ValueError(f"{self.name}: Blossom has other weights")
        return fine

    @cached_property
    def found(self) -> tuple[Any, Any]:
        """The sum over all patterns of detectors, and the order of the edges in it."""
        program, errors = _model.read_circuit(self.noised), _model.error_model(self.noised)[0]
        weight = {(tuple(sorted(at)), o): x for (at, o, _), x in zip(self.edges, self.fine)}
        edges = [
            e._replace(
                weight=weight.pop((tuple(sorted(e.detectors)), sum(1 << o for o in e.observables)))
            )
            for e in _model.matching_graph(errors)
        ]
        assert not weight
        strip = _strip.find_strip(edges)
        return _syndromes.search(strip, program, self.unit, near=self.tolerance[0]), strip

    @property
    def tolerance(self) -> tuple[int, int]:
        """`delta` in the whole numbers of `fine`, rounded up and down so far that the rounding of the weights cannot matter: it
        is at most 1/2 for each edge, and a lightest set has no more edges than there are detectors.

        So the sum is over all sets that are up to `delta` + detectors/unit heavier. A proof with coarser weights has ends that are a
        little wider apart for the same theorem: Memory33X of 2307.10147 has 3.650711e-4 and 3.651211e-4 if the weights are rounded to
        1/10000. Both are true.
        """
        exactly, most = self._unit[0] * self.delta, self.graph.detectors
        up, down = math.ceil(exactly) + most, math.floor(exactly) - most
        if down < 0:
            raise ValueError(
                f"{self.name}: with {most} detectors and `within` = {self.delta} the weights are rounded too much: they need the scale {math.ceil(most / self.delta)}"
            )
        return up, down

    @cached_property
    def halves(self) -> list[tuple[list[int], int]]:
        """The detectors that count for L and the others, if no edge has some of both. With each half, how much its lightest set for the
        weights of `Blossom` weighs more than a lightest one for `fine`, at most. These two numbers have to be `delta` or less together.
        """
        order = self._side
        parts = [order, [d for d in range(self.graph.detectors) if d not in order]]
        found = [(part, self._excess(part)) for part in parts if part]
        if (excess := sum(x for _, x in found)) > self.tolerance[1]:
            raise ValueError(f"{self.name}: Blossom is only within {excess / SCALE:.3f}")
        return found

    def _excess(self, part: list[int]) -> int:
        place = {d: 1 << i for i, d in enumerate(part)}
        edges = [
            (sum(place[d] for d in at), SCALE * weight, x)
            for (at, _, weight), x in zip(self.edges, self.fine)
            if set(at) <= place.keys()
        ]
        index = np.arange(1 << len(part))

        def lightest(weights: list[int]) -> Any:
            """The weight of a lightest set, for each pattern of these detectors."""
            table = np.full(len(index), 1 << 40)
            table[0] = 0
            for (flips, _, _), weight in zip(edges, weights):
                table = np.minimum(table, table[index ^ flips] + weight)
            return table

        rounded, exact = [w for _, w, _ in edges], [x for _, _, x in edges]
        both = lightest([w - x for w, x in zip(rounded, exact)])
        return int((lightest(rounded) - both - lightest(exact)).max())

    @property
    def what(self) -> str:
        """What both ends are about, in the unit of the paper."""
        if self.copies is None:
            return "ℙ[ c ≠ L ]"
        if self.copies == 1:
            return f"(1 − (1 − 2·ℙ[ c ≠ L ])^(1/{self.pieces}))/2"
        n = str(self.copies).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/{self.pieces}))/2){n}"

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return f"Blossom, and every other one whose set of edges is at most {self.delta} heavier than a lightest one"

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return Fraction(self.found[0].low, self.found[0].unit)

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return Fraction(self.found[0].high, self.found[0].unit)

    @cached_property
    def printed(self) -> tuple[Fraction, Fraction]:
        """Both ends in the unit of the paper, with eight digits."""
        if self.copies is None:
            return self.low, self.high
        return per_round(self.round_, self.copies)

    @cached_property
    def round_(self) -> tuple[Fraction, Fraction]:
        """Both ends for one round and one copy."""
        return one_round(self.low, self.high, self.pieces)

    @property
    def _close(self) -> str:
        """The step that compares the two weights."""
        if self.scale:
            even = f"refined {self._graph} fine = {self._graph}"
            same = "fun _ _ best => ⟨best.1, fun y is => (best.2 y is).trans (Nat.add_le_add_left (Nat.zero_le _) _)⟩"
            return f"by rw [show {even} by decide +kernel]; exact {same}"
        if len(self.halves) == 1:
            return f"LerProof.Syndromes.near_of (w := 43) (sel := List.range {self.graph.detectors}) (M := {_SCALE}) (by decide +kernel)"
        (one, _), (two, excess) = self.halves
        first = self.tolerance[1] - excess
        return f"LerProof.Syndromes.near_halves (w := 43) (one := {one}) (two := {two}) (M := {_SCALE}) (κ₁ := {first}) (κ₂ := {excess}) (by decide +kernel)"

    @cached_property
    def forest(self) -> tuple[list[Edge], list[int]]:
        """The edges in another order: each of the first ones brings one new detector, whose number (from 1 on) stands in the list, and 0 for the others.
        So every pattern of detectors is that of some errors.
        """
        left, order, new, reached = self.edges[len(self.unseen) :], [], [], set[int]()
        while (
            k := next((i for i, e in enumerate(left) if len({*e[0]} - reached) == 1), None)
        ) is not None:
            (d,) = {*left[k][0]} - reached
            reached.add(d)
            order.append(left.pop(k))
            new.append(d + 1)
        assert len(reached) == self.graph.detectors
        return order + left, new + [0] * len(left)

    @cached_property
    def bits(self) -> tuple[list[list[int]], list[int]]:
        """The results whose sum is each detector, and those whose sum is L. The bit `x` that goes in has the number 0."""
        return bits_of(self.plain)

    @cached_property
    def seen(self) -> tuple[list[int], int, list[int]]:
        """The detectors are the checks of the first round that are known, the sums of two rounds, and those of the last measurements. Here are the
        checks that are known, how many checks a round has, and those that the last measurements read.
        """
        m, detectors = self._checks, self.bits[0]
        known = [b[0] - 1 for b in detectors if len(b) == 1]
        last = [
            min(b) - 1 - (self.rounds - 1) * m
            for b in detectors[len(known) + (self.rounds - 1) * (1 + self._compared[1]) :]
        ]
        assert all(0 <= x < m for x in known) and last == [*range(last[0], last[0] + len(last))]
        return known, m, last

    @property
    def _compared(self) -> tuple[int, int]:
        """The first check whose results in two rounds are compared, and how many more there are."""
        return 0, self._checks - 1

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        known, m, last_ = self.seen
        first, (one, more) = last_[0], self._compared
        sums = f"s[0, i] ⊕ s[1, i] | i ∈ {{{one}..{one + more}}}"
        if self.rounds > 2:
            sums = (
                f"s[r, i] ⊕ s[r + 1, i] | r ∈ {{0..{self.rounds - 2}}}, i ∈ {{{one}..{one + more}}}"
            )
        (memory,) = re.findall(r"def code1 : Rows where\n  name := \"(.*?)\"", self._memory)[:1]
        state, last = ("X̄", "") if first == 0 else ("Z̄", f" + {first}")
        delta, noise, of_noise = str(self.delta), self._noise[0], "\n".join(self._noise)
        gets = [
            *(f"s[0, i] | i ∈ {{{a}..{b}}}" if a < b else f"s[0, {a}]" for a, b in _runs(known)),
            sums,
            f"e[i] | i ∈ {{0..{len(last_) - 1}}}",
        ]
        begins = "" if known == last_ else f" and S[i](q) = 1 | i ∈ {_set(known)}"
        event, end = self._says
        return f"""\
theorem {self.name} (p : ℝ)
p = {self.p}
{{ any state }}
{event}
L, s, e ← {self.title}(0)
  q : {memory}, one logical qubit, prepared with {state}(q) = 1{begins}
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..{self.rounds - 1}}}, i ∈ {{0..{m - 1}}}
  (−1)^L ≔ {state}(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[{self.rounds - 1}, i{last}] · S[i{last}](q), measured at the end | i ∈ {{0..{len(last_) - 1}}}
{of_noise}
{_commas("d ≔ ", gets)}
c ← D(d), for Blossom and every other decoder D with
  c = L(C){self._only}, where ∂C = d, and C is at most {delta} heavier than a lightest such set of edges
  an edge with the probability P under {noise} weighs ln((1 − P)/P){end}"""

    @property
    def _block(self) -> list[tuple[int, str]]:
        return block_names(self.trial)

    @property
    def _noise(self) -> list[str]:
        return noise_text(self.noise, dict(self._block))

    @property
    def _only(self) -> str:
        """For which `d` this is said, if not for all."""
        return ""

    @property
    def _says(self) -> tuple[str, str]:
        """The event with both ends, and what stands behind the decoder."""
        return f"{{ {_tenths(self.low)} ≤ ℙ[ c ≠ L ] ≤ {_tenths(self.high)} }}", ""

    @property
    def _memory(self) -> str:
        return str(self.trial.program.proof.lean)

    @property
    def reads(self) -> str:
        """The detectors for Lean."""
        known, m, last = self.seen
        one, more = self._compared
        sums = f'.all "i" {one} {more} fun i => .xor (.is (.part 1 i)) (.is (.part 1 ({m} + i)))'
        if self.rounds > 2:
            sums = f'.each "r" 0 {self.rounds - 2} "i" {one} {more} fun r i => .xor (.is (.part 1 ({m} * r + i))) (.is (.part 1 ({m} * (r + 1) + i)))'
        rows = [
            *(
                f'.all "i" {a} {b - a} fun i => .is (.part 1 i)'
                if a < b
                else f".one (.is (.part 1 {a}))"
                for a, b in _runs(known)
            ),
            sums,
            f'.all "i" 0 {len(last) - 1} fun i => .is (.part 2 i)',
        ]
        return f'.rows "d" [{", ".join(rows)}]'

    # What the program is

    _event = ".unequal (.is (.all 3)) (.is (.all 0))"
    """``c ≠ L``, by the numbers of these names."""

    @property
    def _call(self) -> str:
        """The program with the names of what it returns."""
        return (
            f'returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], '
            f"program := .memory LogicalQ.Checked.memory {self.rounds}"
        )

    _right = "Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel)"
    """The three parts of the memory meet their specifications."""

    @property
    def _flow(self) -> str:
        """What the errors do, as the first line of the derivation."""
        return f"{{ any state }} L, s, e ← {self.title}(0) with errors T {{ d = ∂T, L(T) = L }}"

    @cached_property
    def noised(self) -> stim.Circuit:
        """The circuit with noise, for the sums and the tables."""
        return self.trial.circuit(noise=self.noise)

    @property
    def _also(self) -> list[str]:
        """The Lean modules that only some theorems need."""
        halves = ["LerProof.SyndromesHalves"] * (not self.scale and len(self.halves) > 1)
        return halves + [f"LogicalQ.Weighs{'Once' if self._many else 'Fast'}"] * self.large

    @property
    def _checks(self) -> int:
        """How many checks a round has."""
        return max(b - a for a, b in (x for x in self.bits[0] if len(x) == 2 and x[0] <= x[1]))

    @cached_property
    def lean(self) -> str:
        """The file: the memory, the decoder, the noise, and the theorem."""
        bare = stim.Circuit(
            "\n".join(
                str(op)
                for op in self.plain
                if op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
            )
        )
        noisy = self.noisy(bare)
        limits: dict[str, Any] = {"scale": self.scale} if self.scale else {}
        if self.graph.detectors > USUAL:
            limits["most"] = self.graph.detectors + self.graph.detectors % 2
        built = decoders.blossom(**limits).compile(unproved=True)
        parts = [
            self._memory,
            str(CircuitProof(built(self._model)).lean),
            str(noisy.proof.lean),
        ]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        memory, decoder, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        resting, detectors = len(noisy.resting), self.graph.detectors
        up, down = self.tolerance
        others, reached = self.forest
        results, logical = self.bits
        delta = _rate(self.delta)
        most = self._most
        weighs, graph = f"⟨{self._graph}, split, .near {delta}⟩", self._graph
        board, inside = "", "dets"
        if self.unseen:
            board, inside = ".unseen rfl <| ", "(fun g h => dets g (List.mem_cons_of_mem _ h))"
        lines = [
            *imports,
            f"import LogicalQ.{self._rules}",
            *(f"import {x}" for x in self._also),
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            memory,
            "",
            "namespace Blossom",
            decoder,
            "end Blossom",
            "",
            noise,
            "",
            "namespace LogicalQ.Stated",
            "open Noise",
            "/-- Which edges an error is. -/",
            f"def split : List (List ℕ) := {_masks.masks_of(self.split) if self._many else self.split}",
            *(
                f"/-- With the errors on the state that goes in: they flip L and nothing of `d`. -/\ndef graph : DecoderProof.Graph := {_edge(*e)} :: Blossom.board.graph"
                for e in self.unseen
            ),
            *self._first_of_all,
            "/-- The assertion. -/",
            f"def assertion : Experiment {resting} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f"  range := {self._range}",
            "  input := []",
            f"  event := {self._event}",
            f"  ends := {self._ends}",
            f"  runs := [{{ calls := [{{ {self._call} }}] }}]",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            '  decoded := "Blossom"',
            "  decoder := Blossom.program",
            f"  whose := {self._whose(weighs)}",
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
            f"  most := ({most.numerator}, {most.denominator})",
            f"  graph := {graph}",
            "",
            "-- This text is the one that people read.",
            f"#guard {self._text} = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            *self._apart,
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            f"/-- For each place of an error: what its errors flip, and their shares of 1/{self.unit}. -/",
            f"def shares : Shares := {_masks.shares_of(self.shares) if self._many else _table(self.shares)}",
            f'def names : Terms := [("p", {most.numerator}, 1, 1)]',
            f"theorem shared : found.shared assertion names {self._limits} shares = true := by decide +kernel",
            *self._sum[0],
            f"/-- {self._unit[1].replace(' ', '')}·ln((1 − P)/P) for each edge, rounded -/",
            f"def fine : List ℕ := {self.fine}",
            *self._sum[1],
            f"def forest : DecoderProof.Graph := {_lines([_edge(*e) for e in others])}",
            "theorem order' : Blossom.board.graph.Perm forest := by decide +kernel",
            f"theorem reaches : ∀ s < 2 ^ {detectors}, ∃ T, Blossom.board.graph.syndrome T = s := reached (forest := {reached}) order' (by decide +kernel)",
            *self._sum[2],
            "/-- What is lightest for Blossom is close to a lightest one for these weights. -/",
            f"theorem close : ∀ s x, {graph}.Best s x 0 → (refined {graph} fine).Best s x {down} :=",
            f"  {self._close}",
            f"theorem dets : ∀ g ∈ {graph}, g.dets < 2 ^ {detectors} := by decide +kernel",
            f"theorem lightest : assertion.Lightest {graph} Blossom.board.detectors := {board}".rstrip(),
            f"  assertion.lightest_blossom Blossom.program_lightest Blossom.program_answers Blossom.program_sound Blossom.program_sized reaches (by decide) {inside}",
            f"    (top := {max(w for _, _, w in self.edges)}) (by decide +kernel) (by decide +kernel)",
            f"theorem value (V : Values) (h : assertion.InRange V) : {self._value[0]} := by",
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            f"  exact fun a b => {self._value[1]}",
            "",
            f"theorem right : assertion.Right := {self._right}",
            f"def within : Shares := {f'({weighs} : Weighs).within shares' if self._many else _table(self.within)}",
            f"theorem fitted : Weighs.fits {weighs} {self.unit} {detectors} shares within = true := {self._fits}",
            f"theorem heavy : ∀ a ∈ fine, {up} < a := by decide +kernel",
            f"theorem sharp : Weighs.sharp {self.unit} within ({self._unit[1]}) fine = true := {self._sharp}",
            *self._derived(
                self._flow,
                ["E ≔ c ≠ L", *_ERRORS, "L(T) ≔ 1 if T changes whether c = L, otherwise 0"],
            ),
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(lines)

    @property
    def _fits(self) -> str:
        """The proof that the errors are their edges. For many detectors the kernel looks only at the edges of each error."""
        proof = "by decide +kernel"
        if self.large:
            which = "once" if self._many else "of"
            return f"Weighs.fits_{which} {self.graph.detectors + 1} ({proof})"
        return proof

    @property
    def _sharp(self) -> str:
        """The proof of the weights. For many detectors the kernel looks only at the errors of each edge."""
        proof = "by decide +kernel"
        if self._many:
            return f"Weighs.sharp_once {(len(self.fine) - 1).bit_length()} ({proof})"
        return f"Weighs.sharp_of 3 ({proof})" if self.large else proof

    @property
    def _first_of_all(self) -> list[str]:
        """Definitions that the assertion uses."""
        return []

    @property
    def _apart(self) -> list[str]:
        """A line where a part of its own begins, for a circuit where Lean needs too much memory for two checks in one part."""
        return []

    # What is different for all small p

    @property
    def _most(self) -> Fraction:
        """The largest p of the theorem."""
        return self.p

    @property
    def _range(self) -> str:
        p = _rate(self.p)[1:-1]
        return f'[[{p}, .name "p", {p}]]'

    @property
    def _ends(self) -> str:
        return f"[(.ge, {_number(self.low)}), (.le, {_number(self.high)})]"

    _text = "assertion.text"
    """What Lean prints for people."""

    @property
    def _limits(self) -> str:
        return _limits(self.shares, self.unit, self.p)

    @property
    def _value(self) -> tuple[str, str]:
        """What the range says about p, and how this follows from both of its parts."""
        value = f"{self.p.numerator} / {self.p.denominator}"
        return f'V.number "p" = {value}', "le_antisymm b a"

    @property
    def _circuit(self) -> str:
        """The table of the errors as a circuit, for the sum."""
        return f"def circuit : LerProof.Circuit := asCircuit {self.unit} {self.graph.detectors} 1 shares"

    # What is different if only some shots count

    @property
    def _side(self) -> list[int]:
        """The detectors that count for L."""
        return list(self.found[0].detectors)

    _rules = "NearLines"

    def _whose(self, weighs: str) -> str:
        return f".sets {weighs}"

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        """The sum, for Lean: what stands before the weights, behind them, and the theorems."""
        total, strip = self.found
        order, sizes, hints = (list(x) for x in (total.detectors, total.sizes, total.hints))
        low, high, unit, up = total.low, total.high, total.unit, self.tolerance[0]
        assert total.near == up
        edges = [
            _edge(list(e.detectors), sum(1 << o for o in e.observables), e.weight)
            for e in (*strip.edges, *strip.rest)
        ]
        return (
            [self._circuit, f"def edges : DecoderProof.Graph := {_lines(edges)}"],
            ["theorem order : (refined Blossom.board.graph fine).Perm edges := by decide +kernel"],
            [
                _PROPER,
                f"theorem summed : LerProof.Syndromes.close {up} ⟨{', '.join(map(str, sizes))}⟩ circuit {hints} {order} edges {low} {high} {unit} = true := by decide +kernel",
                f"theorem sum : LerProof.Syndromes.Near circuit {order} (refined Blossom.board.graph fine) {up} ({low} / {unit}) ({high} / {unit}) := .perm order (LerProof.Syndromes.close_sound proper summed)",
            ],
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        return _derivation(self, self.unit, flow, about, _EACH, right=" right")


def bits_of(circuit: stim.Circuit) -> tuple[list[list[int]], list[int]]:
    """The results whose sum is each detector of a flat circuit, and those whose sum is its observable. The first result has the number 1."""
    detectors, logical, before = [], [], 0
    for op in circuit:
        if op.name == "DETECTOR":
            detectors.append([1 + t.value + before for t in op.targets_copy()])
        elif op.name == "OBSERVABLE_INCLUDE":
            logical += [1 + t.value + before for t in op.targets_copy()]
        else:
            before += stim.Circuit(str(op)).num_measurements
    return detectors, logical


SHARE = "Injection, share of the shots that are kept"
"""The published numbers that are the first number of `NearKept`."""


@dataclass(frozen=True)
class NearKept(Near):
    """The same if a shot counts only when the first bits of d are 0, and with both ends of how often this is.

    The decoder gets all of d, and its edges are light among all sets with ∂C = d: it does not know that some shots don't count.

    Attributes:
        first: How many of the first bits have to be 0.
    """

    first: int = 0

    @cached_property
    def sums(self) -> _syndromes.ExactKept:
        """Both sums: how often a shot counts, and how often it counts and the answer is not L."""
        edges = [
            _model.Edge(weight, tuple(at), (0,) * (flips & 1))
            for (at, flips, _), weight in zip(self.edges, self.fine)
        ]
        program = _model.read_circuit(self.noised)
        return _syndromes.search_kept(edges, program, self.unit, self.first, self.tolerance[0])

    @property
    def _side(self) -> list[int]:
        side = {d for at, flips, _ in self.edges if flips for d in at}
        while more := {d for at, _, _ in self.edges if side & {*at} for d in at} - side:
            side |= more
        return sorted(side)

    @cached_property
    def often(self) -> tuple[Fraction, Fraction]:
        """Both ends of the probability that a shot counts."""
        s = self.sums
        return _rounded((Fraction(s.few, s.unit), Fraction(s.many, s.unit)), 8)

    @cached_property
    def rate(self) -> tuple[Fraction, Fraction]:
        """Both ends of the rate of the shots that count."""
        return _rounded(
            (Fraction(self.sums.low, self.sums.many), Fraction(self.sums.high, self.sums.few)), 8
        )

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return self.rate[0]

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return self.rate[1]

    @property
    def zero(self) -> str:
        """``d[0..11] = 0``"""
        return f"d[0..{self.first - 1}] = 0"

    @property
    def what(self) -> str:
        """What both ends are about."""
        return f"ℙ[ c ≠ L | {self.zero} ]"

    @property
    def _says(self) -> tuple[str, str]:
        (few, many), (low, high) = (map(_tenths, x) for x in (self.often, self.rate))
        event = f"{{ {few} ≤ ℙ[ {self.zero} ] ≤ {many},\n  {low} ≤ {self.what} ≤ {high} }}"
        return event, f"\nonly the shots with {self.zero} count"

    @property
    def _only(self) -> str:
        return f" if {self.zero}"

    _rules = "StepsKeptNear"

    @property
    def _often(self) -> str:
        few, many = map(_number, self.often)
        return f"[(.ge, {few}), (.le, {many})]"

    def _whose(self, weighs: str) -> str:
        return f".keptSets {weighs} {self.first} {self._often}"

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        s, up = self.sums, self.tolerance[0]
        graph = f"(refined {self._graph} fine)"
        ends = " ".join(f"({x} / {s.unit})" for x in (s.few, s.many, s.low, s.high))
        return (
            [self._circuit],
            [],
            [
                _PROPER,
                f"theorem summed : LerProof.Syndromes.kept {up} ⟨{', '.join(map(str, s.sizes))}⟩ circuit {s.hints} {s.detectors} {s.rest} {graph} {s.few} {s.many} {s.low} {s.high} {s.unit} = true := by decide +kernel",
                f"theorem sum : LerProof.Syndromes.Kept circuit {self.first} {graph} {up} {ends} := LerProof.Syndromes.kept_sound proper rfl summed",
            ],
        )

    def _derived(self, flow: str, about: list[str]) -> list[str]:
        """The lines of the derivation, as Lean prints them, each with its proof, and then the theorem."""
        few, many, low, high = map(_number, (*self.often, *self.rate))
        zero, last = f"∂T{self.zero.removeprefix('d')}", f"found S {self.first}"
        near = [(f".near {fact}", *line) for _, fact, *line in _near_lines(self, flow, "")]
        near[1] = (
            ".takes",
            f"∀ s with s{self.zero.removeprefix('d')}: {{ s = d }} D {{ c = L(C) for a C ∈ near(s) }}",
            f"H_kept_class (first := {self.first}) (often := {self._often}) rfl rfl",
        )
        rate = [f"{sign} {_tenths(x)}" for sign, x in zip("≥≤≥≤", (*self.often, *self.rate))]
        some = "sum (by norm_num) (by norm_num) (whole V h) heavy (by norm_num [S, Rate.at, found]) (by norm_num [Rate.at])"
        weak = "(by decide +kernel) rfl fair (by decide +kernel) le_rfl (line2 V)"
        lines = [
            *near,
            (f".often .ge {few}", f"ℙ[ {zero} ] {rate[0]}", "H_kept_often (e := assertion) (f := found) (S := S) (V := V) sum (.inl ⟨rfl, by norm_num [Rate.at]⟩)"),
            (f".often .le {many}", f"ℙ[ {zero} ] {rate[1]}", "H_kept_often (e := assertion) (f := found) (S := S) (V := V) sum (.inr ⟨rfl, by norm_num [Rate.at]⟩)"),
            (f".every {low}", f"ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) | {zero} ] {rate[2]}", f"H_kept_every {some}"),
            (f".some {high}", f"ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) | {zero} ] {rate[3]}", f"H_kept_some {some}"),
            (f".bound .ge {low}", f"ℙ[ E | {zero} ] {rate[2]}", f"H_kept_weaken_every {weak} (line6 V h)"),
            (f".bound .le {high}", f"ℙ[ E | {zero} ] {rate[3]}", f"H_kept_weaken_some {weak} (line7 V h)"),
        ]  # fmt: skip
        value = f"{self.p.numerator} / {self.p.denominator}"
        names = ", ".join(f"fact{i}" for i in range(1, len(lines) + 1))
        return [
            *_priced(self, self.unit),
            *(f"def fact{i} : KeptNearFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard S.text assertion = {_strings(_about(self, about))}",
            f"#guard [{names}].map (·.text assertion found {self.first}) = {_strings([text for _, text, _ in lines])}",
            "",
            *_whole(value, self._unit[1]),
            "theorem fair : (S.circuit found).Proper := proper",
            "",
            *_proved(
                [(proof, i not in (0, 1, 3, 4)) for i, (*_, proof) in enumerate(lines)],
                f"assertion {last}",
            ),
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds_kept_lines {last} (t := {value}) rfl rfl (by decide) (by simp) same known shared Noise.Checked.fits fitted (by norm_num) (by norm_num [S]) (by norm_num [S])",
            "    (fun V h => by simpa [S, names, Terms.Right] using value V h) (fun V h => line3 V h)",
            f"    (fun V _ => {_each('line4 V', 'line5 V')})",
            f"    (fun V h => {_each('line8 V h', 'line9 V h')}) right",
            "",
        ]


_PROPER = "theorem proper : circuit.Proper := LerProof.Circuit.proper_of_all (by decide +kernel)"
_ERRORS = ("T ≔ the errors that happen", "∂T ≔ the bits of d that T flips")


@dataclass(frozen=True)
class Sums:
    """Both sums over all patterns `s` of the bits `d`, as facts and as rules.

    Attributes:
        kind: The type of these facts.
        facts: Their names, for the lower end and for the upper one.
        texts: What Lean prints for them, without the end.
        extra: What stands behind the name in the text for Lean.
        before: What the rules use.
        sums: The rules with the sums of the kernel.
        rules: The rules that go on from there to the event.
    """

    kind: str
    facts: tuple[str, str]
    texts: tuple[str, str]
    extra: str
    before: tuple[str, ...]
    sums: tuple[str, str]
    rules: tuple[str, str]


_ROOM = "(whole V h) heavy (by norm_num [S, Rate.at, found])"
_EACH = Sums(
    "NearFact",
    ("every", "some"),
    ("ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ]", "ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ]"),
    " assertion found",
    ("theorem fair : (S.circuit found).Proper := proper",),
    (
        f"H_sum_every (sum.lower id fun _ => rfl) fair {_ROOM} (by norm_num [Rate.at])",
        f"H_sum_some (sum.upper id fun _ => rfl) fair {_ROOM} (by norm_num [Rate.at])",
    ),
    (
        "H_weaken_every (by decide +kernel) rfl fair (by decide +kernel) le_rfl (line2 V) (line4 V h)",
        "H_weaken_some (by decide +kernel) rfl fair (by decide +kernel) le_rfl (line2 V) (line5 V h)",
    ),
)


def _derivation(
    of: Any, unit: int, flow: str, about: list[str], sums: Sums, right: str = ""
) -> list[str]:
    """The lines of an assertion about every decoder close to a lightest set, as Lean prints them, each with its proof, and then the theorem."""
    low, high = _number(of.low), _number(of.high)
    value = f"1 / {of.p.denominator}"  # t, where p is a·t
    lines = _near_lines(of, flow, "H_class rfl rfl")
    ends = ((low, "≥", of.low), (high, "≤", of.high))
    for name, what, rule, (lean, sign, end) in zip(
        sums.facts, sums.texts, sums.sums, ends, strict=True
    ):
        lines.append((sums.kind, f".{name} {lean}", f"{what} {sign} {_tenths(end)}", rule))
    for rule, (lean, sign, end) in zip(sums.rules, ends, strict=True):
        side = ".ge" if sign == "≥" else ".le"
        lines.append(("NearFact", f".bound {side} {lean}", f"ℙ[E] {sign} {_tenths(end)}", rule))
    behind = [" assertion found" if kind == "NearFact" else sums.extra for kind, *_ in lines]
    return [
        *_priced(of, unit),
        *(f"def fact{i} : {kind} := {fact}" for i, (kind, fact, _, _) in enumerate(lines, 1)),
        f"#guard S.text assertion = {_strings(_about(of, about))}",
        f"#guard [{', '.join(f'fact{i}.text{x}' for i, x in enumerate(behind, 1))}] = {_strings([text for _, _, text, _ in lines])}",
        "",
        *_whole(value, of._unit[1]),
        *sums.before,
        "",
        *_proved([(proof, i > 1) for i, (*_, proof) in enumerate(lines)], "assertion found S"),
        f"/-- **{of.name}**, from these lines, by Born's rule -/",
        f"theorem {of.name} : assertion.Holds :=",
        f"  assertion.holds_lines found S (t := {value}) rfl rfl same known shared Noise.Checked.fits fitted (by norm_num) (by norm_num [S]) (by norm_num [S])",
        "    (fun V h => by simpa [S, names, Terms.Right] using value V h) (fun V h => line3 V h)",
        f"    (fun V h => {_each('line6 V h', 'line7 V h')}){right}",
        "",
    ]


def _near_lines(of: Any, flow: str, takes: str) -> list[tuple[str, str, str, str]]:
    """The first three lines: what the memory does, what `D` is, and that the decoder that the assertion names is one of them."""
    up, down = of.tolerance
    own = f"H_decoder_near lightest rfl close (whole V h) (fun a h => lt_trans (by norm_num : {down} < {up}) (heavy a h)) (by norm_num [S, Rate.at, found])"
    return [
        ("NearFact", ".flow", flow, "H_flow_known (V := V) known shared"),
        ("NearFact", ".takes", "∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }", takes),
        ("NearFact", ".own", "∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }", own),
    ]


def _priced(of: Any, unit: int) -> list[str]:
    one, most, a, b = _limits(of.shares, unit, of.p).split()
    delta = _rate(of.delta)
    return [
        "/-- What the kernel has to know about the edges and the errors. -/",
        f"def S : Priced := {{ weighs := ⟨{of._graph}, split, .near {delta}⟩, δ := {delta}, names := names, L := {one}, m := {most}, α := {a}, β := {b}, den := {unit}, shares := shares }}",
    ]


def _about(of: Any, about: list[str]) -> list[str]:
    """What the names in the derivation mean."""
    return [
        *about,
        "C ≔ a set of edges; ∂C and L(C) are what its edges flip together",
        f"near(s) ≔ the sets C with ∂C = s that are at most {of.delta} heavier than any other such set",
    ]


def _whole(value: str, unit: str) -> list[str]:
    return [
        "/-- The weights as whole numbers -/",
        f"theorem whole (V : Values) (h : assertion.InRange V) : S.Rounded assertion found V ({unit}) fine ({value}) where",
        "  fitted := ⟨within, fitted, sharp⟩",
        "  length := by decide +kernel",
        "  pos := by norm_num",
        "  dets := dets",
        "  value := by simpa [S, names, Terms.Right] using value V h",
        "  low := by norm_num",
        "  high := by norm_num [S]",
        "  unit := by norm_num [S]",
    ]


def _proved(proofs: list[tuple[str, bool]], about: str) -> list[str]:
    """``theorem line1 …`` for each proof. The second part says whether it needs the values of the parameters."""
    out = []
    for i, (proof, values) in enumerate(proofs, 1):
        h = " (h : assertion.InRange V)" * values
        out += [f"theorem line{i} (V : Values){h} : fact{i}.Holds {about} V :=", f"  {proof}", ""]
    return out


def _each(first: str, second: str) -> str:
    """What holds for both elements of a list."""
    return f"List.forall_mem_cons.2 ⟨{first}, List.forall_mem_cons.2 ⟨{second}, List.forall_mem_nil _⟩⟩"


def _limits(shares: Shares, unit: int, p: Fraction) -> str:
    """For `Found.shared`, where p is a·t with t = 1/b: how many of the shares are t, how many the errors of one place have together at most, and t."""
    one = unit // p.denominator
    most = max(one * p.numerator, *(sum(k for _, k in row) for row in shares))
    if most > unit:
        raise ValueError("the errors of one place have more than the probability 1 together")
    return f"{one} {most} 1 {p.denominator}"


def _rate(x: Fraction) -> str:
    if x.denominator == 1:
        return f"(.num {x.numerator} 0)"
    return f"(.div (.num {x.numerator} 0) (.num {x.denominator} 0))"


def one_round(low: Fraction, high: Fraction, rounds: int) -> tuple[Fraction, Fraction]:
    """Fractions close to (1 − (1 − 2·P)^(1/rounds))/2, for the lower end P and for the upper one: the first is not larger, and the second not smaller."""
    digits, out = 10**15, []
    for end, more in ((low, 0), (high, 1)):
        q = Fraction(round((1 - (1 - 2 * float(end)) ** (1 / rounds)) / 2 * digits), digits)
        while (
            ((1 - 2 * q) ** rounds > 1 - 2 * end) if more else ((1 - 2 * q) ** rounds < 1 - 2 * end)
        ):
            q += Fraction(2 * more - 1, digits)
        out.append(q)
    return out[0], out[1]


def per_round(ends: tuple[Fraction, Fraction], copies: int) -> tuple[Fraction, Fraction]:
    """Both ends of the rate at which any of so many copies fails in one round, with eight digits."""
    low, high = (1 - (1 - x) ** copies for x in ends)
    digits = 10 ** (7 - math.floor(math.log10(low)))
    return Fraction(math.floor(low * digits), digits), Fraction(math.ceil(high * digits), digits)


def _number(x: Fraction) -> str:
    """The number for Lean, with as many digits after the point as it needs."""
    digits = next(k for k in range(99) if 10**k % x.denominator == 0)
    return f"(.num {x.numerator * 10**digits // x.denominator} {digits})"


def _tenths(x: Fraction) -> str:
    """The same with digits after the point, for a number that has an end there, or ``4.12·10⁻⁸`` below 1/1000."""
    if 0 < x < Fraction(1, 1000):
        return ended(Number(x))
    digits = next(k for k in range(99) if 10**k % x.denominator == 0)
    out = f"{x.numerator * 10**digits // x.denominator:0{digits + 1}d}"
    assert x == Fraction(int(out), 10**digits)
    return f"{out[:-digits]}.{out[-digits:]}".rstrip("0")


def _rounded(ends: tuple[Fraction, Fraction], digits: int) -> tuple[Fraction, Fraction]:
    """The first number rounded down and the second one up, so that both have so many digits."""
    out = []
    for end, up in zip(ends, (False, True), strict=True):
        ten = 1
        while end * ten < 10 ** (digits - 1):
            ten *= 10
        out.append(Fraction(-(-end * ten // 1) if up else end * ten // 1, ten))
    return out[0], out[1]


def _runs(some: list[int]) -> list[tuple[int, int]]:
    """The first and the last of the numbers that follow each other."""
    out: list[tuple[int, int]] = []
    for x in some:
        out[-1:] = [(out[-1][0], x)] if out and x == out[-1][1] + 1 else [*out[-1:], (x, x)]
    return out


def _set(some: list[int]) -> str:
    """``{4..7}`` or ``{1, 3, 7}``"""
    if len(some) > 1 and len(_runs(some)) == 1:
        return f"{{{some[0]}..{some[-1]}}}"
    return f"{{{', '.join(map(str, some))}}}"


def block_names(trial: Trial) -> list[tuple[int, str]]:
    """The qubits of the code in the order of the code, each with its name ``q[i]``."""
    case = trial.program.cases[0]
    names = {q: case.qubits[q] for q in sorted(case.data)}
    every = [f"q[{i}]" for i in range(len(names))]
    # a qubit that goes in has another name in the preparation, and in the block it is the one that is left
    left = [x for x in every if x not in names.values()]
    for q, name in names.items():
        if name not in every:
            names[q] = left.pop()
    return sorted(names.items(), key=lambda x: every.index(x[1]))


def noise_text(noise: Noise, block: Mapping[int, str]) -> list[str]:
    """``OneTenth(p)``, or ``TurnedBases(p, data)`` and then the set ``data``: ``{q[i] | i ∈ {0..12}}``, or qubit by qubit. `block` has the names."""
    given = noise.definition.parameters
    names = [n for typed in given for n in typed.names]
    rows = []
    for typed in given:
        if str(typed.type).startswith("Set"):
            for name in typed.names:
                some = [block[q] for q in sorted(noise.numbers[name])]
                first = some[0].partition("[")[2].rstrip("]") if some else ""
                last = f"{{{first}..{int(first or 0) + len(some) - 1}}}"
                if len(some) > 1 and some == [f"q[{int(first) + j}]" for j in range(len(some))]:
                    rows.append(f"  {name} ≔ {{q[i] | i ∈ {last}}}")
                    continue
                rows += ["  " + x for x in _commas(f"{name} ≔ {{", some).split("\n")]
                rows[-1] += "}"
    return [f"{noise.name.partition('(')[0]}({', '.join(names)})", *rows]


def _commas(first: str, some: list[str]) -> str:
    """The parts with commas between them, in lines of at most 100 letters."""
    lines = [first + some[0]]
    for x in some[1:]:
        if len(lines[-1]) + len(x) + 2 > 100:
            lines[-1] += ","
            lines.append(f"  {x}")
        else:
            lines[-1] += f", {x}"
    return "\n".join(lines)


def _strings(some: list[str]) -> str:
    return "[\n  " + ",\n  ".join(f'"{x}"' for x in some) + "]"


def _edge(at: list[int], flips: int, weight: int) -> str:
    bits = [str(k) for k in range(flips.bit_length()) if flips >> k & 1]
    return f"⟨{weight}, [{', '.join(map(str, at))}], [{', '.join(bits)}]⟩"


def _lines(some: list[str]) -> str:
    return "[\n  " + ",\n  ".join(some) + "]"


def _table(rows: Shares) -> str:
    return _lines(["[" + ", ".join(f"({v}, {k})" for v, k in row) + "]" for row in rows])
