"""The rate of a memory for every decoder that is close to a lightest set of edges, as a file for Lean.

The assertion has the memory as a program in LogicalQ, its noise at one value of p, and both ends of ℙ[ c ≠ L ]. The decoder that it names is Blossom,
and the ends are true for every other one, too, whose edges are at most δ heavier than a lightest set of edges with the same detectors. An edge with
the probability P weighs ln((1 − P)/P). So a decoder that rounds these weights in its own way is not excluded.

Python finds the numbers in this file: what each error flips, the weights, and the sum over all patterns of detectors. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import pairwise
from typing import Any

import stim

from scalerqec import decoders
from scalerqec.certify import _model, _strip, _syndromes
from scalerqec.claims.rates import _Flips
from scalerqec.decoder_lean import CircuitProof
from scalerqec.decoder_names import Graph
from scalerqec.logicalq import Noise, Trial
from scalerqec.logicalq._noise_on import NoisyCircuit, exact, number

NOISE = ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR", "M", "MX")
SCALE = 1 << 20
_SCALE = "2 ^ 20"
"""The weights in the sum are whole numbers, round(SCALE·ln((1 − P)/P))."""

Shares = list[list[tuple[int, int]]]
"""For each place of an error: what its errors flip or which edges they are, as bits, and their shares."""
Edge = tuple[list[int], int, int]
"""The detectors of an edge, its observables as bits, and its weight."""


@dataclass(frozen=True)
class Near:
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
    """

    name: str
    trial: Trial
    noise: Noise
    p: Fraction
    rounds: int
    unit: int
    delta: Fraction = Fraction(1, 100)
    copies: int | None = None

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
        made = self.trial.program.cases[0]
        return self.noise.on(circuit, data=made.data if "round" in self.noise.marks else None)

    @cached_property
    def graph(self) -> Graph:
        """The edges, with the whole numbers that `Blossom` has as weights."""
        noisy = self.trial.circuit(noise=self.noise)
        return Graph.of(noisy.detector_error_model(decompose_errors=True))

    @cached_property
    def edges(self) -> list[Edge]:
        return [(list(at), int(flips), int(weight)) for at, flips, weight in self.graph.edges]

    @cached_property
    def shares(self) -> Shares:
        """What the errors of each place flip: the detectors, and then L."""
        found = _Flips(self.noisy(self.plain))
        if found.why:
            raise ValueError(found.why)
        scope = self.noise.rules.scope
        rows = [
            [(v, exact(number(r.of, scope)) / r.parts * self.unit) for v, r in row.sets]
            for row in found.rows
        ]
        if any(k.denominator > 1 for row in rows for _, k in row):
            raise ValueError(f"1/{self.unit} is no common unit of the shares")
        return [[(v, int(k)) for v, k in row] for row in rows]

    @cached_property
    def split(self) -> list[list[int]]:
        """Which edges each of these errors is, as Stim divides them if only this place has noise."""
        n, number_of = (
            self.graph.detectors,
            {(tuple(at), o): i for i, (at, o, _) in enumerate(self.edges)},
        )
        steps: list[tuple[stim.CircuitInstruction, list[Any]]] = []
        for op in self.noisy(self.plain).circuit.flattened():
            alone = op.name in NOISE and op.gate_args_copy()
            steps += [(op, g) for g in op.target_groups()] if alone else [(op, [])]
        places = [i for i, (_, group) in enumerate(steps) if group]
        assert len(places) == len(self.shares)
        out = []
        for i, row in zip(places, self.shares):
            one = stim.Circuit()
            for j, (op, group) in enumerate(steps):
                if not group:
                    one.append(op)
                elif op.name in ("M", "MX"):
                    one.append(op.name, group, op.gate_args_copy() if i == j else [])
                elif i == j:
                    one.append(op.name, group, op.gate_args_copy())
            seen = {0: 0}
            for e in one.detector_error_model(decompose_errors=True).flattened():
                if e.type != "error":
                    continue
                flips = chosen = 0
                for part in _parts(e):
                    at = tuple(sorted(t.val for t in part if t.is_relative_detector_id()))
                    logical = sum(1 << t.val for t in part if t.is_logical_observable_id())
                    flips ^= sum(1 << d for d in at) ^ logical << n
                    chosen ^= 1 << number_of[at, logical]
                assert seen.setdefault(flips, chosen) == chosen
            assert set(seen) == {0} | {v for v, _ in row}
            out.append([seen[v] for v, _ in row])
        return out

    @cached_property
    def within(self) -> Shares:
        """For each place the edges of its errors, and their shares."""
        return [
            [(chosen, k) for chosen, (_, k) in zip(a, row)]
            for a, row in zip(self.split, self.shares)
        ]

    @cached_property
    def fine(self) -> list[int]:
        """SCALE·ln((1 − P)/P) for each edge, rounded, where P is the probability that an odd number of errors is this edge."""
        out = []
        for e in range(len(self.edges)):
            x = Fraction(1)
            for row in self.within:
                x *= 1 - 2 * Fraction(sum(k for chosen, k in row if chosen >> e & 1), self.unit)
            p = (1 - x) / 2
            out.append(round(SCALE * math.log((1 - p) / p)))
        return out

    @cached_property
    def found(self) -> tuple[Any, Any]:
        """The sum over all patterns of detectors, and the order of the edges in it."""
        noisy = self.trial.circuit(noise=self.noise)
        program, errors = _model.read_circuit(noisy), _model.error_model(noisy)[0]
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
        """`delta` in the whole numbers of `fine`, rounded up and down so far that the rounding of the weights cannot matter."""
        exactly, edges = SCALE * self.delta, len(self.edges)
        return math.ceil(exactly) + edges, math.floor(exactly) - edges

    @property
    def what(self) -> str:
        """What both ends are about, in the unit of the paper."""
        if self.copies is None:
            return "ℙ[ c ≠ L ]"
        n = str(self.copies).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/{self.rounds}))/2){n}"

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return f"Blossom, and every other one whose set of edges is at most {self.delta} heavier than a lightest one"

    @property
    def low(self) -> Fraction:
        return Fraction(self.found[0].low, self.found[0].unit)

    @property
    def high(self) -> Fraction:
        return Fraction(self.found[0].high, self.found[0].unit)

    @cached_property
    def printed(self) -> tuple[Fraction, Fraction]:
        """Both ends in the unit of the paper, with eight digits."""
        if self.copies is None:
            return self.low, self.high
        n = self.copies
        low, high = (1 - (1 - x) ** n for x in self.round_)
        digits = 10 ** (7 - math.floor(math.log10(low)))
        return Fraction(math.floor(low * digits), digits), Fraction(
            math.ceil(high * digits), digits
        )

    @cached_property
    def round_(self) -> tuple[Fraction, Fraction]:
        """Fractions close to (1 − (1 − 2·P)^(1/rounds))/2, for the lower end P and for the upper one: the first is not larger, and the second not smaller."""
        digits, out = 10**15, []
        for end, more in ((self.low, 0), (self.high, 1)):
            q = Fraction(
                round((1 - (1 - 2 * float(end)) ** (1 / self.rounds)) / 2 * digits), digits
            )
            while (
                ((1 - 2 * q) ** self.rounds > 1 - 2 * end)
                if more
                else ((1 - 2 * q) ** self.rounds < 1 - 2 * end)
            ):
                q += Fraction(2 * more - 1, digits)
            out.append(q)
        return out[0], out[1]

    @cached_property
    def forest(self) -> tuple[list[Edge], list[int]]:
        """The edges in another order: each of the first ones brings one new detector, whose number (from 1 on) stands in the list, and 0 for the others.
        So every pattern of detectors is that of some errors."""
        left, order, new, reached = list(self.edges), [], [], set[int]()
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
        detectors, logical, before = [], [], 0
        for op in self.plain:
            if op.name == "DETECTOR":
                detectors.append([1 + t.value + before for t in op.targets_copy()])
            elif op.name == "OBSERVABLE_INCLUDE":
                logical += [1 + t.value + before for t in op.targets_copy()]
            else:
                before += stim.Circuit(str(op)).num_measurements
        return detectors, logical

    @cached_property
    def seen(self) -> tuple[int, int, int, int]:
        """The detectors are the checks of the first round that are known, the sums of two rounds, and those of the last measurements. Here are the number
        of the first check that is known, how many there are, how many checks a round has, and how many there are at the end."""
        single = sorted(b[0] - 1 for b in self.bits[0] if len(b) == 1)
        m = self._checks
        first = [x for x in single if x < m]
        assert first == list(range(first[0], first[0] + len(first)))
        ends = len(self.bits[0]) - (self.rounds - 1) * m - len(first)
        assert len(first) == ends
        return first[0], len(first), m, ends

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        a, b = (_tenths(x) for x in (self.low, self.high))
        first, known, m, _ = self.seen
        sums = ", ".join(
            f"s[{r}, i] ⊕ s[{r + 1}, i] | i ∈ {{0..{m - 1}}}" for r in range(self.rounds - 1)
        )
        (memory,) = re.findall(r"def code1 : Rows where\n  name := \"(.*?)\"", self._memory)[:1]
        state, last = ("X̄", "") if first == 0 else ("Z̄", f" + {first}")
        delta, noise = str(self.delta), self.noise.name.partition("(")[0] + "(p)"
        return f"""\
theorem {self.name} (p : ℝ)
p = {self.p}
{{ any state }}
{{ {a} ≤ ℙ[ c ≠ L ] ≤ {b} }}
L, s, e ← {self.title}(0)
  q : {memory}, one logical qubit, prepared with {state}(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..{self.rounds - 1}}}, i ∈ {{0..{m - 1}}}
  (−1)^L ≔ {state}(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[{self.rounds - 1}, i{last}] · S[i{last}](q), measured at the end | i ∈ {{0..{known - 1}}}
{noise}
d ≔ s[0, i] | i ∈ {{{first}..{first + known - 1}}}, {sums}, e[i] | i ∈ {{0..{known - 1}}}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most {delta} heavier than a lightest such set of edges
  an edge with the probability P under {noise} weighs ln((1 − P)/P)"""

    @property
    def _memory(self) -> str:
        return str(self.trial.program.proof.lean)

    @property
    def reads(self) -> str:
        """The detectors for Lean."""
        first, known, m, ends = self.seen
        before = ["i", *(f"({r * m} + i)" for r in range(1, self.rounds))]
        rows = [
            f'.all "i" {first} {known - 1} fun i => .is (.part 1 i)',
            *(
                f'.all "i" 0 {m - 1} fun i => .xor (.is (.part 1 {a})) (.is (.part 1 {b}))'
                for a, b in pairwise(before)
            ),
            f'.all "i" 0 {ends - 1} fun i => .is (.part 2 i)',
        ]
        return f'.rows "d" [{", ".join(rows)}]'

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
        built = decoders.blossom().compile(unproved=True)
        noisy_model = self.trial.circuit(noise=self.noise).detector_error_model(
            decompose_errors=True
        )
        parts = [
            self._memory,
            str(CircuitProof(built(noisy_model)).lean),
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
        total, strip = self.found
        order, sizes, hints = (list(x) for x in (total.detectors, total.sizes, total.hints))
        low, high, unit = total.low, total.high, total.unit
        up, down = self.tolerance
        assert total.near == up
        others, reached = self.forest
        results, logical = self.bits
        p, delta = _rate(self.p), _rate(self.delta)
        given = f"({self.p.numerator}, {self.p.denominator})"
        weighs = f"⟨Blossom.board.graph, split, .near {delta}⟩"
        value = f"{self.p.numerator} / {self.p.denominator}"
        lines = [
            *imports,
            "import LogicalQ.StepsNear",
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
            f"def split : List (List ℕ) := {self.split}",
            "/-- The assertion. -/",
            f"def assertion : Experiment {resting} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[{p[1:-1]}, .name "p", {p[1:-1]}]]',
            "  input := []",
            "  event := .unequal (.is (.all 3)) (.is (.all 0))",
            f"  ends := [(.ge, {_tenth(low, unit)}), (.le, {_tenth(high, unit)})]",
            f'  runs := [{{ calls := [{{ returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], '
            f"program := .memory LogicalQ.Checked.memory {self.rounds} }}] }}]",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            '  decoded := "Blossom"',
            "  decoder := Blossom.program",
            f"  weighs := some {weighs}",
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
            f"  most := {given}",
            "  graph := Blossom.board.graph",
            "",
            "-- This text is the one that people read.",
            f"#guard assertion.text == {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := by decide +kernel",
            f"/-- For each place of an error: what its errors flip, and their shares of 1/{self.unit}. -/",
            f"def shares : Shares := {_table(self.shares)}",
            f'def names : Terms := [("p", 1, {given[1:-1].replace(str(self.p.denominator), "1")})]',
            f"theorem shared : found.shared assertion names {self._scale} {self._scale} {self.p.numerator} {self.p.denominator} shares = true := by decide +kernel",
            f"def circuit : LerProof.Circuit := asCircuit {self.unit} {detectors} 1 shares",
            f"def edges : DecoderProof.Graph := {_lines([_edge(list(e.detectors), sum(1 << o for o in e.observables), e.weight) for e in (*strip.edges, *strip.rest)])}",
            "/-- 2^20·ln((1 − P)/P) for each edge, rounded -/",
            f"def fine : List ℕ := {self.fine}",
            "theorem order : (refined Blossom.board.graph fine).Perm edges := by decide +kernel",
            f"def forest : DecoderProof.Graph := {_lines([_edge(*e) for e in others])}",
            "theorem order' : Blossom.board.graph.Perm forest := by decide +kernel",
            f"theorem reaches : ∀ s < 2 ^ {detectors}, ∃ T, Blossom.board.graph.syndrome T = s := reached (forest := {reached}) order' (by decide +kernel)",
            "theorem proper : circuit.Proper := LerProof.Circuit.proper_of_all (by decide +kernel)",
            f"theorem summed : LerProof.Syndromes.close {up} ⟨{', '.join(map(str, sizes))}⟩ circuit {hints} {order} edges {low} {high} {unit} = true := by decide +kernel",
            f"theorem sum : LerProof.Syndromes.Near circuit {order} (refined Blossom.board.graph fine) {up} ({low} / {unit}) ({high} / {unit}) := .perm order (LerProof.Syndromes.close_sound proper summed)",
            "/-- What is lightest for Blossom is close to a lightest one for these weights. -/",
            f"theorem close : ∀ s x, Blossom.board.graph.Best s x 0 → (refined Blossom.board.graph fine).Best s x {down} :=",
            f"  LerProof.Syndromes.near_of (w := 43) (sel := List.range {detectors}) (M := {_SCALE}) (by decide +kernel)",
            "theorem lightest : assertion.Lightest Blossom.board.graph Blossom.board.detectors :=",
            "  assertion.lightest_blossom Blossom.program_lightest Blossom.program_answers Blossom.program_sound Blossom.program_sized reaches (by decide) (by decide +kernel)",
            f'theorem value (V : Values) (h : assertion.InRange V) : V.number "p" = {value} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => le_antisymm b a",
            "",
            "theorem right : assertion.Right := Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel)",
            f"def within : Shares := {_table(self.within)}",
            f"theorem fitted : Weighs.fits {weighs} {self.unit} {detectors} shares within = true := by decide +kernel",
            f"theorem many : List.length Blossom.board.graph = {len(self.edges)} := by decide +kernel",
            f"theorem sharp : Weighs.sharp {self.unit} within ({_SCALE}) fine = true := by decide +kernel",
            f"/-- {self.name} -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds_near found (den := {self.unit}) (t := {value}) rfl rfl rfl same known shared Noise.Checked.fits (by decide +kernel) rfl lightest (by decide +kernel) fitted sharp rfl",
            "    (by norm_num) sum close (fun V _ => by norm_num [Rate.at, many])",
            "    (by norm_num) (by norm_num) (by norm_num) (fun V h => by simpa [names, Terms.Right] using value V h) (fun V _ => by",
            "      exact List.forall_mem_cons.2 ⟨.inl ⟨rfl, by norm_num [Rate.at]⟩, List.forall_mem_cons.2 ⟨.inr ⟨rfl, by norm_num [Rate.at]⟩, fun _ h => absurd h List.not_mem_nil⟩⟩) right",
            "",
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(lines)

    @property
    def _scale(self) -> int:
        """The unit of the shares as a multiple of that of p."""
        return self.unit // self.p.denominator


def _parts(error: stim.DemInstruction) -> list[list[Any]]:
    """The targets of an error, divided where Stim divides them."""
    out: list[list[Any]] = [[]]
    for t in error.targets_copy():
        if t.is_separator():
            out.append([])
        else:
            out[-1].append(t)
    return out


def _rate(x: Fraction) -> str:
    return f"(.div (.num {x.numerator} 0) (.num {x.denominator} 0))"


def _tenth(k: int, unit: int) -> str:
    """k/unit with digits after the point. `unit` is a power of ten."""
    return f"(.num {k} {len(str(unit)) - 1})"


def _tenths(x: Fraction) -> str:
    """The same with digits after the point, for a number that has an end there."""
    digits = next(k for k in range(99) if 10**k % x.denominator == 0)
    out = f"{x.numerator * 10**digits // x.denominator:0{digits + 1}d}"
    assert x == Fraction(int(out), 10**digits)
    return f"{out[:-digits]}.{out[-digits:]}".rstrip("0")


def _strings(some: list[str]) -> str:
    return "[\n  " + ",\n  ".join(f'"{x}"' for x in some) + "]"


def _edge(at: list[int], flips: int, weight: int) -> str:
    return f"⟨{weight}, [{', '.join(map(str, at))}], [{'0' if flips else ''}]⟩"


def _lines(some: list[str]) -> str:
    return "[\n  " + ",\n  ".join(some) + "]"


def _table(rows: Shares) -> str:
    return _lines(["[" + ", ".join(f"({v}, {k})" for v, k in row) + "]" for row in rows])
