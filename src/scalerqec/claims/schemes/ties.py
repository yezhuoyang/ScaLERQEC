"""The rate of a code with perfect checks, for every decoder that answers with a lightest set of errors, as a file for Lean.

On a torus, or for an even distance, several lightest sets have the same checks and flip different logical operators. A decoder has only one answer for all of
them. So for each pattern of checks, the errors that it loses are at least all but those of the likeliest class, and at most all but those of the least likely
one, among the classes with a lightest set. The assertion has the program, its noise at one value of p, and both ends.

Python finds the numbers in this file: what each error flips, the weights, and both sums over all patterns of checks. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import stim

from ... import decoders
from ...certify import _groups, _model
from ...decoder_lean import CircuitProof
from ...decoder_names import Graph
from ..derived import Derivation, _changes, _event, _numbers, _product, calls
from ..theorems import Theorem
from .form import Form
from .near import (
    _ERRORS,
    _SCALE,
    SCALE,
    Edge,
    Shares,
    Sums,
    _derivation,
    _edge,
    _limits,
    _lines,
    _number,
    _rate,
    _strings,
    _table,
    _tenths,
)


@dataclass(frozen=True)
class Ties(Form):
    """An assertion about one program with noise, for every decoder that is at most `delta` heavier than a lightest set of errors.

    Attributes:
        name: The name of the theorem.
        of: The program, its noise and the event, as a theorem about `Blossom`. Its own ends are not used.
        p: The value of the parameter.
        first: The number of the first check that the decoder gets.
        many: How many it gets. On a torus the product of all checks of one kind is 1, so the last one says nothing new.
        delta: How much heavier than a lightest set the set of a decoder may be. This is less than one error weighs, so the sets with the fewest errors count.
    """

    name: str
    of: Theorem
    p: Fraction
    first: int
    many: int
    delta: Fraction = Fraction(1, 100)

    _graph, _unit = "Blossom.board.graph", (SCALE, _SCALE)

    @property
    def shares(self) -> Shares:
        """What the error at each place flips: the checks that the decoder gets, and then the parts of the event."""
        e, out = self.of.experiment, []
        size = len(e.asked)
        for row in e.places.flips:
            (v,) = row
            checks = v >> self.first & (1 << self.many) - 1
            out.append([(checks | v >> size << self.many, self.p.numerator)])
        return out

    @cached_property
    def model(self) -> stim.DetectorErrorModel:
        """The same as a graph: one error for each place."""
        out = stim.DetectorErrorModel()
        for ((v, _),) in self.shares:
            at = [stim.target_relative_detector_id(d) for d in range(self.many) if v >> d & 1]
            flips = v >> self.many
            at += [
                stim.target_logical_observable_id(k)
                for k in range(flips.bit_length())
                if flips >> k & 1
            ]
            out.append("error", float(self.p), at)
        return out

    @cached_property
    def graph(self) -> Graph:
        """The edges, with the whole numbers that `Blossom` has as weights."""
        return Graph.of(self.model)

    @cached_property
    def edges(self) -> list[Edge]:
        """The edges: detectors, what they flip, and their weights."""
        return [(list(at), int(flips), int(weight)) for at, flips, weight in self.graph.edges]

    @cached_property
    def split(self) -> list[list[int]]:
        """Which edge each error is."""
        place = {
            sum(1 << d for d in at) | o << self.many: i for i, (at, o, _) in enumerate(self.edges)
        }
        assert len(place) == len(self.edges) == len(self.shares)
        return [[1 << place[v]] for ((v, _),) in self.shares]

    @cached_property
    def fine(self) -> list[int]:
        """SCALE·ln((1 − p)/p) for each edge, rounded."""
        return [round(SCALE * math.log((1 - self.p) / self.p))] * len(self.edges)

    @property
    def tolerance(self) -> tuple[int, int]:
        """`delta` in the whole numbers of `fine`, rounded up and down so far that the rounding of the weights cannot matter: it
        is at most 1/2 for each edge, and a lightest set has no more edges than there are checks.
        """
        exactly = SCALE * self.delta
        return math.ceil(exactly) + self.many, math.floor(exactly) - self.many

    @cached_property
    def found(self) -> _groups.Groups:
        """Both sums over all patterns of checks."""
        circuit = stim.Circuit()
        for i in range(len(self.shares)):
            circuit.append("X_ERROR", [i], float(self.p))
        circuit.append("M", range(len(self.shares)))
        parts = len(self.of.experiment.parts)
        for k in range(self.many + parts):
            at = [
                stim.target_rec(i - len(self.shares))
                for i, ((v, _),) in enumerate(self.shares)
                if v >> k & 1
            ]
            if k < self.many:
                circuit.append("DETECTOR", at)
            else:
                circuit.append("OBSERVABLE_INCLUDE", at, k - self.many)
        graph = [
            _model.Edge(w, tuple(at), tuple(k for k in range(parts) if o >> k & 1))
            for (at, o, _), w in zip(self.edges, self.fine, strict=True)
        ]
        return _groups.search(
            graph, _model.read_circuit(circuit), self.p.denominator, near=self.tolerance[0]
        )

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return "every decoder that answers with a set of the fewest errors, such as Blossom"

    @property
    def what(self) -> str:
        """What both ends are about."""
        return f"ℙ[ {self.of.experiment.says} ]"

    @property
    def formula(self) -> str:
        """The statement in one line, with a short name for the event."""
        return f"{float(self.low):.6e} ≤ ℙ[E] ≤ {float(self.high):.6e} at p = {self.p}"

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return self.found.lower

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return self.found.upper

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        tree = self.of.tree
        types = [f"{n} : {typed.type}" for typed in tree.inputs for n in typed.names]
        noise, last = f"{self.of.noise.title}(p)", self.first + self.many - 1
        answer, gets = tree.answer, "d"
        return f"""\
theorem {self.name} (p : ℝ)
p = {self.p}
{{ {", ".join([*types, *map(str, tree.known)])} }}
{{ {_tenths(self.low)} ≤ {self.what} ≤ {_tenths(self.high)} }}
{tree.one.call}
{noise}
d ≔ {tree.decoder.arguments[0]}[i] | i ∈ {{{self.first}..{last}}}
{answer} ← D({gets}), for Blossom and every other decoder D with
  {answer} = L(C), where ∂C = d, and C is at most {self.delta} heavier than a lightest such set of edges
  an edge with the probability P under {noise} weighs ln((1 − P)/P)"""

    @property
    def _words(self) -> tuple[str, list[str]]:
        """What Lean prints for the program with the errors T, and what E, T and L(T) are."""
        seen = Derivation.__new__(Derivation)  # only its words: here is nothing to search for
        seen.of = self.of.experiment
        tree = seen.of.tree
        ends = ", ".join(["d = ∂T", *seen._equations()])
        flow = f"{{ {tree.input} }} {calls(seen.of)} with errors T {{ {ends} }}"
        return flow, [f"E ≔ {seen.event}", *_ERRORS, *_changes(seen)]

    @cached_property
    def lean(self) -> str:
        """The file: the program, the decoder, the noise, and the theorem."""
        e, tree = self.of.experiment, self.of.tree
        built = decoders.blossom().compile(unproved=True)
        parts = [
            str(self.of.circuit.proof.lean),
            str(CircuitProof(built(self.model)).lean),
            str(e.noisy.proof.lean),
        ]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        program, decoder, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        statement = _statement(self.of)
        many, found, up, down = self.many, self.found, *self.tolerance
        observables, unit = len(e.parts), self.p.denominator
        ends = f"[(.ge, {_number(self.low)}), (.le, {_number(self.high)})]"
        p, delta, value = _rate(self.p), _rate(self.delta), f"{self.p.numerator} / {unit}"
        weighs = f"⟨Blossom.board.graph, split, .near {delta}⟩"
        others, reached = _forest(self.edges, many)
        places = [many + k for k in range(observables - 1)] + found.detectors
        assert not found.spare
        asked = [_numbers(e.asked[i]) for i in range(self.first, self.first + many)]
        compared = [
            f"⟨{_numbers(x.operators)}, {_numbers(x.results)}, {_numbers(x.answer)}⟩"
            for x in e.parts
        ]
        table = [
            (sorted(at) + [many + k - 1 for k in range(1, observables) if o >> k & 1], o & 1, w)
            for (at, o, _), w in zip(self.edges, self.fine, strict=True)
        ]
        circuit = f"(asCircuit {unit} {many} {observables} shares)"
        lines = [
            *imports,
            "import LogicalQ.StepsGroups",
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            program,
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
            f"def assertion : Experiment {e.qubits} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[{p[1:-1]}, .name "p", {p[1:-1]}]]',
            *statement,
            f"  ends := {ends}",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            '  decoded := "Blossom"',
            "  decoder := Blossom.program",
            f"  whose := .sets {weighs}",
            f'  reads := .rows "d" [.all "i" {self.first} {many - 1} fun i => .is (.part 1 i)]',
            f'  answer := ("{tree.answer}", {observables})',
            "",
            "/-- What the proof uses. -/",
            "def found : Found where",
            f"  given := {_given(self.of)}",
            f"  asked := {{ bits := [{', '.join(asked)}], parts := [{', '.join(compared)}], event := {_event(e.event)} }}",
            f"  operators := [{', '.join(map(_product, e.operators))}]",
            "  places := []",
            "  errors := 1",
            "  parts := 1",
            '  parameter := "p"',
            f"  most := ({self.p.numerator}, {unit})",
            "  graph := Blossom.board.graph",
            "",
            "-- This text is the one that people read.",
            f"#guard assertion.text = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            f"/-- For each place of an error: what it flips, and its probability in 1/{unit}. -/",
            f"def shares : Shares := {_table(self.shares)}",
            f'def names : Terms := [("p", {self.p.numerator}, 1, 1)]',
            f"theorem shared : found.shared assertion names {_limits(self.shares, unit, self.p)} shares = true := by decide +kernel",
            "/-- 2^20·ln((1 − P)/P) for each edge, rounded -/",
            f"def fine : List ℕ := {self.fine}",
            f"def forest : DecoderProof.Graph := {_lines([_edge(at, o, w) for at, o, w in others])}",
            "theorem order' : Blossom.board.graph.Perm forest := by decide +kernel",
            f"theorem reaches : ∀ s < 2 ^ {many}, ∃ T, Blossom.board.graph.syndrome T = s := reached (forest := {reached}) order' (by decide +kernel)",
            "/-- The edges, where all parts of the event but the first one are checks, too. -/",
            f"def edges : DecoderProof.Graph := {_lines([_edge(at, o, w) for at, o, w in table])}",
            f"theorem setting : LerProof.Syndromes.Setting {circuit} {observables} {found.detectors} {found.detectors} false {places} edges (refined Blossom.board.graph fine) where",
            "  proper := LerProof.Circuit.proper_of_all (by decide +kernel)",
            "  several := by decide +kernel",
            "  order := by decide +kernel",
            "  inside := by decide +kernel",
            "  enough := .inl rfl",
            "  graphs := by decide +kernel",
            "  even := rfl",
            f"theorem summed : LerProof.Syndromes.groups {up} ⟨{', '.join(map(str, found.sizes))}⟩ {circuit}.first {found.hints} {places} edges {observables} {found.low} {found.high} {found.unit} = true := by",
            "  decide +kernel",
            "/-- What is lightest for Blossom is close to a lightest one for these weights. -/",
            f"theorem close : ∀ s x, Blossom.board.graph.Best s x 0 → (refined Blossom.board.graph fine).Best s x {down} :=",
            f"  LerProof.Syndromes.near_of (w := 43) (sel := List.range {many}) (M := {_SCALE}) (by decide +kernel)",
            f"theorem dets : ∀ g ∈ Blossom.board.graph, g.dets < 2 ^ {many} := by decide +kernel",
            f"theorem dets' : ∀ g ∈ refined Blossom.board.graph fine, g.dets < 2 ^ {many} := by decide +kernel",
            "theorem lightest : assertion.Lightest Blossom.board.graph Blossom.board.detectors :=",
            "  assertion.lightest_blossom Blossom.program_lightest Blossom.program_answers Blossom.program_sound Blossom.program_sized reaches (by decide) dets",
            f"    (top := {max(w for _, _, w in self.edges)}) (by decide +kernel) (by decide +kernel)",
            f'theorem value (V : Values) (h : assertion.InRange V) : V.number "p" = {value} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => le_antisymm b a",
            "",
            f"def within : Shares := {_table([[(edge, k)] for (edge,), ((_, k),) in zip(self.split, self.shares, strict=True)])}",
            f"theorem fitted : Weighs.fits {weighs} {unit} {many} shares within = true := by decide +kernel",
            f"theorem heavy : ∀ a ∈ fine, {up} < a := by decide +kernel",
            f"theorem sharp : Weighs.sharp {unit} within ({_SCALE}) fine = true := by decide +kernel",
            f"def both := group_ends (A := found.asked) (by decide +kernel) (den := {unit}) (W := shares) setting summed (by decide +kernel) dets' (by decide +kernel)",
            *_derivation(self, unit, *self._words, _GROUPS),
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(lines)


_ROOM = "(whole V h) heavy (by norm_num [S, Rate.at, found]) (line3 V h)"
_SMALL = "small (by decide +kernel) fair"
_GROUPS = Sums(
    "GroupFact",
    ("least", "most"),
    (
        "∑ s, min { ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) }",
        "∑ s, max { ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) }",
    ),
    "",
    (
        "theorem small : (S.weighs.graph.all fun g => decide (g.obs < 2 ^ found.asked.parts.length)) = true := by decide +kernel",
        "theorem fair : (S.circuit found).Proper := setting.proper",
    ),
    (
        f"H_sum_least {_SMALL} {_ROOM} both.1 (by norm_num [Rate.at])",
        f"H_sum_most {_SMALL} {_ROOM} both.2 (by norm_num [Rate.at])",
    ),
    (
        f"H_weaken_least {_SMALL} le_rfl (line2 V) (line4 V h)",
        f"H_weaken_most {_SMALL} le_rfl (line2 V) (line5 V h)",
    ),
)
"""Several sets with the same checks can flip different operators, so each pattern of checks has its own likeliest answer."""


def _statement(of: Theorem) -> list[str]:
    """The input, the event and the program for Lean, as the library writes them for this theorem."""
    from scalerqec.claims.derived import _known, _outputs, _registers, _Terms, _turns, row

    e = of.experiment
    outputs = _outputs(e)
    at_end = outputs | {n: v for n, v in e.after.items() if n not in e.outputs}
    before, after = (_Terms(_registers(x)) for x in (e.before, at_end))
    return [
        f"  input := {row([*map(before.known, _known(e))])}",
        f"  event := {after.event(e.says)}",
        f"  runs := [{', '.join(_turns(e))}]",
    ]


def _given(of: Theorem) -> str:
    """The operators that each line of the circuit measures, for Lean."""
    e = of.experiment
    measured = iter([f".measure false {_product(w)}" for w in e.measured])
    rows = [
        "[" + ", ".join(next(measured) for _ in line.groups) + "]" if line.name == "MPP" else "[]"
        for part in e.noisy.lines
        for line in part.lines
        if line.name in ("MPP", "at round")
    ]
    return "[" + ", ".join(rows) + "]"


def _forest(edges: list[Edge], count: int) -> tuple[list[Edge], list[int]]:
    """The edges in another order: each of the first ones brings one new check, whose number (from 1 on) stands in the list, and 0 for the others."""
    left, order, new, reached = list(edges), [], [], set[int]()
    while (
        k := next((i for i, x in enumerate(left) if len({*x[0]} - reached) == 1), None)
    ) is not None:
        (d,) = {*left[k][0]} - reached
        reached.add(d)
        order.append(left.pop(k))
        new.append(d + 1)
    assert len(reached) == count
    return order + left, new + [0] * len(left)
