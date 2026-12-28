"""Specifications of decoders and their intervals of logical error rates, for circuits with few
detectors.

A specification says which answers are allowed for each syndrome. All decoders that keep it have
logical error rates in an interval, and some decoders reach its ends. Nothing sharper follows from
the specification, but a stricter one has a smaller interval. :func:`climb` has Lean compute the
intervals for a ladder of specifications:

* ``anything``: no demand. The lower end is the rate of the best decoder that sees these detectors,
  and a decoder may always be wrong;
* ``corrects t``: a bit that is the right answer after every run with at most ``t`` faults;
* ``cheapest k``: a correction of minimum weight, up to the tolerance ``k``. This is the contract of
  matching decoders. Instead of the number, the name of a decoder stands for the least tolerance
  with which it keeps the contract;
* ``approx x``: a correction that weighs at most ``x`` times as much as the lightest one, for a
  number like ``3/2`` or ``1.5``. Instead of the number, the name of a decoder stands for its least
  factor, rounded up to three digits after the point;
* ``cheapest k corrects t`` and ``approx x corrects t``: both of them;
* ``just d``: the answers of the decoder ``d`` only.

With ``weights`` the graph of ``cheapest`` and ``approx`` has an edge for each symptom of the
circuit, and the weights say what the specification knows about the noise: ``"unit"`` is "the fewest
symptoms", and a fraction ``b < 1`` gives each symptom the logarithm of its odds to the base ``b``,
rounded to the nearest whole number ("a most likely set of symptoms", up to the rounding). Lean
proves that the graph has these weights (:func:`symptom_edges`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import stim

from . import exact, lean
from .certificate import HEADER, _digits, write
from .chain import Strip, find_strip
from .decoders import compile_decoder, conformance
from .faults import Faults, strip_model
from .job import PROGRAMS
from .model import (
    Edge,
    Unsupported,
    circuit_text,
    effects,
    error_graph,
    error_model,
    matching_graph,
    read_circuit,
)
from .programs import Checks
from .routes import _layout as layout

_ENDS = r"lower end between (\d+)/(\d+) and (\d+)/\d+, upper end between (\d+)/\d+ and (\d+)/\d+"
_DEMANDS = r"anything|corrects \d+|(?:cheapest \d+|approx \d+ \d+)(?: corrects \d+)?|just \w+"
_PARTS = 1000  # the factors of decoders are multiples of 1 / _PARTS
_WEIGHT_BITS = 48  # room for a weight times a factor


@dataclass
class Rung:
    """One specification. Its interval begins between the two numbers ``low`` and ends between the
    two numbers ``high``.
    """

    name: str
    theorem: str
    """The name of the theorem in the file ``Claim.lean``."""
    low: tuple[Fraction, Fraction]
    high: tuple[Fraction, Fraction]

    def __str__(self) -> str:
        a, b = _digits(self.low[0], ROUND_FLOOR), _digits(self.high[1], ROUND_CEILING)
        return f"{self.name}: from {a} to {b}"


@dataclass
class Ladder:
    """The intervals that Lean has proved."""

    rungs: list[Rung]
    impossible: list[str]
    """The names of specifications that no decoder keeps, because for some syndrome no answer is
    allowed.
    """
    tolerance: dict[str, int]
    """The least tolerance with which each decoder keeps the matching contract."""
    factor: dict[str, Fraction]
    """The least multiple of 1/1000 such that no correction of the decoder weighs more than this
    number times the lightest one. A decoder that finds errors where nothing has happened is
    missing, and so is one with a factor of several hundred.
    """
    detectors: list[int]
    """The detectors of the given circuit that the decoders see."""
    directory: Path
    axioms: list[str]
    seconds: float
    second_kernel: str | None = None
    notes: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Rung:
        return next(r for r in self.rungs if r.name == name)

    def __str__(self) -> str:
        lines = [
            "Intervals of logical error rates, proved in Lean with the axioms "
            + ", ".join(self.axioms)
            + ":"
        ]
        lines += [f"  {r}" for r in self.rungs]
        lines += [f"  {name}: impossible for every decoder" for name in self.impossible]
        lines += [f"Least tolerance of {d}: {k}" for d, k in self.tolerance.items()]
        lines += [f"Least factor of {d}: {float(x)}" for d, x in self.factor.items()]
        lines += [f"Note: {n}" for n in self.notes]
        lines.append(f"Files: {self.directory}")
        return "\n".join(lines)


def only(circuit: stim.Circuit, detectors: list[int]) -> stim.Circuit:
    """The same circuit with some of its detectors. A decoder for it is a decoder that sees these
    detectors only.
    """
    out, number, keep = stim.Circuit(), 0, set(detectors)
    for ins in circuit.flattened():
        if ins.name != "DETECTOR" or number in keep:
            out.append(ins)
        number += ins.name == "DETECTOR"
    return out


def rounded_weight(odds: Fraction, base: Fraction) -> int:
    """The whole number ``w`` that is nearest to the logarithm of ``odds`` to the base ``base < 1``:
    ``base ** (2 w + 1) <= odds ** 2`` and ``odds ** 2 * base <= base ** (2 w)``, as
    ``Graph.Follows`` in Lean demands.
    """
    if not 0 < base < 1:
        raise ValueError("the base of the weights is a fraction between zero and one")
    if odds <= 0 or odds * odds * base > 1:
        raise Unsupported(
            "a symptom whose odds are zero, or too large for a weight that is not negative"
        )
    w = max(0, round(math.log(odds) / math.log(base)))
    while base ** (2 * w + 1) > odds * odds:
        w += 1
    while w > 0 and odds * odds * base > base ** (2 * w):
        w -= 1
    assert base ** (2 * w + 1) <= odds * odds and odds * odds * base <= base ** (2 * w)
    return w


def symptom_edges(
    circuit: stim.Circuit, weights: str | Fraction
) -> tuple[list[Edge], list[Fraction]]:
    """The symptoms of a circuit as edges, and their prices.

    A symptom is a set of detectors and observables that some fault flips, and its price is the sum
    of the probabilities of these faults. With ``"unit"`` every edge weighs one. With a fraction
    ``b < 1`` the weight of a symptom with the price ``p`` is the logarithm of its odds
    ``p / (1 - p)`` to the base ``b``, rounded to the nearest whole number. This is the logarithm of
    the likelihood ratio in units of ``ln(1 / b)``: the resolution is ``1 / ln(1 / b)`` units for a
    factor e.
    """
    program = read_circuit(circuit)
    m = len(program.detectors)
    total: dict[int, Fraction] = {}
    for p, effect in effects(program, [1 << i for i in range(m + len(program.observables))]):
        total[effect] = total.get(effect, Fraction(0)) + p
    total.pop(0, None)
    edges, prices = [], []
    for effect, p in sorted(
        total.items(), key=lambda item: (item[0] & ((1 << m) - 1), item[0] >> m)
    ):
        if p >= 1:
            raise Unsupported(
                "a symptom whose faults have probabilities that add up to one or more"
            )
        weight = 1 if weights == "unit" else rounded_weight(p / (1 - p), Fraction(weights))
        ends = tuple(d for d in range(m) if effect >> d & 1)
        edges.append(
            Edge(
                weight,
                ends,
                tuple(o for o in range(len(program.observables)) if effect >> (m + o) & 1),
            )
        )
        prices.append(p)
    return edges, prices


def _grow(edges: list[Edge], n: int) -> tuple[list[Edge], list[int]]:
    """Sort the edges such that each of the first ones has a single detector that no edge before it
    has. Also returns this detector plus one for them, and 0 for the others. So the first ones
    explain every syndrome.
    """
    first, forest, reached, left = [], [], set[int](), list(edges)
    while True:
        found = next((e for e in left if len(set(e.detectors) - reached) == 1), None)
        if found is None:
            break
        (fresh,) = set(found.detectors) - reached
        left.remove(found)
        first.append(found)
        forest.append(fresh + 1)
        reached.add(fresh)
    if {d for e in left for d in e.detectors} - reached:
        raise Unsupported(
            "some detectors only fire together, so there are syndromes that no error explains"
        )
    return first + left, forest + [0] * len(left)


def _weights(edges: list[Edge], n: int) -> np.ndarray:
    """For each syndrome, the weights of the lightest corrections without and with a flip of the
    observable.
    """
    index = np.arange(2 ** (n + 1))
    out = np.full(len(index), 2**40)
    out[0] = 0
    while True:
        before = out
        for e in edges:
            mask = sum(1 << d for d in e.detectors) | len(e.observables) << n
            out = np.minimum(out, out[index ^ mask] + e.weight)
        if (out == before).all():
            return out.reshape(2, -1).T


@dataclass
class _Decoder:
    """The answers of a decoder for all syndromes, how to load it in Lean and what it is called
    there, its least tolerance, and its least factor in units of 1 / _PARTS if there is one.
    """

    commands: list[str]
    files: dict[str, str]
    term: str
    tolerance: int
    factor: int | None


def _ask(
    name: str,
    decoder: Any,
    model: stim.DetectorErrorModel,
    strip: Strip | None,
    weights: np.ndarray,
    possible: np.ndarray,
) -> _Decoder:
    """Run the decoder on every syndrome that can occur, and compare its answers with the weights of
    the corrections.
    """
    n = model.num_detectors
    syndromes = exact.every_syndrome(n)
    answers = np.zeros(2**n, dtype=np.uint8)
    if isinstance(decoder, PROGRAMS):
        if strip is None or strip.n < n:
            raise Unsupported(
                "programs are for PyMatching's graph and the detectors on the side of the observable"
            )
        columns, flips = (
            [sum(1 << d for d in e.detectors) for e in strip.edges],
            [len(e.observables) for e in strip.edges],
        )
        word = decoder.program(
            Checks(n, columns, flips, Faults(model, strip).odd, [e.weight for e in strip.edges])
        )
        answers = word(syndromes)
        files = {f"{name}.word": word.text()}
        commands = [f'word_decoder {name} "{name}.word" 1500', f"exact_program run {name}"]
        term = f"(Word.decoder {list(range(n))} {name}.program {name}.out)"
    else:
        answers[possible] = compile_decoder(decoder, model)(syndromes[possible])[:, 0]
        files = {f"{name}.table": exact.table_text(answers[:, None])}
        commands = [f'exact_table run {name} "{name}.table"']
        term = f"(look {list(range(n))} run.{name}.table)"
    worst = conformance(weights, answers).worst
    commands.append(f"exact_tolerance run {name} {worst}")
    mine, best = weights[np.arange(2**n), answers], weights.min(1)
    factor = max(_PARTS, int((-(-_PARTS * mine // np.maximum(best, 1))).max()))
    if (mine[best == 0] > 0).any() or factor * int(weights.max()) > 2 ** (_WEIGHT_BITS - 2):
        return _Decoder(commands, files, term, worst, None)
    return _Decoder(
        [*commands, f"exact_factor run {name} {factor} {_PARTS}"], files, term, worst, factor
    )


def _number(rung: str, asked: Mapping[str, _Decoder]) -> str:
    """Replace the name of a decoder after ``cheapest`` by its tolerance and after ``approx`` by its
    factor, and write factors as two numbers.
    """
    words = rung.split()
    for i, (before, word) in enumerate(pairwise(words), 1):
        if before == "cheapest" and word in asked:
            words[i] = str(asked[word].tolerance)
        elif before == "approx" and word in asked:
            factor = asked[word].factor
            if factor is None:
                raise Unsupported(
                    f"no factor is enough for {word}: some of its corrections are far too heavy"
                )
            words[i] = f"{factor} {_PARTS}"
        elif (
            before == "approx"
            and re.fullmatch(r"\d+(\.\d+|/[1-9]\d*)?", word)
            and Fraction(word) >= 1
        ):
            words[i] = "{0.numerator} {0.denominator}".format(Fraction(word))
    out = " ".join(words)
    if not re.fullmatch(_DEMANDS, out) or words[0] == "just" and words[1] not in asked:
        raise ValueError(f"no specification with the name {rung!r}")
    return out


def _claim(
    demand: str, ends: Sequence[int] | None, asked: Mapping[str, _Decoder]
) -> tuple[str, str]:
    """The theorem about a rung: its name, and its text with a proof that refers to the file
    ``Ladder.lean``. Without ``ends`` it says that no decoder keeps the specification.
    """
    words = demand.split()
    rates, rate = "run.circuit.expect", "run.circuit.ler D"
    name = re.sub(r"(?<=[a-z]) (?=\d)", "", demand).replace(" ", "_")
    proof = f"run.{name}.interval"
    if ends is not None:
        a, ten, a_, b_, b = ends
        low = f"({a} : Rat) / {ten} ≤ lo ∧ lo ≤ ({a_} : Rat) / {ten}"
        high = f"({b_} : Rat) / {ten} ≤ hi ∧ hi ≤ ({b} : Rat) / {ten}"
    if demand == "anything":
        what = "All decoders, those that answer with a bit, and the best ones"
        text = (
            f"∃ lo, (Range {rates} Spec.anything lo 1 ∧ Range {rates} (Spec.bits 1) lo (1 - lo) ∧\n"
        )
        text += f"    Range {rates} (Spec.likeliest {rates}) lo lo) ∧\n    {low}"
    elif words[0] == "just":
        name, proof, what = (
            f"just_{words[1]}",
            f"run.{words[1]}.interval",
            f"The decoder {words[1]}",
        )
        text = f"let D := {asked[words[1]].term}\n"
        text += f"    Range {rates} (Spec.just run.circuit.Yields D) ({rate}) ({rate}) ∧\n"
        text += f"    ({a} : Rat) / {ten} ≤ {rate} ∧ {rate} ≤ ({b} : Rat) / {ten}"
    else:
        spec, parts = "Spec.bits 1", []
        if words[0] == "cheapest":
            spec = f"Spec.cheapest run.graph {words[1]}"
            heavier = f"a correction that weighs at most {words[1]} more than the lightest one"
            parts.append("a correction of minimum weight" if words[1] == "0" else heavier)
        if words[0] == "approx":
            spec = f"Spec.approx run.graph {words[1]} {words[2]}"
            parts.append(
                f"a correction that weighs at most {words[1]}/{words[2]} times as much as the lightest one"
            )
        if words[-2] == "corrects":
            spec = f"({spec}).both (Spec.corrects run.circuit {words[-1]})"
            parts.append(
                f"the right answer after every run with at most {words[-1]} fault"
                + "s" * (words[-1] != "1")
            )
        if ends is None:
            what, proof = (
                "No decoder always gives " + ", and ".join(parts),
                f"run.{name}.impossible",
            )
            text = (
                f"¬∃ D, run.circuit.Corrects D {words[1]}"
                if len(parts) == 1
                else f"¬∃ D, ({spec}).Kept D"
            )
        else:
            what = (
                "All decoders that "
                + "answer with a bit and " * (words[0] == "corrects")
                + "give "
                + ", and ".join(parts)
            )
            text = f"∃ lo hi, Range {rates} ({spec}) lo hi ∧\n    ({low}) ∧\n    {high}"
    return name, f"/-- {what}. -/\ntheorem {name} : {text} := {proof}\n"


def climb(
    circuit: stim.Circuit,
    decoders: Mapping[str, Any] | None = None,
    rungs: Sequence[str] | None = None,
    *,
    directory: str | Path,
    everything: bool = False,
    graph: str = "matching",
    weights: str | Fraction | None = None,
    second_kernel: bool = False,
    memory: int = 6000,
) -> Ladder:
    """Prove the intervals of a ladder of specifications.

    The decoders see the detectors on the side of the observable, or all detectors if ``everything``
    is set. At most sixteen detectors are possible.

    Args:
        circuit: a noisy circuit with one observable.
        decoders: a name for each decoder that takes part, and the decoder as :func:`certify`
            accepts it.
        rungs: names of specifications, see above. By default ``anything``, ``corrects 1``,
            ``cheapest 0``, and three for each decoder: ``cheapest`` with its least tolerance,
            ``approx`` with its least factor, and the decoder itself.
        directory: for the proof and all files that belong to it.
        graph: what a correction consists of: the edges of PyMatching's graph (``matching``), or all
            errors of the detector error model, also those with more than two detectors
            (``errors``). Then the lightest correction is a most likely error. This is another
            specification, not a stricter one: neither of the two contracts implies the other.
        weights: with ``graph="errors"`` and ``everything``: ``"unit"`` gives each symptom of the
            circuit the weight one, and a fraction ``b < 1`` the rounded logarithm of its odds to
            the base ``b``, see :func:`symptom_edges`. Lean then proves in the theorem
            ``fewest_symptoms`` or ``follows_noise`` that the graph has these weights, and in
            ``symptoms`` that the prices bound the noise of the circuit.
        second_kernel: check the theorems with another implementation of Lean's logic, too.
        memory: limit for Lean in megabytes.

    Raises:
        Unsupported: if the circuit has too many detectors, or no graph of this kind.
        ValueError: if there is no specification with one of the names.
        LeanError: if Lean rejects a theorem.
    """
    if graph not in ("matching", "errors"):
        raise ValueError(f"the graph is 'matching' or 'errors', not {graph!r}")
    if weights is not None and not (graph == "errors" and everything):
        raise ValueError('weights are for graph="errors" and everything=True')
    if weights is not None and weights != "unit":
        weights = Fraction(weights)
    decoders = dict(decoders or {})
    for name in decoders:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in ("run", "anything"):
            raise ValueError(
                f"the name {name!r} for a decoder should consist of small letters and digits"
            )
    model, remark = error_model(circuit)
    strip = None if everything and graph == "errors" else find_strip(matching_graph(model))
    look = list(range(circuit.num_detectors)) if everything or strip is None else strip.detectors
    if len(look) + 1 > exact.MOST_BITS:
        raise Unsupported(
            f"the decoder sees {len(look)} detectors, and exact results need at most {exact.MOST_BITS - 1}"
        )
    # the decoders get the part of the model that they see
    if strip is not None and len(look) < circuit.num_detectors:
        model = strip_model(model, strip)
        strip = find_strip(matching_graph(model))
    small = only(circuit, look)
    program = read_circuit(small)
    if len(program.observables) != 1:
        raise Unsupported(f"this needs exactly one observable, not {len(program.observables)}")
    everyone = list(range(len(look)))
    if graph == "errors":
        strip = None
        edges, forest = _grow(
            error_graph(model) if weights is None else symptom_edges(small, weights)[0], len(look)
        )
        rest: list[Edge] = []
    else:
        edges, rest, forest, why = layout(strip, everyone, program)
        if why:
            raise Unsupported(f"no theorem about matching decoders: {why}")

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    possible, least = exact.possible(program, everyone), _weights(edges, len(look))
    asked = {name: _ask(name, d, model, strip, least, possible) for name, d in decoders.items()}
    if rungs is None:
        rungs = ["anything", "corrects 1", "cheapest 0"]
        for name in sorted(asked, key=lambda d: -asked[d].tolerance):
            rungs += [f"cheapest {name}"] * (asked[name].tolerance > 0)
            rungs += [f"approx {name}"] * ((asked[name].factor or 0) > _PARTS) + [f"just {name}"]
    demands = [_number(r, asked) for r in rungs]
    write(folder, "circuit.stim", circuit_text(small))
    write(folder, "layout.txt", exact.layout_text(everyone, edges, rest, forest, _WEIGHT_BITS))
    lines = ['exact_circuit run "circuit.stim" "layout.txt"']
    for d in asked.values():
        for file, text in d.files.items():
            write(folder, file, text)
        lines += d.commands
    lines += [f"exact_interval run {d}" for d in dict.fromkeys(demands)]
    lines.append('show_statement run "statement.txt"')
    # under another name: for a long circuit the two commands cut the operations into other pieces
    lines += ['circuit_symptoms sym "circuit.stim"'] * (weights is not None)
    imports = "import LerProof.LoadInterval\nimport LerProof.LoadWord\nimport LerProof.Show\n"
    imports += "import LerProof.LoadSymptoms\nimport LerProof.Follows\n" * (weights is not None)
    write(folder, "Ladder.lean", imports + HEADER + "\n".join(lines) + "\n")
    result = lean.compile_file(folder, "Ladder", memory=memory)
    wrong = lean.differences(folder / "statement.txt", program, edges + rest, everyone)
    if wrong:
        raise lean.LeanError("the theorems are about something else: " + "; ".join(wrong[:3]))

    # state all theorems again, with the numbers that this function returns
    found: dict[str, Rung] = {}
    impossible, claims = [], {}
    reports = [m for m in result.messages if re.match(r"interval of |no decoder meets ", m)]
    for name, demand, report in zip(rungs, demands, _spread(demands, reports), strict=True):
        numbers = re.search(_ENDS, report)
        ends = None if numbers is None else [int(x) for x in numbers.groups()]
        theorem, claims[theorem] = _claim(demand, ends, asked)
        if ends is None:
            impossible.append(name)
            continue
        a, ten, a_, b_, b = ends
        found[name] = Rung(
            name,
            theorem,
            (Fraction(a, ten), Fraction(a_, ten)),
            (Fraction(b_, ten), Fraction(b, ten)),
        )
    for name, d in asked.items():
        claim = f"∀ κ, (Spec.cheapest run.graph κ).Kept {d.term} ↔ {d.tolerance} ≤ κ"
        claims[f"tolerance_{name}"] = (
            f"theorem tolerance_{name} : {claim} := run.{name}.tolerance\n"
        )
        if d.factor is not None:
            claim = f"∀ a, {_PARTS} ≤ a → ((Spec.approx run.graph a {_PARTS}).Kept {d.term} ↔ {d.factor} ≤ a)"
            claims[f"factor_{name}"] = f"theorem factor_{name} : {claim} := run.{name}.factor\n"
    if weights is not None:
        what = "The command for the symptoms has read the same circuit"
        claims["same_circuit"] = (
            f"/-- {what}. -/\ntheorem same_circuit : sym.circuit = run.circuit := by decide +kernel\n"
        )
        noise = "Symptoms run.circuit sym.dets sym.obs (priceOf sym.symptoms run.circuit.den)"
        what = "The symptoms of the circuit: a row for each, with the numerator of its price, which bounds its probability"
        claims["symptoms"] = (
            f"/-- {what}. -/\ntheorem symptoms : {noise} := same_circuit ▸ sym.noise\n"
        )
    if weights == "unit":
        claim = "(∀ g ∈ run.graph, g.w = 1) ∧ Graph.Alike run.graph sym.symptoms"
        what = "The edges of the graph are the symptoms of the circuit, and each weighs one"
        proof = "⟨by decide +kernel, alike_of_ok (by decide +kernel)⟩"
        claims["fewest_symptoms"] = (
            f"/-- {what}. -/\ntheorem fewest_symptoms : {claim} := {proof}\n"
        )
    elif isinstance(weights, Fraction):
        u, v = weights.numerator, weights.denominator
        claim = f"Graph.Follows run.graph sym.symptoms run.circuit.den (({u} : Nat) / ({v} : Nat) : Rat)"
        what = f"The edges of the graph are the symptoms of the circuit, with the rounded logarithms of their odds to the base {u}/{v}"
        proof = f"follows_of_ok (u := {u}) (v := {v}) (by decide +kernel)"
        claims["follows_noise"] = f"/-- {what}. -/\ntheorem follows_noise : {claim} := {proof}\n"
    text = (
        "import Ladder\nopen DecoderProof LerProof LerProof.Exact\n\n"
        + "\n".join(claims.values())
        + "\n"
    )
    write(folder, "Claim.lean", text + "".join(f"#print axioms {t}\n" for t in claims))
    messages = lean.compile_file(folder, "Claim", memory=memory).messages
    axioms = sorted(set().union(*(lean.axioms_of(messages, t) for t in claims)))
    if not set(axioms) <= set(lean.AXIOMS):
        raise lean.LeanError("the theorems depend on the axioms " + ", ".join(axioms))
    tolerance = {name: d.tolerance for name, d in asked.items()}
    factor = {name: Fraction(d.factor, _PARTS) for name, d in asked.items() if d.factor is not None}
    out = Ladder(
        list(found.values()), impossible, tolerance, factor, look, folder, axioms, result.seconds
    )
    out.notes += [remark] * bool(remark)
    if weights == "unit":
        out.notes.append("the graph has an edge of weight one for each symptom of the circuit")
    elif weights is not None:
        out.notes.append(
            f"the weight of each symptom is the rounded logarithm of its odds to the base {weights}"
        )
    elif graph == "errors":
        out.notes.append(
            "the weights are those of all errors of the model, not only of PyMatching's edges"
        )
    if len(look) < circuit.num_detectors:
        out.notes.append(f"the decoders see {len(look)} of {circuit.num_detectors} detectors")
    if second_kernel:
        out.second_kernel = lean.second_kernel(folder, "Claim", *claims)
    return out


def _spread(demands: list[str], reports: list[str]) -> list[str]:
    """One report for each demand, also if some demands are equal."""
    of = dict(zip(dict.fromkeys(demands), reports, strict=True))
    return [of[d] for d in demands]
