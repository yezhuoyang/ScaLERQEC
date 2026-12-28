"""Proofs about logical error rates: :func:`certify` chooses a route, and the exact route and the
chain route.
"""

from __future__ import annotations

import json
import operator
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import stim
from scipy.stats import beta

from ..certified import CertifiedMatching
from ..inputs import _read, _with_noise
from . import chain, exact, fewest, lean
from .certificate import (
    HEADER,
    Certificate,
    Claim,
    ContractBroken,
    bounds_in,
    compile_in_parts,
    contract_text,
    finish,
    listed,
    same_numbers,
    write,
)
from .cluster import cluster_graph
from .decoders import ClassWeights, Conformance, compile_decoder, conformance, guarded, matchable
from .estimates import estimate
from .faults import Faults, strip_model, visible_model
from .job import Job
from .model import (
    Edge,
    Program,
    TooStrong,
    Unsupported,
    circuit_text,
    effects,
    error_model,
    matching_graph,
    plain_model,
    read_circuit,
    scaled,
)
from .programs import Checks, WordProgram
from .symptoms import cluster_route, sampled_route, symptom_graph

_QUICK = 12  # up to this many detectors the exact route takes less than a minute
# a bound without samples may be so many times larger than a limit from samples before samples are
# preferred
_MUCH = 10


@dataclass
class _Table:
    """The answers of a decoder for all syndromes on the detectors that it sees."""

    answers: np.ndarray
    decoded: np.ndarray  # rows that were given to the decoder; the others hold zeros
    strip: chain.Strip | None
    kept: Conformance | None = None
    word: WordProgram | None = None
    notes: list[str] = field(default_factory=list)


def _ask(job: Job, look: list[int]) -> _Table:
    """Run the decoder on every syndrome that has an explanation, and compare the answers with the
    contract.
    """
    strip, model, detectors = job.strip, job.model, len(job.program.detectors)
    possible = exact.possible(job.program, look)
    syndromes = exact.every_syndrome(len(look))
    full = np.zeros((len(syndromes), detectors), dtype=np.uint8)
    full[:, look] = syndromes
    if job.is_program:
        assert strip is not None
        number = {d: i for i, d in enumerate(look)}
        columns = [sum(1 << number[d] for d in e.detectors) for e in strip.edges]
        flips, weights = [len(e.observables) for e in strip.edges], [e.weight for e in strip.edges]
        word = job.decoder.program(
            Checks(len(look), columns, flips, Faults(model, strip).odd, weights)
        )
        out = _Table(
            word(syndromes)[:, None], np.ones(len(syndromes), dtype=bool), strip, word=word
        )
    else:
        notes, rows, decoded = [], syndromes, possible
        if job.matching:
            rows, decoded = full, matchable(model, full)
            if len(look) < detectors:
                notes.append(
                    "decoder.table lists PyMatching's answers for syndromes that are zero at the other detectors"
                )
            lost = int((possible & ~decoded).sum())
            if lost:
                notes.append(
                    f"for {lost} syndromes that can occur, PyMatching has no matching; decoder.table answers them with 0"
                )
        elif len(look) < detectors:
            notes.append(
                "the decoder was given the part of the error model that it can see: the detectors "
                + listed(look)
            )
            if strip is not None and look == strip.detectors:
                model = strip_model(model, strip)
                # a smaller model has another scale for its weights
                own = [
                    Edge(e.weight, tuple(look[d] for d in e.detectors), e.observables)
                    for e in matching_graph(model)
                ]
                strip = chain.find_strip(own + strip.rest)
            else:
                model = visible_model(model, look)
        answers = np.zeros((len(rows), len(job.program.observables)), dtype=np.uint8)
        answers[decoded] = compile_decoder(job.decoder, model)(rows[decoded])
        out = _Table(answers, decoded, strip, notes=notes)
    if strip is not None and set(strip.detectors) <= set(look):
        weights_ = ClassWeights(strip)(full[out.decoded])
        out.kept = conformance(weights_, out.answers[out.decoded], job.tolerance)
        if job.guard:
            raw = out.answers[out.decoded]
            out.answers[out.decoded] = guarded(lambda _: raw, strip, job.tolerance)(
                full[out.decoded]
            )
            out.notes.append(
                f"the guard replaced {out.kept.violations} of {out.kept.shots} answers"
            )
            out.kept = conformance(weights_, out.answers[out.decoded], job.tolerance)
    return out


def _layout(
    strip: chain.Strip | None, look: list[int], program: Program
) -> tuple[list[Edge], list[Edge], list[int], str]:
    """The edges between the detectors in ``look``, all others, and a spanning forest; or why there
    is no theorem about matching decoders.
    """
    if strip is None:
        return [], [], [], "there is no graph"
    graph, inside, detectors = strip.edges + strip.rest, set(look), len(program.detectors)
    lost = set(range(detectors)) - {d for e in graph for d in e.detectors}
    if lost & inside:
        return [], [], [], "the decoder sees detectors at which no edge of PyMatching's graph ends"
    if lost:
        flipped = 0
        for _, e in effects(
            program,
            [1 << d if d in lost else 0 for d in range(detectors)] + [0] * len(program.observables),
        ):
            flipped |= e
        if flipped:
            some = listed([d for d in sorted(lost) if flipped >> d & 1])
            return (
                [],
                [],
                [],
                f"no edge of PyMatching's graph ends at the detectors {some}, but some faults flip them",
            )
    own = [bool(inside & set(e.detectors)) for e in graph]
    if not set(strip.detectors) <= inside or any(
        o and not set(e.detectors) <= inside for o, e in zip(own, graph)
    ):
        return (
            [],
            [],
            [],
            "the decoder does not see all detectors of a component of PyMatching's graph",
        )
    edges, rest = [e for o, e in zip(own, graph) if o], [e for o, e in zip(own, graph) if not o]
    forest = [f for o, f in zip(own, strip.forest) if o] + [
        f for o, f in zip(own, strip.forest) if not o
    ]
    return edges, rest, forest, ""


def _exact(job: Job, look: list[int]) -> Certificate:
    folder, program, tolerance = job.folder, job.program, job.tolerance
    detectors, observables = len(program.detectors), len(program.observables)
    if len(look) + observables > exact.MOST_BITS:
        raise Unsupported(
            f"the decoder sees {len(look)} detectors and there are {observables} observables; "
            f"exact results need at most {exact.MOST_BITS} together"
        )
    whole = job.strip is not None and set(job.strip.detectors) <= set(look)
    if job.is_program and (job.guard or job.strip is None or look != job.strip.detectors):
        why = (
            job.missing
            or "they see all detectors on the side of the observable, and there is no guard for them"
        )
        raise Unsupported(f"programs compute with PyMatching's graph: {why}")
    if job.guard and not whole:
        raise Unsupported(
            f"the guard needs PyMatching's graph: {job.missing or 'the decoder does not see enough of it'}"
        )

    table = _ask(job, look)
    word, kept, notes = table.word, table.kept, table.notes
    edges, rest, forest, why = _layout(table.strip, look, program)
    with_graph = not why
    if job.matching and why:
        notes.append(f"no theorem about matching decoders: {job.missing or why}")
    contract = with_graph and kept is not None and kept.kept
    if contract:
        masks = [sum(1 << look.index(d) for d in e.detectors) for e in edges]
        if (exact.explained(masks, len(look)) & ~table.decoded).any():
            contract = False
            notes.append(
                "the contract is not a theorem, because it is also about syndromes that cannot occur"
            )
    write(folder, "layout.txt", exact.layout_text(look, edges, rest, forest))
    write(folder, "decoder.table", exact.table_text(table.answers))
    lines = ['exact_circuit run "circuit.stim" "layout.txt"', "exact_floor run"]
    if word is not None:
        write(folder, "decoder.word", word.text())
        lines += ['word_decoder program "decoder.word" 1500', "exact_program run program"]
        lines += ['show_program program "read.word"', 'show_table program.table "read.table"']
    else:
        lines.append('exact_table run decoder "decoder.table"')
        lines.append(
            f'show_table run.decoder.{"tables" if observables > 1 else "table"} "read.table"'
        )
    if with_graph:
        lines.append(f"exact_matching run {tolerance}")
    if contract:
        lines.append(f"exact_contract run {'decoder' if word is None else 'program'} {tolerance}")
    lines.append('show_statement run "statement.txt"')
    imports = "import LerProof.LoadExact\nimport LerProof.LoadWord\nimport LerProof.Show\n"
    write(folder, "Proof.lean", imports + HEADER + "\n".join(lines) + "\n")
    job.tell(f"exact route: {len(look)} detectors, {len(program.ops)} operations")
    result = lean.compile_file(folder, "Proof")
    same_numbers(folder, "read.table", "decoder.table")
    if word is not None:
        head, _, code = word.text().partition("\n")
        if (folder / "read.word").read_text() != f"{head.split()[-1]}\n{code}":
            raise lean.LeanError("the theorem is about another program")

    out = Certificate("exact", [], folder, kept, None, notes=notes, tolerance=tolerance)
    out.size = {"operations": len(program.ops), "detectors": len(look)}
    out.seconds["proof"] = result.seconds
    messages = result.messages
    text = []

    def between(a: int, b: int, ten: int, rate: str) -> str:
        return f"({a} : Rat) / {ten} ≤ {rate} ∧\n    {rate} ≤ ({b} : Rat) / {ten}"

    a, b, ten = bounds_in(messages, "logical error rate between")
    if word is not None:
        out.running_time = word.time
        what, this = (
            f"The program in decoder.word, a version of {job.decoder}",
            f"Word.decoder {look} program.program program.out",
        )
        text.append(
            f"/-- {what}: its logical error rate, and its running time for every syndrome. -/\ntheorem decoder_rate :\n"
            f"    ({between(a, b, ten, f'run.circuit.ler ({this})')}) ∧\n"
            f"    Word.time program.program = {word.time} := run.program.ler\n"
        )
    else:
        what = "The decoder whose answers are listed in decoder.table"
        this = (
            f"look {look} run.decoder.table"
            if observables == 1
            else f"lookAll {look} run.decoder.tables"
        )
        text.append(
            f"/-- {what}. -/\ntheorem decoder_rate :\n    {between(a, b, ten, f'run.circuit.ler ({this})')} := run.decoder.ler\n"
        )
    out.claims.append(Claim("decoder_rate", what, Fraction(a, ten), Fraction(b, ten)))
    if with_graph:
        words, spec = contract_text(tolerance, job.other)
        report = [m for m in messages if m.startswith("logical error rate between")][-1]
        a, b, ten = bounds_in([report], "logical error rate between")
        text.append(
            f"/-- {words}. -/\ntheorem matching_rate {{D : Nat → Nat}} (h : {spec}) :\n"
            f"    {between(a, b, ten, 'run.circuit.ler D')} := run.matching{tolerance}.ler h\n"
        )
        out.claims.append(Claim("matching_rate", words, Fraction(a, ten), Fraction(b, ten)))
    if contract:
        text.append(
            "/-- It is one of the decoders that `matching_rate` is about, for every syndrome. -/\n"
            f"theorem decoder_contract : {spec.replace(' D', f' ({this})')} :=\n"
            f"    run.{'decoder' if word is None else 'program'}.contract\n"
        )
        limit = f", up to {tolerance} units" if tolerance else ""
        out.claims.append(
            Claim(
                "decoder_contract",
                f"This decoder always answers with a correction of minimum weight{limit}",
            )
        )
    a, _, ten = bounds_in(messages, "no decoder")
    if len(look) == detectors:
        words = "Every decoder at all"
        rate = f"({a} : Rat) / {ten} ≤ run.circuit.ler D"
        text.append(
            f"/-- {words}. -/\ntheorem any_decoder (D : Nat → Nat) : {rate} := run.every D\n"
        )
    else:
        words = f"Every decoder that sees only the detectors {listed(look)}"
        text.append(
            f"/-- {words}. -/\ntheorem any_decoder {{D : Nat → Nat}}\n"
            f"    (h : ∀ s s', select {look} s = select {look} s' → D s = D s') :\n"
            f"    ({a} : Rat) / {ten} ≤ run.circuit.ler D := run.floor h\n"
        )
    out.claims.append(Claim("any_decoder", words, Fraction(a, ten), None))
    # a decoder that sees less gets a smaller error model, and PyMatching scales its weights differently
    whole_graph = job.strip is not None and sorted(edges + rest) == sorted(
        job.strip.edges + job.strip.rest
    )
    kind = "matching graph" if whole_graph else "visible matching graph"
    finish(
        folder,
        out,
        "\n".join(text),
        program,
        edges + rest if with_graph else None,
        look,
        job.second,
        kind=kind,
    )
    return out


def strip_mask(strip: chain.Strip) -> int:
    """The detectors in the part of the graph that the observable crosses, as a bit mask."""
    return sum(1 << d for d in strip.detectors)


def _program_claims(
    job: Job, rate: str, bound: Fraction, tolerance: int
) -> tuple[str, list[Claim]]:
    """The theorems about our decoder for matching, a program that checks each answer, and their
    claims.
    """
    decoder = CertifiedMatching(job.model)
    n, long, size = decoder.num_detectors, decoder.longest, len(decoder.code)
    words = "The decoder `matching`, a program that checks each proposal: the probability that it has an answer, and that this is not what the errors did to the observable"
    runs = f"This program is compiled to {size} RV32IM instructions, which give its answers"
    text = f"""
/-- The machine code that `matching` runs for every shot. -/
def code : List Nat := {decoder.code.tolist()}

/-- The compiler, which is proved, makes it of the program. -/
theorem matching_code : Checker.program.words = code := by decide +kernel

theorem matching_ready : Checker.ready run.graph {n} {long} = true := by decide +kernel

theorem proper : run.circuit.Proper := Circuit.proper_of_all (by decide +kernel)

/-- {words}. `propose` can be any
program that suggests corrections, and the order of the edges does not matter. -/
theorem program_bound {{G : Graph}} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    run.circuit.otherAnswer (matching G {n} {long} propose) ≤ {rate} :=
  Rat.le_trans (Circuit.otherAnswer_le proper (matching_certified (lightest G)))
    (matching_bound ((Checker.certified_any_order order matching_ready propose).mono (Nat.zero_le {tolerance})))

/-- {runs}.
If the processor stops with a zero in `x1`, there is no answer. -/
theorem program_answers {{G : Graph}} (order : G.Perm run.graph) (propose : Nat → List Nat) {{s : Nat}} (h : s < 2 ^ {n}) :
    let memory := Checker.image G {n} s ((propose s).take {long})
    let answer := Checker.certified G {n} {long} propose (lightest G) s
    ∃ steps c, Machine.run code memory.length steps (Machine.boot memory) = some c ∧
      (c.reg 1 = 1 ∧ answer = c.reg 24 ∨ c.reg 1 = 0 ∧ answer = lightest G s) :=
  matching_code ▸ Checker.certified_runs (Checker.ready_perm order matching_ready) propose _ h
"""
    claims = [Claim("program_bound", words, None, bound), Claim("program_answers", runs)]
    assert job.strip is not None
    if len(job.strip.detectors) < n:
        mask = strip_mask(job.strip)
        words = "The same decoder, which is given only the detectors in the part of the graph that the observable crosses"
        text += f"""
/-- No edge joins this part to the rest, and the rest does not flip the observable. -/
theorem falls_apart : fallsApart run.graph {mask} = true := by decide +kernel

/-- {words}. -/
theorem one_basis_bound {{G : Graph}} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    run.circuit.otherAnswer (fun s => matching G {n} {long} propose (s &&& {mask})) ≤ {rate} :=
  Rat.le_trans (Circuit.otherAnswer_le proper (fun s => matching_certified (lightest G) (s &&& {mask})))
    (matching_bound ((onlyOn_minWeight falls_apart
      (Checker.certified_any_order order matching_ready propose)).mono (Nat.zero_le {tolerance})))
"""
        claims.append(Claim("one_basis_bound", words, None, bound))
    return text, claims


def _chain(
    job: Job,
    price: list[Fraction],
    resolution: float | None,
    shots: int,
    seed: int | None,
    route: str = "chain",
) -> Certificate:
    """The bound for matching from all chains (``"chain"``), from the chain with the fewest faults
    (``"fewest"``), or the lower one of the two (``"auto"``).
    """
    folder, program, strip, tolerance = job.folder, job.program, job.strip, job.tolerance
    assert strip is not None
    start = time.time()
    # the estimate needs these tables in any case
    table = chain.search(strip, price, resolution, tolerance)
    sharp = None
    if route != "chain":
        try:
            sharp = fewest.search(strip, price, resolution, tolerance)
        except TooStrong:
            if route == "fewest":
                raise
        if route == "auto" and sharp is not None and sharp.bound >= table.bound:
            sharp = None
    out = Certificate(
        "chain" if sharp is None else "fewest",
        [],
        folder,
        seconds={"search": time.time() - start},
        tolerance=tolerance,
    )
    if sharp is None:
        bound, pairs, slacks = table.bound, len(table.runs.other), table.lanes
        numbers, module = chain.certificate_text(table), "LoadLocal"
        megabytes = chain.tables_megabytes(numbers)
    else:
        bound, pairs, slacks = sharp.bound, len(sharp.gaps.other), int(sharp.top.max()) + 1
        numbers, module = fewest.certificate_text(sharp), "LoadFewest"
        megabytes = fewest.tables_megabytes(sharp)
    job.tell(
        f"{out.route} route: {strip.n} detectors, {len(program.ops)} operations, bound {bound:.4g} if Lean accepts it"
    )
    out.size = {
        "operations": len(program.ops),
        "detectors": strip.n,
        "edges": len(strip.edges),
        "pairs": pairs,
        "slacks": slacks,
    }
    if shots:
        start = time.time()
        predict = compile_decoder(job.decoder, job.model)
        if job.guard:
            predict = guarded(predict, strip, tolerance)
        out.estimate = estimate(table, job.noise, predict, shots, seed)
        out.conformance = out.estimate.near
        out.seconds["samples"] = time.time() - start
        job.tell(
            f"near a failure, the decoder {out.estimate.near}; logical error rate {out.estimate}"
        )
        if not out.estimate.kept:
            raise ContractBroken(out.estimate.near, out.estimate.ordinary)
    else:
        out.notes.append(
            "the decoder was not run, so it was not tested whether it keeps the contract"
        )
    if job.guard:
        out.notes.append(
            "the bound is about the guarded decoder: `guarded` replaces answers outside the contract by one of minimum weight"
        )
    write(folder, "certificate.txt", numbers)
    result = compile_in_parts(
        folder,
        "Proof",
        f"import LerProof.{module}\nimport LerProof.Show\n",
        'circuit_certificate run "circuit.stim" "certificate.txt"',
        'show_statement run "statement.txt"\n',
        megabytes,
    )
    out.seconds["proof"] = result.seconds
    top, _, ten = bounds_in(result.messages, "logical error rate at most")
    words, spec = contract_text(tolerance, job.other)
    rate = f"({top} : Rat) / {ten}"
    text = (
        f"/-- {words}. -/\ntheorem matching_bound {{D : Nat → Nat}} (h : {spec}) :\n"
        f"    run.circuit.ler D ≤ {rate} := run.bound h\n"
        "\n/-- The same as a triple: without an error before, and with noise in the circuit, the decoder does not find the\n"
        "observables with at most this probability. -/\n"
        f"theorem matching_triple {{D : Nat → Nat}} (h : {spec}) :\n"
        "    Risk (fun r => r = ⟨.none, 0⟩) (run.circuit.experiment D)\n"
        f"      (fun r => r.out = parities r.frame.m run.circuit.observables) ({rate}) :=\n"
        "  (Circuit.ler_iff_risk _ _ _).2 (matching_bound h)\n"
    )
    out.claims = [Claim("matching_bound", words, None, Fraction(top, ten))]
    if job.guard:
        words_ = "Any program whose answers are only used with a proof that they keep the contract, and `lightest` otherwise"
        text += (
            f"\n/-- {words_}. -/\ntheorem guarded_bound (propose : Nat → List Nat × List Cut) :\n"
            f"    run.circuit.ler (guarded run.graph {tolerance} propose (lightest run.graph)) ≤ {rate} :=\n"
            "  matching_bound (guarded_minWeight (Nat.zero_le _) propose (lightest_minWeight _))\n"
        )
        out.claims.append(Claim("guarded_bound", words_, None, Fraction(top, ten)))
    elif job.checked and not job.other:
        text_, claims = _program_claims(job, rate, Fraction(top, ten), tolerance)
        text += text_
        out.claims += claims
    else:
        words_ = "The decoder `lightest`, a program in Lean that is proved to keep this contract"
        text += (
            f"\n/-- {words_}. -/\ntheorem lightest_bound : run.circuit.ler (lightest run.graph) ≤ {rate} :=\n"
            "  matching_bound ((lightest_minWeight _).mono (Nat.zero_le _))\n"
        )
        out.claims.append(Claim("lightest_bound", words_, None, Fraction(top, ten)))
    counted = [
        int(x)
        for m in result.messages
        for x in re.findall(r"at least (\d+) faults in a failure", m)
    ]
    if counted:
        out.faults = t = counted[0]
        text += (
            "\n/-- The same decoder, with the same weights, for every circuit with weaker noise: no fault is more than `r` times as\n"
            "likely. -/\n"
            f"theorem weaker_noise {{D : Nat → Nat}} (h : {spec}) {{r : Rat}} (h₀ : 0 ≤ r) (h₁ : r ≤ 1)\n"
            f"    {{C : Circuit}} (weaker : C.Below r run.circuit) : C.ler D ≤ r ^ {t} * ({rate}) :=\n"
            "  run.weaker h₀ h₁ weaker h\n"
            "\n/-- If at most so many faults occur, wherever they are in the circuit, the answer is what they did to the observables. -/\n"
            f"theorem faults_corrected {{D : Nat → Nat}} (h : {spec}) : run.circuit.Corrects D {t - 1} := run.corrects h\n"
        )
        same, _ = contract_text(tolerance, job.other, "circuit.stim")
        weaker = ", on every circuit that differs only in its noise, if no fault is more than r <= 1 times as likely as in this one"
        few = "single fault" if t == 2 else f"combination of up to {t - 1} faults"
        out.claims += [
            Claim("weaker_noise", same + weaker, None, Fraction(top, ten), t),
            Claim(
                "faults_corrected",
                f"{words} gives what they did to the observables, after every {few} of the circuit",
            ),
        ]
    finish(folder, out, text, program, strip.edges + strip.rest, None, job.second)
    return out


def _harmless(job: Job, route: str, search: dict[str, Any]) -> Certificate:
    """Prove how many faults are harmless. If the noise is too strong for a certificate, there is
    one for the same circuit with weaker noise, and it says the same about the number of faults.
    """
    if job.is_program:
        raise Unsupported("programs are only proved in the exact route")
    factor = Fraction(1)
    while True:
        same = factor == 1
        try:
            found = certify(
                job.circuit if same else scaled(job.circuit, factor),
                route=route,
                shots=0,
                tolerance=job.tolerance,
                weights_from=None if same and not job.other else job.weights,
                directory=job.folder,
                tell=job.tell,
                **search,
            )
            break
        except TooStrong as e:
            factor *= e.factor
            if factor < Fraction(1, 10**12):
                raise
    if factor < 1:
        job.tell(f"this certificate is for {1 / factor} times weaker noise")
    return found


def _weak(out: Certificate, shots: int, risk: float) -> str | None:
    """Says so if the bound is far above the limit that one can expect from so many ordinary
    shots.
    """
    rate = out.estimate.value if out.estimate else 0.0
    limit = float(beta.isf(risk, rate * shots + 1, max(shots - rate * shots, 1)))
    if not out.estimate or out.bound <= _MUCH * limit:
        return None
    return f"the bound {float(out.bound):.3g} is far above the limit that {shots} shots can show, which is about {limit:.2g}"


def noisy_circuit(source: Any, noise: Any = None) -> stim.Circuit:
    """The circuit of any input that :func:`scalerqec.logical_error_rate` takes, with its noise.

    Raises:
        Unsupported: for an error model, which has no operations, and for leakage and T gates.
    """
    found = _read(source)
    if not isinstance(found, stim.Circuit):
        what = "error models" if isinstance(found, stim.DetectorErrorModel) else "this circuit"
        raise Unsupported(f"the theorems are about noisy Clifford circuits, not about {what}")
    return found if noise is None else _with_noise(found, None, noise)[0]


def fingerprints(circuit: stim.Circuit) -> dict[str, str]:
    """The SHA-256 of a circuit, of PyMatching's graph for it, and of its symptoms, which are the graph
    of the cluster route. A certificate shows these numbers for what its theorems are about. If a
    circuit has no such graph, the number is left out.
    """
    program = read_circuit(circuit)
    graphs = {
        "matching graph": lambda: matching_graph(error_model(circuit)[0]),
        "symptoms": lambda: symptom_graph(cluster_graph(circuit)),
    }
    out = lean.fingerprints(program)
    for name, graph in graphs.items():
        try:
            out[name] = lean.fingerprints(program, graph())["graph"]
        except Unsupported:
            pass
    return out


def certify(
    circuit: Any,
    decoder: Any = None,
    *,
    noise: Any = None,
    tolerance: int = 0,
    route: str = "auto",
    shots: int | None = None,
    seed: int | None = None,
    guard: bool = False,
    resolution: float | None = None,
    states: int = 20_000,
    classes: bool = False,
    factors: Sequence[Fraction | float | str] = (Fraction(1, 10), Fraction(1, 100)),
    confidence: float | str = 0.999,
    look: Sequence[int] | None = None,
    weights_from: stim.Circuit | None = None,
    directory: str | Path | None = None,
    second_kernel: bool = False,
    tell: Callable[[str], None] = lean.say,
) -> Certificate:
    """Prove a bound on the logical error rate of ``decoder`` for a noisy ``circuit``.

    There are six routes to a theorem:

    * ``"exact"``: small circuits get their exact rate, for any decoder and any number of
      observables;
    * ``"chain"``: for circuits of any size whose faults flip at most two detectors each, like those
      of surface codes. They need one observable that separates two boundaries of the matching
      graph, and a decoder that keeps the matching contract (see :mod:`scalerqec.certify.decoders`);
    * ``"fewest"``: for the same circuits. The bound counts only the chain with the fewest faults, so
      it is lower, and the proof takes longer (see :mod:`scalerqec.certify.fewest`);
    * ``"cluster"``: for circuits whose faults flip up to seven detectors, like those of quantum
      LDPC codes. The bound is about decoders that explain each syndrome with the fewest symptoms
      (see :mod:`scalerqec.certify.cluster`);
    * ``"strata"``: for noise that is too strong for such bounds. The proof says how many faults are
      harmless, and the decoder runs on random patterns with more faults (see
      :mod:`scalerqec.certify.strata`);
    * ``"sampled"``: for all other circuits. The decoder runs on many random shots, and the theorem
      says what they prove.

    In the chain and the cluster route the decoder only runs on ``2 * shots`` syndromes, to test the
    contract and to estimate the rate; the proof does not run it at all.

    With ``"auto"`` the first four routes are tried in this order, and the lower one of the two
    bounds along chains is proved. If the noise is too strong for a bound, or if as many shots would
    show a limit that is more than ten times smaller, then ``"strata"`` follows.

    Args:
        circuit: A ``stim.Circuit``, its text, a file with one, or a code of ``scalerqec.QEC``.
        noise: A noise model such as ``SI1000NoiseModel(0.001)``, *instead of* the noise in the
            circuit. Without it the circuit must bring its noise.
        decoder: Everything that :class:`scalerqec.Decoder` takes, such as ``"pymatching"``,
            ``"correlated"``, ``"bposd"`` or a decoder of sinter; ``"relay-bp"`` (from the package
            ``relay-bp``); ``"lightest"`` (an exact search, for the cluster route); or
            :class:`BpOsdProgram`, :class:`RelayBpProgram` or :class:`ViterbiProgram` for a program
            whose running time is proved as well. By default PyMatching, and in the cluster route
            BP+OSD with the guard.
        tolerance: How far above the minimum weight an answer may be, in the integer units of
            PyMatching's weights.
        route: ``"exact"``, ``"chain"``, ``"fewest"``, ``"cluster"``, ``"strata"``, ``"sampled"`` or
            ``"auto"``.
        shots: In the chain and the cluster route, how many syndromes near a failure and how many
            ordinary ones the decoder gets; 1000 by default. With 0 the decoder is not tested, and
            the result is only about decoders that keep the contract. In the strata and the sampled
            route the number of shots, 100,000 by default.
        seed: For the random syndromes.
        guard: Replace answers outside the contract by answers of minimum weight.
        resolution: For the two routes along chains: the number of steps for the weight of the
            heaviest edge. A larger one gives a better bound.
        states: For the cluster route: how large the search for logical operators may become. A
            larger one gives a better bound.
        classes: For the cluster route: also list the halves of the smallest logical operators. This
            proves a lower bound for every decoder, an interval for the decoders that explain each
            syndrome with the fewest symptoms, one for those that also break ties by majority, and a
            bound that counts a tie once (see :mod:`scalerqec.certify.classes`).
        factors: For the cluster route: also prove bounds for noise that is so many times as strong
            as in the circuit.
        confidence: For the strata and the sampled route: the probability that the limit is not too
            low.
        look: The detectors that the decoder sees, for exact results. By default all of them, or
            those on the side of the observable if there are too many.
        weights_from: The decoder is made for the error model of this circuit, which has other
            noise. By default it is made for ``circuit`` itself.
        directory: Where to put the proof. By default a new temporary folder.
        second_kernel: Also check the proof with an independent kernel, see
            :func:`scalerqec.certify.lean.second_kernel`.
        tell: Gets short messages about the progress.

    Raises:
        Unsupported: if no proof is available for this circuit. The message says why.
        ContractBroken: if the decoder left the contract on a sampled syndrome.
        LeanError: if Lean is missing or rejects the proof.
    """
    if route not in ("auto", "exact", "chain", "fewest", "cluster", "strata", "sampled"):
        raise ValueError(
            "route is 'auto', 'exact', 'chain', 'fewest', 'cluster', 'strata' or 'sampled'"
        )
    many = operator.index(100_000 if shots is None else shots)
    shots = operator.index(1000 if shots is None else shots)
    tolerance, states = operator.index(tolerance), operator.index(states)
    if tolerance < 0 or shots < 0:
        raise ValueError("tolerance and shots cannot be negative")
    if resolution is not None and not resolution > 0:
        raise ValueError("resolution must be positive")
    parts = [f if isinstance(f, Fraction) else Fraction(str(f)) for f in factors]
    if not all(0 < f < 1 for f in parts):
        raise ValueError("the factors lie between zero and one")
    circuit = noisy_circuit(circuit, noise)
    program = read_circuit(circuit)
    if not program.observables:
        raise Unsupported("the circuit has no observable")
    chosen = None if look is None else sorted({operator.index(d) for d in look})
    if look is not None and chosen is not None:
        if len(chosen) != len(look) or not set(chosen) <= set(range(len(program.detectors))):
            raise ValueError("look must list different detectors of the circuit")
        if route not in ("auto", "exact"):
            raise ValueError(
                "look is for exact results: in the other routes the decoder sees all detectors"
            )
    if second_kernel:
        lean.second_kernel_tools()

    if weights_from is not None and (
        weights_from.num_detectors,
        weights_from.num_observables,
    ) != (circuit.num_detectors, circuit.num_observables):
        raise ValueError("the circuit for the weights has other detectors or observables")
    lean.require()  # before the long search
    weights = circuit if weights_from is None else weights_from
    plain = plain_model(circuit)
    model, remark = error_model(weights)
    strip, missing = None, ""
    try:
        if len(program.observables) > 1:
            raise Unsupported("the theorems about matching need exactly one observable")
        strip = chain.find_strip(matching_graph(model))
    except Unsupported as e:
        missing = str(e)
    folder = Path(directory) if directory else Path(tempfile.mkdtemp(prefix="certificate-"))
    folder.mkdir(parents=True, exist_ok=True)
    write(folder, "circuit.stim", circuit_text(circuit))
    if weights_from is not None:
        write(folder, "weights.stim", circuit_text(weights_from))
    named = decoder is not None
    job = Job(
        folder,
        circuit,
        weights,
        program,
        plain,
        model,
        strip,
        missing,
        decoder,
        tolerance,
        guard,
        second_kernel,
        tell,
    )
    if not named:
        job.decoder = "pymatching"

    price, why = None, missing  # why there can be no proof along chains
    if job.is_program:
        why = "programs are only proved in the exact route"
    elif strip is not None:
        try:
            price = chain.edge_prices(strip, program)
        except Unsupported as e:
            why = str(e)
    if why and remark and len(program.observables) == 1:
        why += f" ({remark})"
    seen = job.own_look() if chosen is None else chosen
    bits = len(seen) + len(program.observables)
    small = bits <= exact.MOST_BITS

    ldpc = job if named else replace(job, decoder="bposd", guard=True)

    own = ldpc if price is None else job  # with the decoder for the route that is possible

    def prove() -> Certificate:
        if price is None:
            return cluster_route(own, parts, states, shots, seed, classes)
        return _chain(own, price, resolution, shots, seed, "auto")

    def harmless() -> Certificate:
        if price is None:
            return _harmless(own, "cluster", dict(states=states))
        return _harmless(own, "chain", dict(resolution=resolution))

    def strata(base: Certificate) -> Certificate:
        options: dict[str, Any] = dict(
            shots=many, confidence=confidence, seed=seed, second_kernel=second_kernel
        )
        return base.stratified(circuit, own.decoder, guard=own.guard, **options, tell=tell)

    if route == "strata":
        return strata(harmless())
    if route == "sampled":
        out = sampled_route(job, many, confidence, seed)
    elif route == "cluster":
        out = cluster_route(ldpc, parts, states, shots, seed, classes)
    elif route in ("chain", "fewest"):
        if price is None:
            raise Unsupported(f"{why}; route='exact' is possible" if small else why)
        out = _chain(job, price, resolution, shots, seed, route)
    elif (
        route == "exact"
        or chosen is not None
        or bits <= _QUICK
        or (small and not (price and (job.matching or guard)))
    ):
        out = _exact(job, seen)
    else:
        if price is None and job.is_program:
            raise Unsupported(f"no proof along chains: {why}")
        if price is None:
            tell(f"no proof along chains: {why}")
        base, risk = None, 1 - float(confidence)
        try:
            out = base = prove()
            doubt = _weak(out, many, risk) if many >= 1000 else None
        except (Unsupported, ContractBroken) as e:
            doubt = str(e)
            if not small:
                if isinstance(e, ContractBroken):
                    raise
                if not isinstance(e, TooStrong):
                    raise Unsupported(
                        f"no proof along chains: {why}; no proof with logical operators: {e}; and {len(seen)} detectors are "
                        "too many for exact results.  route='sampled' is possible"
                        if price is None
                        else f"{e}.  route='sampled' is possible"
                    ) from e
                if many < 1000:
                    raise Unsupported(
                        f"{e}; route='strata' with at least 1000 shots is possible"
                    ) from e
        if doubt is not None:
            tell(doubt)
            if small:
                out = _exact(job, seen)
            else:
                return strata(base or harmless())
    if remark and out.route != "cluster":
        out.notes.append(remark)
    write(folder, "summary.json", json.dumps(out.summary(), indent=1) + "\n")
    return out
