"""The routes for circuits whose faults flip more than two detectors, as those of quantum LDPC
codes.

* *Cluster*: the *symptoms* of a circuit are the different effects of its faults. The certificate
  counts the logical operators that consist of few symptoms (:mod:`scalerqec.certify.cluster`), and
  the theorem holds for every decoder that explains each syndrome with the fewest symptoms. Belief
  propagation with a guard is such a decoder.
* *Sampled*: for circuits without a useful bound. The decoder runs many times, and the theorem says
  how unlikely so few failures would be if the logical error rate were larger than some limit.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import classes as halves_classes
from . import cluster, lean, lightest
from .certificate import (
    HEADER,
    NO_LIMIT,
    Certificate,
    Claim,
    ContractBroken,
    bounds_in,
    finish,
    write,
)
from .decoders import Predictor, compile_decoder
from .estimates import Estimate, bernstein, direct_estimate
from .halves import Halves
from .job import Job
from .lightest import Conformance, Hypergraph
from .model import Edge, TooStrong, Unsupported, plain_model

_LIST = 100_000  # the estimate uses a list with at most so many logical operators
_BATCH = 10_000  # shots that are in memory at the same time
# patterns that one run of Lean checks; a longer list of classes is divided over several files
PARTS = 200_000


class Answers:
    """Tells whether the answers of a decoder have an explanation with the fewest symptoms.

    An answer consists of the observables that the decoder wants to flip. It is good if one of the
    lightest explanations of the syndrome flips the same ones. So the decoder need not say which
    explanation it has chosen.
    """

    def __init__(self, graph: Hypergraph):
        self.graph = graph
        detectors = graph.detectors
        rows = [(w, (*d, *(detectors + o for o in flips)), ()) for w, d, flips in graph.edges]
        # the observables are detectors here
        self.both = Hypergraph(rows, detectors + graph.observables, 0)

    def _judge(
        self, syndromes: np.ndarray, answers: np.ndarray, limit: int = lightest.LIMIT
    ) -> tuple[lightest.Explanations, np.ndarray, np.ndarray]:
        """The lightest explanations, which answers have none of the same weight, and for which of
        them this is known.
        """
        best = self.graph.lightest_batch(syndromes, limit=limit, ties=False)
        same = self.both.lightest_batch(np.c_[syndromes, answers], best.weight, limit, ties=False)
        return best, same.weight < 0, best.finished & same.finished

    def test(
        self, syndromes: np.ndarray, answers: np.ndarray, limit: int = lightest.LIMIT
    ) -> Conformance:
        """Compare the answers with the lightest explanations of their syndromes."""
        best, bad, known = self._judge(syndromes, answers, limit)
        broken = np.nonzero(bad & known)[0]
        worst = 0
        if len(broken):
            own = self.both.lightest_batch(
                np.c_[syndromes, answers][broken], limit=limit // 10, ties=False
            )
            worst = int(np.where(own.weight >= 0, own.weight - best.weight[broken], 1).max())
        return Conformance(len(syndromes), len(broken), worst, 0, undecided=int((~known).sum()))

    def mend(
        self, syndromes: np.ndarray, answers: np.ndarray, limit: int = lightest.LIMIT
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replace the bad answers by those of a lightest explanation. Also tells for which
        syndromes the search has finished within ``limit`` nodes; the other answers mean nothing.
        """
        out = np.array(answers, dtype=np.uint8)
        best, bad, known = self._judge(syndromes, out, limit)
        out[bad] = self.graph.outcomes(best.corrections[bad])[1]
        return out, known

    def guard(self, predict: Predictor) -> Predictor:
        """A decoder without bad answers."""

        def wrapped(syndromes: np.ndarray) -> np.ndarray:
            answers, known = self.mend(syndromes, predict(syndromes))
            if not known.all():
                raise lightest.Undecided(
                    f"the search for the lightest explanation was stopped for {(~known).sum()} syndromes"
                )
            return answers

        return wrapped


def _predictor(job: Job, graph: Hypergraph, answers: Answers | None = None) -> Predictor:
    """The decoder of the job, with its guard if it has one. ``graph`` has the noise that the
    decoder is made for.
    """
    name = job.decoder if isinstance(job.decoder, str) else ""
    if name == "lightest" or (job.guard and name in lightest.PROPOSERS):
        return lightest.guarded(name, graph)
    predict = compile_decoder(job.decoder, job.model)
    if job.guard:
        assert answers is not None
        return answers.guard(predict)
    return predict


class Counted(NamedTuple):
    """The symptoms of a circuit, and the search that counts the logical operators."""

    graph: cluster.ClusterGraph
    moves: cluster.Symmetries
    forest: cluster.Forest


def _estimate(
    graph: Hypergraph,
    predict: Predictor,
    answers: Answers,
    counted: Counted,
    bound: float,
    shots: int,
    seed: int | None,
) -> Estimate:
    """Test the decoder on ``shots`` syndromes close to a failure and on as many ordinary ones, and
    estimate its logical error rate.
    """
    rng = np.random.default_rng(seed)

    def test(patterns: np.ndarray) -> tuple[np.ndarray, Conformance]:
        syndromes, flips = graph.outcomes(patterns)
        out = np.asarray(predict(np.array(syndromes)))
        return (out != flips).any(1), answers.test(syndromes, out)

    lost, ordinary = test(graph.sample_some(rng, shots))
    assert graph.probability is not None
    some = float(-np.expm1(np.log1p(-graph.probability).sum()))
    # all logical operators up to some size, as long as the list does not become too large
    count, top = counted.forest.count, counted.forest.size
    while top and sum(map(count, range(top + 1))) > _LIST:
        top -= 1
    if not any(map(count, range(top + 1))):
        return direct_estimate(lost, some, ordinary, ordinary)
    operators = cluster.logical_operators(counted.graph, counted.moves, counted.forest, top)
    halves = Halves(graph, operators)
    patterns, weights = halves.patterns(rng, shots)
    wrong, near = test(patterns)
    direct = direct_estimate(lost, some, near, ordinary)
    if not direct.kept:
        return direct
    # Failures that contain no half of an operator on the list contain one of a larger operator.
    q, T = counted.graph.largest, counted.graph.total
    rest = cluster.best_bound(lambda w: count(w) if w > top else 0, q, T)
    x = np.where(wrong, weights, 0.0)
    value, far = float(x.mean()), bernstein(x, halves.total)
    error = float(x.std(ddof=1)) / math.sqrt(shots) if shots > 1 else halves.total
    low, high = max(0.0, value - far), min(bound, value + far + float(rest))
    if high - low > direct.high - direct.low:
        return direct
    return Estimate(value, error, low, high, 2 * shots, int(wrong.sum()), near, ordinary)


def cluster_route(
    job: Job,
    factors: Sequence[Fraction],
    states: int,
    shots: int,
    seed: int | None,
    classes: bool = False,
) -> Certificate:
    """Count the logical operators, and prove a bound for every decoder that explains each syndrome
    with the fewest symptoms.

    With ``classes``, the halves of the smallest logical operators are listed as well (see
    :mod:`scalerqec.certify.classes`). This gives a floor for every decoder, an interval for the
    decoders that explain each syndrome with the fewest symptoms, a narrower one for those that also
    break ties by majority, and a union bound that counts a tie once.
    """
    folder, program = job.folder, job.program
    if job.is_program:
        raise Unsupported("programs are only proved in the exact route")
    if job.tolerance:
        raise Unsupported(
            "each symptom weighs the same in the cluster route, so there is no tolerance"
        )
    start = time.time()
    graph = cluster.cluster_graph(job.circuit)
    moves = cluster.symmetries(graph)
    forest = cluster.choose_size(graph, moves, factors, limit=states)
    claims = cluster.bounds(graph, forest, factors)
    limits = None
    if classes:
        forest, limits = halves_classes.limits(graph, moves, forest, states)
        claims = cluster.bounds(graph, forest, factors)
    if claims[0].value >= 1:
        tenths = [Fraction(1, 10**k) for k in range(1, 10)]
        useful = [
            f
            for f, claim in zip(tenths, cluster.bounds(graph, forest, tenths)[1:])
            if claim.value < 1
        ]
        raise TooStrong(
            f"the noise is too strong for the cluster route: the {len(graph.edges)} symptoms have too many logical operators",
            max(useful, default=tenths[-1]),
        )
    out = Certificate("cluster", [], folder, seconds={"search": time.time() - start})
    out.distance = distance = forest.distance
    out.size = {
        "operations": len(program.ops),
        "detectors": graph.detectors,
        "edges": len(graph.edges),
        "states": forest.nodes,
        "searched": forest.size,
    }
    job.tell(
        f"cluster route: {len(graph.edges)} symptoms, {forest.nodes} states, bound {claims[0].value:.4g} if Lean accepts it"
    )
    if shots:
        start = time.time()
        faults, own = (Hypergraph.from_model(plain_model(c)) for c in (job.circuit, job.weights))
        if not faults.edges == own.edges == [(1, *e) for e in _pairs(graph)]:
            raise Unsupported(
                "Stim's error model has other symptoms than the circuit, or the decoder has other ones"
            )
        answers = Answers(faults)
        predict = _predictor(job, own, answers)
        out.estimate = _estimate(
            faults, predict, answers, Counted(graph, moves, forest), claims[0].value, shots, seed
        )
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
            "the bound is about the guarded decoder: an answer that needs too many symptoms is replaced by one with the fewest"
        )
    write(folder, "certificate.txt", cluster.certificate_text(graph, moves, forest, claims))
    begin = f'cluster_certificate run "circuit.stim" "certificate.txt"\n{NO_LIMIT}show_statement run "statement.txt"\n'
    more, parts = "", 1
    if limits:
        out.notes += limits.notes
        if limits.classes:
            write(folder, "halves.txt", limits.text())
            more = 'cluster_halves run "certificate.txt" "halves.txt" 100\n'
            out.size["patterns"] = limits.classes.count
            parts = -(-limits.classes.count // PARTS)
        elif limits.tie:
            more = "cluster_ties run {} {} {}\n".format(*limits.tie)
    # No limit on the kernel's work: its heartbeats add up over all checks of a file, and each check
    # ends by itself.
    head = (
        f"import LerProof.{'LoadHalves' if more else 'LoadCluster'}\nimport LerProof.Show\n"
        + HEADER
        + NO_LIMIT
    )
    if parts > 1:
        messages, out.seconds["proof"] = _in_parts(folder, head, begin, more, parts)
    else:
        write(folder, "Proof.lean", head + begin + more)
        result = lean.compile_file(folder, "Proof")
        messages, out.seconds["proof"] = result.messages, result.seconds
    top, _, ten = bounds_in(messages, "logical error rate at most")
    words, spec = (
        "Every decoder that explains each syndrome with the fewest symptoms",
        "MinWeight run.graph D",
    )
    bound_ = f"({top} : Rat) / {ten}"
    text = (
        f"/-- {words}. -/\ntheorem fewest_bound {{D : Nat → Nat}} (h : {spec}) :\n"
        f"    run.circuit.ler D ≤ {bound_} := run.bound h\n"
    )
    out.claims = [Claim("fewest_bound", words, None, Fraction(top, ten))]
    if limits:
        new, added = _limit_claims(messages, words, spec)
        out.claims += new
        text += added
    if job.guard:
        words_ = "Any program whose answers are only used with a proof that they keep the contract, and `lightest` otherwise"
        text += (
            f"\n/-- {words_}.\nThe amounts of the cuts are multiples of `1 / m`. -/\n"
            "theorem guarded_bound {m : Nat} (hm : 0 < m) (propose : Nat → List Nat × List Cut) :\n"
            f"    run.circuit.ler (guarded (run.graph.scale m) (m - 1) propose (lightest run.graph)) ≤ {bound_} :=\n"
            "  fewest_bound (guarded_minWeight_unit hm propose (lightest_minWeight _))\n"
        )
        out.claims.append(Claim("guarded_bound", words_, None, Fraction(top, ten)))
    else:
        words_ = "The decoder `lightest`, a program in Lean that is proved to keep this contract"
        text += (
            f"\n/-- {words_}. -/\ntheorem lightest_bound : run.circuit.ler (lightest run.graph) ≤ {bound_} :=\n"
            "  fewest_bound (lightest_minWeight _)\n"
        )
        out.claims.append(Claim("lightest_bound", words_, None, Fraction(top, ten)))
    weaker = "on every circuit that differs only in its noise, if no fault is more than {} times as likely as in this one"
    for i, claim in enumerate(claims[1:], 1):
        r = claim.factor
        said = f"{words}, {weaker.format(r)}"
        text += (
            f"\n/-- {said}. -/\ntheorem weaker_noise_{i} {{D : Nat → Nat}} (h : {spec}) {{C : Circuit}}\n"
            f"    (weaker : C.Below (({r.numerator} : Rat) / {r.denominator}) run.circuit) :\n"
            f"    C.ler D ≤ ({claim.numerator} : Rat) / {claim.denominator} := run.at{i} h weaker\n"
        )
        out.claims.append(
            Claim(f"weaker_noise_{i}", said, None, Fraction(claim.numerator, claim.denominator))
        )
    t = (distance + 1) // 2
    out.faults = t
    if t:
        said = f"{words}, {weaker.format('r <= 1')}"
        text += (
            f"\n/-- {said}. -/\ntheorem weaker_noise {{D : Nat → Nat}} (h : {spec}) {{r : Rat}} (h₀ : 0 ≤ r) (h₁ : r ≤ 1)\n"
            f"    {{C : Circuit}} (weaker : C.Below r run.circuit) : C.ler D ≤ r ^ {t} * ({bound_}) :=\n"
            "  run.falls h₀ h₁ h weaker\n"
            "\n/-- If at most so many faults occur, wherever they are in the circuit, the answer is what they did to the observables. -/\n"
            f"theorem faults_corrected {{D : Nat → Nat}} (h : {spec}) : run.circuit.Corrects D {t - 1} := run.corrects h\n"
        )
        out.claims.append(Claim("weaker_noise", said, None, Fraction(top, ten), t))
        few = {1: "nothing", 2: "single fault"}.get(t, f"combination of up to {t - 1} faults")
        if t > 1:
            out.claims.append(
                Claim(
                    "faults_corrected",
                    f"{words} gives what they did to the observables, after every {few} of the circuit",
                )
            )
    text += (
        "\n/-- The size of logical operators: sets of symptoms that violate no detector but flip an observable. -/\n"
        "theorem logical_operators {z : Choice} (h : run.graph.Logical z) :\n"
        f"    {distance} ≤ run.graph.size z := run.distance h\n"
    )
    out.claims.append(
        Claim(
            "logical_operators", f"Every logical operator consists of at least {distance} symptoms"
        )
    )
    finish(folder, out, text, program, symptom_graph(graph), None, job.second, kind="symptoms")
    return out


def _in_parts(
    folder: Path, head: str, begin: str, last: str, parts: int
) -> tuple[list[str], float]:
    """Check a long list of classes in several files, so that no run of Lean is long or needs much
    memory.

    ``Base`` has the certificate of the graph, ``Part0`` ... check one part of the classes each, and
    ``Proof`` joins them. Returns the messages of all runs, and their time.
    """
    files = '"certificate.txt" "halves.txt"'
    write(folder, "Base.lean", head + begin + f"cluster_halves_begin run {files}\n")
    results = [lean.compile_file(folder, "Base")]
    for k in range(parts):
        write(
            folder,
            f"Part{k}.lean",
            "import Base\n"
            + HEADER
            + NO_LIMIT
            + f"cluster_halves_part run {files} {k} {parts} 100\n",
        )
        results.append(lean.compile_file(folder, f"Part{k}"))
    imports = "import Base\n" + "".join(f"import Part{k}\n" for k in range(parts))
    write(folder, "Proof.lean", imports + HEADER + NO_LIMIT + last)
    results.append(lean.compile_file(folder, "Proof"))
    return [m for r in results for m in r.messages], sum(r.seconds for r in results)


def _limit_claims(messages: list[str], words: str, spec: str) -> tuple[list[Claim], str]:
    """The theorems that ``cluster_halves`` or ``cluster_ties`` proved, read from Lean's message:
    claims and their text.
    """
    said = "\n".join(messages)

    def fraction(pattern: str) -> tuple[str, Fraction] | None:
        found = re.search(pattern, said)
        return (
            (f"({found[1]} : Rat) / {found[2]}", Fraction(int(found[1]), int(found[2])))
            if found
            else None
        )

    low = fraction(r"logical error rate at least (\d+)/(\d+) for every decoder")
    fewest = fraction(r"at most (\d+)/(\d+) with the fewest symptoms, at most")
    majority = fraction(r"at most (\d+)/(\d+) with ties by majority")
    tie = fraction(r"at most (\d+)/(\d+) with the fewest symptoms if a tie counts once")
    claims, text = [], ""
    ler = "run.circuit.ler D"
    if low:
        text += f"\n/-- Every decoder, whatever it does. -/\ntheorem every_decoder (D : Nat → Nat) : {low[0]} ≤ {ler} := run.floor D\n"
        claims.append(Claim("every_decoder", "Every decoder, whatever it does", low[1]))
    both = "MinWeight run.graph D", "Majority run.graph D"
    names = (
        "fewest",
        f"{words}, from the halves of the smallest logical operators",
        "interval",
        "classes",
    )
    names_ = ("majority", f"{words} and breaks ties by majority", "intervalMajority", "majority")
    for high, hypothesis, (name, told, two, one) in zip((fewest, majority), both, (names, names_)):
        if high and low:
            text += (
                f"\n/-- {told}. -/\ntheorem {name}_interval {{D : Nat → Nat}} (h : {hypothesis}) :\n"
                f"    {low[0]} ≤ {ler} ∧ {ler} ≤ {high[0]} := run.{two} h\n"
            )
            claims.append(Claim(f"{name}_interval", told, low[1], high[1]))
        elif high:
            text += (
                f"\n/-- {told}. -/\ntheorem {name}_classes {{D : Nat → Nat}} (h : {hypothesis}) :\n"
                f"    {ler} ≤ {high[0]} := run.{one} h\n"
            )
            claims.append(Claim(f"{name}_classes", told, None, high[1]))
    if tie:
        told = f"{words}, where half of a logical operator counts once (independent symptoms)"
        text += f"\n/-- {told}. -/\ntheorem fewest_ties {{D : Nat → Nat}} (h : {spec}) :\n    {ler} ≤ {tie[0]} := run.ties h\n"
        claims.append(Claim("fewest_ties", told, None, tie[1]))
    return claims, text


def symptom_graph(graph: cluster.ClusterGraph) -> list[Edge]:
    """The symptoms as edges that all have the weight one."""
    return [Edge(1, d, o) for d, o in _pairs(graph)]


def _pairs(graph: cluster.ClusterGraph) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The detectors and the observables of each symptom."""
    rows = zip(graph.edges, graph.flips)
    return [(d, tuple(i for i in range(graph.observables) if mask >> i & 1)) for d, mask in rows]


def sampled_route(job: Job, shots: int, confidence: str | float, seed: int | None) -> Certificate:
    """Run the decoder on random shots, and prove how unlikely so few failures are for a larger
    logical error rate.
    """
    folder, program = job.folder, job.program
    if job.is_program:
        raise Unsupported("programs are only proved in the exact route")
    if job.guard:
        raise Unsupported("the sampled route asks nothing of the decoder, so it needs no guard")
    risk = 1 - Decimal(str(confidence))
    if not 0 < risk < 1:
        raise ValueError("the confidence lies between zero and one")
    if shots < 1:
        raise ValueError("the sampled route needs at least one shot")
    start = time.time()
    predict = _predictor(job, Hypergraph.from_model(plain_model(job.weights)))
    sampler = job.circuit.compile_detector_sampler(seed=seed)
    failures = 0
    for k in range(0, shots, _BATCH):
        events, flips = sampler.sample(min(_BATCH, shots - k), separate_observables=True)
        failures += int((np.asarray(predict(events.astype(np.uint8))) != flips).any(1).sum())
    out = Certificate("sampled", [], folder, seconds={"samples": time.time() - start})
    out.size = {
        "operations": len(program.ops),
        "detectors": len(program.detectors),
        "shots": shots,
        "failures": failures,
    }
    job.tell(f"sampled route: {failures} failures in {shots} shots")
    commands = f'sampled_certificate run "circuit.stim" {shots} {failures} "{risk:f}"\nshow_statement run "statement.txt"\n'
    write(
        folder,
        "Proof.lean",
        "import LerProof.LoadSampled\nimport LerProof.Show\n" + HEADER + commands,
    )
    result = lean.compile_file(folder, "Proof")
    out.seconds["proof"] = result.seconds
    top, _, ten = bounds_in(result.messages, "the logical error rate is at most")
    out.limit, out.confidence = Fraction(top, ten), str(1 - risk)
    a, b = risk.as_integer_ratio()
    said = (
        f"If the logical error rate of a decoder were larger than {top / ten:.6g}, it would fail at most {failures} times in "
        f"{shots} shots with a probability of at most {float(risk):g}"
    )
    text = (
        f"/-- {said}. -/\ntheorem sampled_limit {{D : Nat → Nat}} (h : ({top} : Rat) / {ten} < run.circuit.ler D) :\n"
        f"    atMost (run.circuit.ler D) {shots} {failures} ≤ ({a} : Rat) / {b} := run.sampled h\n"
    )
    out.claims = [Claim("sampled_limit", said)]
    out.notes.append(
        f"the decoder failed {failures} times in {shots} shots; Lean cannot check this"
    )
    finish(folder, out, text, program, None, None, job.second)
    return out
