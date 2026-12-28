"""Few faults by proof, many faults by samples, for circuits that have a certificate.

A certificate of the chain or the cluster route proves that a decoder within the contract corrects
all combinations of fewer than ``t`` faults. So the decoder has to be tried only on runs with ``t``
faults or more:

    logical error rate = Pr[t faults or more] * (failure rate of such runs),

where the number of faults is the number of noisy operations at which one of their faults occurs.
The probability follows from the circuit. If faults are rare it is small, and in such runs the
decoder fails much more often than in ordinary shots. So the limit is much lower than for as many
ordinary shots, and it is never higher.

**Hidden faults.** Some faults flip no detector and no observable. They are left out before anything
is drawn, because they would only take the place of others (:mod:`.visible`). Lean proves that this
does not change the logical error rate.

**Drawing.** First comes the number ``j`` of faults, with the probabilities that it has if it is
``t`` or more. Given exactly ``j`` faults, a set of ``j`` noisy operations has a probability
proportional to the product of the odds ``p / (1 - p)`` of its members. They are drawn in the order
of the circuit. If ``r`` more are needed, the next one is number ``k`` with a probability
proportional to ``odds[k]`` times the sum of all products of ``r - 1`` odds behind ``k``. These sums
come from a table, so no pattern has to be drawn twice. Then each member gets one of its faults.

**The proof.** Lean computes a limit for the probability of ``t`` faults or more, finds the upper
limit for the failure rate, and multiplies both (``Circuit.stratified``). That the runs were drawn
as described, and how many of them failed, is not a part of the proof.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import stim
from scipy.stats import binom

from . import lean
from .certificate import (
    ALONG_CHAINS,
    HEADER,
    NO_LIMIT,
    Certificate,
    Claim,
    ContractBroken,
    bounds_in,
    contract_text,
    finish,
    write,
)
from .chain import find_strip
from .decoders import Conformance, OtherWeights, Predictor, compile_decoder, conformance, guarded
from .lightest import PROPOSERS, Hypergraph
from .lightest import guarded as search_guarded
from .model import (
    Program,
    Unsupported,
    circuit_text,
    effects,
    error_model,
    matching_graph,
    plain_model,
    read_circuit,
)
from .symptoms import Answers
from .visible import state_same, visible_part, write_proof

_BATCH = 10_000  # shots that are in memory at the same time
# after so many nodes the searches of the cluster route give up; for the guard this counts as a
# failure
_NODES = 100_000


class Noise:
    """The noisy operations of a circuit: how likely a fault is at each of them, and what the faults
    flip.

    ``total`` has the probability of a fault for each operation, and the entries ``first[i]`` to
    ``first[i + 1] - 1`` of ``effect`` belong to the faults of operation ``i``. They are numbers of
    rows of a table with everything that a single fault can flip.
    """

    def __init__(self, program: Program):
        self.detectors, self.observables = len(program.detectors), len(program.observables)
        width = -(-(self.detectors + self.observables) // 64) * 8  # bytes in a row of the table
        faults = effects(program, [1 << d for d in range(self.detectors + self.observables)])
        number: dict[int, int] = {}
        total: list[Fraction] = []
        # fault f of operation i is chosen if i + (a random number below one) is below ends[f]
        ends: list[float] = []
        first: list[int] = [0]
        effect: list[int] = []
        for i, op in enumerate(op for op in reversed(program.ops) if op[0] == "noise"):
            some = [next(faults) for _ in op[1]]
            total.append(sum((p for p, _ in some), Fraction(0)))
            ends += (i + np.cumsum([float(p / total[-1]) for p, _ in some])).tolist()
            effect += [number.setdefault(e, len(number)) for _, e in some]
            first.append(len(effect))
        self.first, self.effect = np.array(first), np.array(effect, dtype=np.int64)
        self._ends = np.array(ends)
        rows = b"".join(e.to_bytes(width, "little") for e in number)
        self._table = np.frombuffer(rows, dtype=np.uint64).reshape(len(number), width // 8)
        self.total = np.array([float(p) for p in total])
        self.certain = np.flatnonzero([p == 1 for p in total])
        self._others = np.flatnonzero([p < 1 for p in total])
        self._odds = np.array([float(p / (1 - p)) for p in total if p < 1])
        self._rows = [np.ones(len(self._odds) + 1)]
        self.weight = self._weights()

    def _weights(self) -> np.ndarray:
        """The probability of exactly ``j`` faults, up to a number beyond which nothing matters."""
        mean = float(self.total.sum())
        top = min(len(self.total), int(mean + 12 * mean**0.5) + 40)
        out: np.ndarray = np.ones(1)
        for p, n in zip(*np.unique(self.total, return_counts=True)):
            out = np.convolve(out, binom.pmf(np.arange(min(n, top) + 1), n, p))[: top + 1]
        return out

    def many(self, least: int) -> float:
        """The probability of so many faults or more."""
        return float(self.weight[least:].sum())

    def possible(self, faults: int) -> bool:
        """Whether a run can have exactly so many faults."""
        return len(self.certain) <= faults <= len(self.total)

    def _row(self, more: int) -> np.ndarray:
        """Entry ``i`` is the sum of all products of ``more`` odds from number ``i`` on, up to a
        factor for the whole row.
        """
        while len(self._rows) <= more:
            row = np.zeros(len(self._odds) + 1)
            row[:-1] = np.cumsum((self._odds * self._rows[-1][1:])[::-1])[::-1]
            self._rows.append(row / row[0])
        return self._rows[more]

    def draw(self, faults: int, shots: int, rng: np.random.Generator) -> np.ndarray:
        """Random patterns with exactly ``faults`` faults, one row of numbers of faults for each
        shot.
        """
        if not self.possible(faults):
            raise ValueError(f"no run has exactly {faults} faults")
        free = faults - len(self.certain)
        members = np.empty((shots, faults), dtype=np.int64)
        members[:, free:] = self.certain
        start = np.zeros(shots, dtype=np.int64)
        for k in range(free):
            row = self._row(free - k)
            # what is left behind the next member is less than this
            x = row[start] * (1 - rng.random(shots))
            member = len(row) - 1 - np.searchsorted(row[::-1], x)
            members[:, k] = self._others[member]
            start = member + 1
        fault = np.searchsorted(self._ends, members + rng.random(members.shape), side="right")
        return np.clip(fault, self.first[members], self.first[members + 1] - 1)

    def draw_many(self, least: int, shots: int, rng: np.random.Generator) -> list[np.ndarray]:
        """Random patterns with ``least`` faults or more: one array for each number of faults that
        occurs.
        """
        chance = self.weight[least:] / self.many(least)
        numbers, counts = np.unique(rng.choice(len(chance), shots, p=chance), return_counts=True)
        return [self.draw(least + j, n, rng) for j, n in zip(numbers.tolist(), counts.tolist())]

    def outcomes(self, patterns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The detection events and the flips of the observables, one row for each pattern."""
        both = np.zeros((len(patterns), self._table.shape[1]), dtype=np.uint64)
        for fault in patterns.T:
            both ^= self._table[self.effect[fault]]
        bits = np.unpackbits(both.view(np.uint8), axis=1, bitorder="little")
        return bits[:, : self.detectors], bits[
            :, self.detectors : self.detectors + self.observables
        ]


Decoder = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""Maps detection events to flips of the observables, one row for each shot, and tells for which
shots there is an answer.
"""

Test = Callable[[np.ndarray, np.ndarray], Conformance]
"""Compares answers with the contract."""


@dataclass
class Sample:
    """What a decoder does in runs with ``least`` faults or more. A run without an answer counts as
    a failure.
    """

    least: int
    shots: int = 0
    failures: int = 0
    silent: int = 0
    """How many runs had no answer."""
    numbers: dict[int, tuple[int, int]] = field(default_factory=dict)
    """The runs and the failures for each number of faults."""
    wrong: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    """Some syndromes and answers for which the decoder was wrong."""
    right: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    """And others."""


def sample(
    noise: Noise, least: int, decoder: Decoder, shots: int, rng: np.random.Generator, keep: int = 0
) -> Sample:
    """Run the decoder in ``shots`` runs with ``least`` faults or more. The first ``keep`` syndromes
    for which it is wrong are kept, and as many others.
    """
    out = Sample(least)
    while out.shots < shots:
        patterns = noise.draw_many(least, min(_BATCH, shots - out.shots), rng)
        parts = [noise.outcomes(p) for p in patterns]
        events, flips = np.concatenate([e for e, _ in parts]), np.concatenate([f for _, f in parts])
        answers, known = decoder(events)
        wrong = (answers != flips).any(1)
        failed = wrong | ~known
        for p, some in zip(patterns, np.split(failed, np.cumsum([len(p) for p in patterns])[:-1])):
            n, k = out.numbers.get(p.shape[1], (0, 0))
            out.numbers[p.shape[1]] = n + len(some), k + int(some.sum())
        for rows, kept in ((wrong & known, out.wrong), (~wrong & known, out.right)):
            left = keep - sum(len(x) for x, _ in kept)
            some = rng.permutation(np.flatnonzero(rows))[:left]
            kept.append((events[some], answers[some]))
        out.shots += len(events)
        out.failures += int(failed.sum())
        out.silent += int((~known).sum())
    return out


def _decoder(
    base: Certificate, weights: stim.Circuit, decoder: Any, guard: bool
) -> tuple[Decoder, Test]:
    """The decoder for the noise of ``weights``, and the test whether it keeps the contract of the
    certificate.
    """
    if base.route in ALONG_CHAINS:
        model = error_model(weights)[0]
        strip = find_strip(matching_graph(model))
        predict = compile_decoder(decoder, model)
        if guard:
            predict = guarded(predict, strip, base.tolerance)
        weigh = OtherWeights(strip)
        return _always(predict), lambda x, y: conformance(weigh(x), y, base.tolerance)
    graph = Hypergraph.from_model(plain_model(weights))
    answers = Answers(graph)

    def test(x: np.ndarray, y: np.ndarray) -> Conformance:
        return answers.test(x, y, _NODES)

    if isinstance(decoder, str) and (decoder == "lightest" or (guard and decoder in PROPOSERS)):
        return search_guarded(decoder, graph, limit=_NODES).answers, test
    predict = compile_decoder(decoder, error_model(weights)[0])
    return (lambda x: answers.mend(x, predict(x), _NODES)) if guard else _always(predict), test


def _always(predict: Predictor) -> Decoder:
    """This decoder has an answer to everything."""
    return lambda x: (predict(x), np.ones(len(x), dtype=bool))


def _judge(test: Test, some: Sample) -> tuple[Conformance, Conformance]:
    """Test the contract on the syndromes that were kept."""
    near, others = (
        test(*(np.concatenate(x) for x in zip(*rows))) for rows in (some.wrong, some.right)
    )
    return near, others


def _both(a: Conformance, b: Conformance) -> Conformance | None:
    """The two results together, for the syndromes whose search was finished, if there are any."""
    if a.shots + b.shots == a.undecided + b.undecided:
        return None
    return replace(
        a,
        shots=a.shots + b.shots - a.undecided - b.undecided,
        violations=a.violations + b.violations,
        worst=max(a.worst, b.worst),
        invalid=a.invalid + b.invalid,
        undecided=0,
    )


def _misfit(new: Program, old: Program) -> str:
    """Why the first circuit is not the second one with other noise, or nothing if it is. Lean does
    the same comparison, but this one comes before the decoder runs.
    """
    i = 0
    for n, op in enumerate(old.ops):
        other = new.ops[i] if i < len(new.ops) else ("end",)
        if op[0] == "noise":
            faults = iter([(f.x, f.z, f.m) for f in op[1]])
            # each search goes on behind the last
            if other[0] == "noise" and all((f.x, f.z, f.m) in faults for f in other[1]):
                i += 1
        elif other == op:
            i += 1
        else:
            return f"the circuits differ at operation {n}, or a fault is impossible in the certified circuit"
    if i < len(new.ops):
        return f"the circuits differ at operation {len(old.ops)}, where one of them ends"
    if (new.detectors, new.observables) != (old.detectors, old.observables):
        return "the circuits have different detectors or observables"
    return ""


def stratified(
    base: Certificate,
    circuit: stim.Circuit | None = None,
    decoder: Any = None,
    *,
    shots: int = 100_000,
    confidence: float | str = "0.999",
    seed: int | None = None,
    guard: bool | None = None,
    tested: int = 1000,
    visible: bool = True,
    second_kernel: bool = False,
    tell: Callable[[str], None] = lean.say,
) -> Certificate:
    """See :meth:`Certificate.stratified`."""
    if base.route not in (*ALONG_CHAINS, "cluster"):
        raise Unsupported(
            "runs with many faults need a certificate from the chain or the cluster route"
        )
    if not base.faults:
        raise Unsupported("this certificate does not say how many faults a failure needs")
    risk = 1 - Decimal(str(confidence))
    if not 0 < risk < 1:
        raise ValueError("the confidence lies between zero and one")
    if shots < 1 or tested < 0:
        raise ValueError("at least one shot is needed, and tested cannot be negative")
    if second_kernel:
        lean.second_kernel_tools()
    folder, least = base.directory, base.faults
    own = stim.Circuit.from_file(folder / "circuit.stim")
    circuit = own if circuit is None else circuit
    program = read_circuit(circuit)
    if why := _misfit(program, read_circuit(own)):
        raise Unsupported(why)
    part = visible_part(program) if visible else program
    noise = Noise(part)
    if not noise.many(least):
        enough = f"{least} faults" + (" that flip something" if part != program else "")
        raise Unsupported(
            f"no run of this circuit has {enough}, so a decoder within the contract never fails"
        )

    start = time.time()
    other = (folder / "weights.stim").exists()
    weights = stim.Circuit.from_file(folder / "weights.stim") if other else own
    guard = base.route == "cluster" if guard is None else guard
    ask, test = _decoder(
        base, weights, decoder or ("bposd" if base.route == "cluster" else "pymatching"), guard
    )
    some = sample(noise, least, ask, shots, np.random.default_rng(seed), tested)
    near, ordinary = _judge(test, some)
    if near.violations or ordinary.violations:
        raise ContractBroken(near, ordinary)
    out = Certificate(
        "strata", [], folder, _both(near, ordinary), faults=least, tolerance=base.tolerance
    )
    out.seconds["samples"] = time.time() - start
    out.size = {
        "operations": len(program.ops),
        "detectors": len(program.detectors),
        "shots": shots,
        "failures": some.failures,
    }
    runs = f"{shots} runs with {least} faults or more"
    tell(f"strata: {some.failures} failures in {runs}")

    k = 1
    while (folder / f"Strata{k}.stim").exists():
        k += 1
    name = f"Strata{k}"
    out.circuit = f"{name}.stim"
    write(folder, out.circuit, circuit_text(circuit))
    numbers = f'{least} {shots} {some.failures} "{risk:f}"'
    if part == program:
        commands = NO_LIMIT + (
            f'stratified_certificate sample "{name}.stim" from run "circuit.stim" {numbers}\n'
            f'show_statement sample "{name}statement.txt"\n'
        )
        write(
            folder,
            f"{name}Proof.lean",
            "import Proof\nimport LerProof.LoadStrata\nimport LerProof.Show\n" + HEADER + commands,
        )
    else:
        write_proof(folder, name, part, numbers)
    result = lean.compile_file(folder, f"{name}Proof")
    out.seconds["proof"] = result.seconds
    top, _, ten = bounds_in(result.messages, "the logical error rate is at most")
    out.limit, out.confidence = Fraction(top, ten), str(1 - risk)
    if base.route in ALONG_CHAINS:
        words, spec = contract_text(base.tolerance, other, "circuit.stim")
    else:
        words, spec = (
            "Every decoder that explains each syndrome with the fewest symptoms",
            "MinWeight run.graph D",
        )
    a, b = risk.as_integer_ratio()
    whole = "sample" if part == program else "full"  # what Lean calls the circuit of the user
    said = (
        f"{words}: if its logical error rate on the circuit {name}.stim were larger than {top / ten:.6g}, it would fail at most "
        f"{some.failures} times in {runs} with a probability of at most {float(risk):g}"
    )
    text = (
        f"/-- {said}. -/\n"
        f"theorem stratified_limit {{D : Nat → Nat}} (h : {spec}) (large : ({top} : Rat) / {ten} < {whole}.circuit.ler D) :\n"
        f"    atMost (sample.circuit.rateFrom D {least}) {shots} {some.failures} ≤ ({a} : Rat) / {b} :=\n"
        f"  {whole}.stratified h large\n"
    )
    out.claims = [Claim("stratified_limit", said)]
    if part != program:
        claim, same = state_same(folder, name, program, part)
        out.claims.append(claim)
        out.notes.append(f"the samples were drawn from {name}visible.stim; Lean cannot check this")
        text += same
    chance, rate = noise.many(least), some.failures / shots
    out.notes += [
        f"the decoder failed {some.failures} times in {runs}; Lean cannot check this, and it says nothing about other decoders",
        f"so the logical error rate is about {chance * rate:.3g}, with a standard error of "
        f"{chance * math.sqrt(rate * (1 - rate) / shots):.1g}; {least} faults or more have the probability {chance:.3g}",
    ]
    each = ", ".join(f"{k}/{n} with {j}" for j, (n, k) in sorted(some.numbers.items()))
    out.notes.append(f"failures by the number of faults: {each}")
    if guard:
        out.notes.append(
            "the runs are about the guarded decoder, which replaces answers outside the contract"
        )
    if near.undecided or ordinary.undecided:
        out.notes.append(
            f"for {near.undecided + ordinary.undecided} syndromes, the test of the contract was stopped"
        )
    if some.silent:
        out.notes.append(
            f"the search of the guard was stopped in {some.silent} runs, and they count as failures"
        )
    finish(folder, out, text, program, None, None, second_kernel, name)
    write(folder, f"{name}summary.json", json.dumps(out.summary(), indent=1) + "\n")
    return out
