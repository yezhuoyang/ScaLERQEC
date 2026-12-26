"""All histories of a small circuit, written into the circuit one by one and run by Stim.

This is the referee for `LinearNoiseModel`: it reads the noise instructions by itself, uses nothing
of scalerqec, and does not assume that the effects of faults add up. `problem(seed)` makes random
circuits with every kind of noise.
"""

import functools
import itertools
import math
from dataclasses import dataclass

import numpy as np
import stim

PAIRS = [a + b for a in "IXYZ" for b in "IXYZ" if a + b != "II"]
WORDS = {
    "X_ERROR": ["X"],
    "Y_ERROR": ["Y"],
    "Z_ERROR": ["Z"],
    "DEPOLARIZE1": list("XYZ"),
    "PAULI_CHANNEL_1": list("XYZ"),
    "DEPOLARIZE2": PAIRS,
    "PAULI_CHANNEL_2": PAIRS,
    "HERALDED_ERASE": list("IXYZ"),
    "HERALDED_PAULI_CHANNEL_1": list("IXYZ"),
}


@dataclass
class Location:
    """Outcome 0: nothing happens.

    Outcome a > 0 puts lines[a][1] at the place lines[a][0] of the circuit.
    """

    arguments: list  # probabilities at the reference; in a chain, given that nothing fired before
    weights: list
    lines: list
    chain: bool = False

    def probabilities(self, scale):
        # at the largest p something is certain, and what is left there comes from rounding
        def rest(q):
            return 1 - q if q < 1 - 1e-15 else 0.0

        scaled = [scale * q for q in self.arguments]
        if not self.chain:
            return [rest(math.fsum(scaled))] + scaled
        result, quiet = [], 1.0
        for q in scaled:
            result.append(quiet * q)
            quiet *= rest(q)
        return [quiet] + result


def read(circuit):
    """The lines of the circuit without noise, and the noise locations."""
    lines, locations, chain = [], [], None
    for op in circuit.flattened():
        name, targets, args = op.name, op.targets_copy(), op.gate_args_copy()
        if name in ("E", "ELSE_CORRELATED_ERROR"):
            if name == "E":
                chain = Location([], [0], [None], chain=True)
                locations.append(chain)
            product = stim.PauliString(1 + max(t.value for t in targets))
            for t in targets:
                product *= stim.PauliString(f"{t.pauli_type}{t.value}")
            chain.arguments.append(args[0])
            chain.weights.append(product.weight)
            chain.lines.append((len(lines), str(stim.CircuitInstruction("E", targets, [1.0]))))
            lines.append("")
        elif name in WORDS:
            words, size = WORDS[name], len(WORDS[name][0])
            for i in range(0, len(targets), size):
                qubits, options = [t.value for t in targets[i : i + size]], [None]
                for word in words:
                    if name.startswith("HERALDED"):
                        hot = ",".join("1" if a == word else "0" for a in "IXYZ")
                        options.append((len(lines), f"HERALDED_PAULI_CHANNEL_1({hot}) {qubits[0]}"))
                    else:
                        options.append(
                            (
                                len(lines),
                                "E(1) "
                                + " ".join(f"{a}{q}" for a, q in zip(word, qubits) if a != "I"),
                            )
                        )
                shares = args if len(args) == len(words) else [args[0] / len(words)] * len(words)
                locations.append(
                    Location(
                        list(shares), [0] + [sum(a != "I" for a in word) for word in words], options
                    )
                )
                lines.append("MPAD 0" if name.startswith("HERALDED") else "")
        elif name[0] == "M" and args:
            for group in (
                op.target_groups()
                if name in ("MPP", "MXX", "MYY", "MZZ")
                else [[t] for t in targets]
            ):
                if name == "MPP":
                    group = [x for t in group for x in (stim.target_combiner(), t)][1:]
                quiet, flipped = (str(stim.CircuitInstruction(name, group, a)) for a in ([], [1.0]))
                locations.append(Location([args[0]], [0, 0], [None, (len(lines), flipped)]))
                lines.append(quiet)
        elif name not in ("I_ERROR", "II_ERROR"):
            lines.append(str(op))
    return lines, locations


class Histories:
    """Arrays with one row for every history that can happen."""

    def __init__(self, circuit, reference_p):
        self.reference_p, (lines, self.locations) = reference_p, read(circuit)
        possible = [np.flatnonzero(x.probabilities(1.0)).tolist() for x in self.locations]
        self.outcomes = np.array(list(itertools.product(*possible)), int).reshape(
            -1, len(self.locations)
        )
        self.faults = (self.outcomes > 0).sum(axis=1)
        self.weight = np.zeros(len(self.outcomes), int)
        self.flips = np.zeros(
            (len(self.outcomes), circuit.num_detectors + circuit.num_observables), bool
        )
        for j, x in enumerate(self.locations):
            self.weight += np.array(x.weights)[self.outcomes[:, j]]
        for row, outcomes in enumerate(self.outcomes):
            text = lines.copy()
            for x, a in zip(self.locations, outcomes):
                if a:
                    text[x.lines[a][0]] = x.lines[a][1]
            self.flips[row] = (
                stim.Circuit("\n".join(text))
                .compile_detector_sampler()
                .sample(1, append_observables=True)[0]
            )

    def probabilities(self, p):
        result = np.ones(len(self.outcomes))
        for j, x in enumerate(self.locations):
            result *= np.array(x.probabilities(p / self.reference_p))[self.outcomes[:, j]]
        return result


@dataclass
class Problem:
    circuit: stim.Circuit
    histories: Histories
    decoder: object  # a table with a random answer for every syndrome
    failed: np.ndarray  # for every history

    def rate(self, p):
        return float(self.histories.probabilities(p)[self.failed].sum())


def table_decoder(detectors, observables, rng):
    table = rng.integers(0, 2, (1 << detectors, observables)).astype(bool)
    return lambda det: table[det @ (1 << np.arange(detectors))]


def random_circuit(rng, noisy=5):
    """Three qubits, `noisy` noise instructions of every kind with gates and feedback between them,
    random detectors.
    """
    lines, records = ["R 0 1 2", "MPAD 0"], 1

    def q():
        return float(rng.choice([0.01, 0.02, 0.05, 0.1, 0.003]))

    def pauli():
        return " ".join(
            f"{rng.choice(list('XYZ'))}{t}"
            for t in rng.choice(3, rng.integers(1, 4), replace=False)
        )

    for _ in range(noisy):
        a, b = rng.choice(3, 2, replace=False)
        lines.append(
            str(
                rng.choice(
                    [f"CX {a} {b}", f"H {a}\nCZ {a} {b}\nH {a}", f"SWAP {a} {b}", f"CX rec[-1] {b}"]
                )
            )
        )
        kind = rng.integers(13)
        if kind < 4:
            lines.append(
                [
                    f"DEPOLARIZE1({q()}) {a}",
                    f"X_ERROR({q()}) {a} {b}",
                    f"PAULI_CHANNEL_1({q()},0,{q()}) {a}",
                    f"Y_ERROR({q()}) {a}\nI_ERROR(0.1) {b}",
                ][kind]
            )
        elif kind == 4:
            shares = np.where(rng.random(15) < 0.2, rng.choice([0.003, 0.01], 15), 0)
            lines.append(
                f"PAULI_CHANNEL_2({','.join(map(str, shares))}) {a} {b}"
                if shares.any()
                else f"DEPOLARIZE2({q()}) {a} {b}"
            )
        elif kind < 7:  # a chain, sometimes with other noise and a noisy measurement inside
            lines.append(f"E({q()}) {pauli()}")
            if rng.random() < 0.5:
                lines.append(f"X_ERROR({q()}) {a}")
            lines.append(f"ELSE_CORRELATED_ERROR({q()}) {pauli()}")
            if rng.random() < 0.5:
                lines += [f"M({q()}) {b}", f"ELSE_CORRELATED_ERROR({q()}) {pauli()}"]
                records += 1
        else:
            lines.append(
                [
                    f"HERALDED_ERASE({q()}) {a}",
                    f"HERALDED_PAULI_CHANNEL_1({q()},{q()},0,{q()}) {a}",
                    f"M({q()}) {a}",
                    f"MPAD({q()}) 0",
                    f"MR({q()}) {a}",
                    f"MPP({q()}) Z{a}*Z{b}",
                ][kind - 7]
            )
            records += 1
    lines.append("M(0.01) 0 1 2")
    for i in range(5):
        chosen = " ".join(
            f"rec[-{k}]" for k in 1 + rng.choice(records + 3, rng.integers(1, 4), replace=False)
        )
        lines.append(f"DETECTOR {chosen}" if i < 3 else f"OBSERVABLE_INCLUDE({i - 3}) {chosen}")
    if rng.random() < 0.3:
        lines.append(f"OBSERVABLE_INCLUDE(0) Z{rng.integers(3)}")
    return stim.Circuit("\n".join(lines))


@functools.lru_cache(None)
def problem(seed, most=3000):
    """The first random circuit of this seed that is deterministic without noise and has 100 to
    `most` histories.
    """
    rng = np.random.default_rng(seed)
    while True:
        circuit = random_circuit(rng, noisy=int(rng.integers(2, 5)))
        size = math.prod(np.count_nonzero(x.probabilities(1.0)) for x in read(circuit)[1])
        try:
            circuit.without_noise().detector_error_model()
        except ValueError:
            continue
        if 100 <= size <= most:
            histories = Histories(circuit, 0.01)
            decoder = table_decoder(circuit.num_detectors, circuit.num_observables, rng)
            failed = (
                decoder(histories.flips[:, : circuit.num_detectors])
                != histories.flips[:, circuit.num_detectors :]
            ).any(axis=1)
            if failed.any() and not failed.all():
                return Problem(circuit, histories, decoder, failed)
